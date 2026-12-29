//! One-shot command-stream CLI.
//!
//! `sdr-cli` runs a sequence of commands from left to right against a [`Core`]
//! and exits. It does not use the MCP server. Startup options select the input
//! source; every following command executes immediately in argument order, and
//! each result is printed as one JSON line on stdout.

use sdr::core::{AppMode, Core, CoreCommand, CoreReply};
use sdr::hardware::{Hardware, IqSampleFormat, SignalSource, StreamDirection, SyntheticSource};
use sdr::preferences::PreferencesStore;
use sdr::spectrogram_render::{DEFAULT_HEIGHT, DEFAULT_WIDTH};
use sdr::state::StateStore;
use serde_json::Value;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MAX_JOB_SECONDS: f64 = 1_000_000.0;

const USAGE: &str = "\
usage: sdr-cli [--source hardware|synthetic] [--synthetic-chunk-size N] <command>...

Startup options must precede commands. Commands execute in the order given,
and each command prints one JSON result line on stdout. Command and option
names accept either kebab-case or the MCP snake_case spelling.

Commands:
  app-status
  hardware-enumerate
  hardware-list
  hardware-get-state
  hardware-configure [--device-id ID] [--direction rx|tx] [--stream-index N]
      [--frequency HZ] [--sample-rate HZ] [--bandwidth HZ]
      [--gain NAME=DB]... [--sample-format i8|i16|f32]
      [--full-scale N] [--dc-block true|false] [--active true|false]
  hardware-set-active --active true|false [--device-id ID]
      [--direction rx|tx] [--stream-index N]
  preferences-get
  preferences-set [--target-bin-width-hz HZ] [--averaging-count N]
      [--processor-target-bin-width-hz HZ]
      [--processing-batch-target-ms MS]
      [--continuous-recording-duration-seconds S]
      [--transmit-buffer-size-ms MS]
  document-new
  document-open --path FILE
  document-save --path FILE
  document-get-state
  document-list-clips
  record-for --seconds S [--start-time S] [--name NAME] [--output PATH]
  spectrogram-render-png --clip-id ID --output PATH
      [--time-range START:END] [--frequency-range LOW:HIGH]
      [--width N] [--height N] [--db-range MIN:MAX]";

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_cli(&args) {
        Ok(ParsedCli::Help) => println!("{USAGE}"),
        Ok(ParsedCli::Run { config, commands }) => {
            if let Err(error) = run(config, &commands) {
                eprintln!("sdr-cli: {error}");
                std::process::exit(1);
            }
        }
        Err(error) => {
            eprintln!("sdr-cli: {error}");
            std::process::exit(1);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StartupConfig {
    synthetic: bool,
    synthetic_chunk_size: usize,
}

impl Default for StartupConfig {
    fn default() -> Self {
        StartupConfig {
            synthetic: false,
            synthetic_chunk_size: 256,
        }
    }
}

#[derive(Debug)]
enum ParsedCli {
    Help,
    Run {
        config: StartupConfig,
        commands: Vec<Command>,
    },
}

#[derive(Debug)]
enum Command {
    AppStatus,
    HardwareEnumerate,
    HardwareList,
    HardwareConfigure {
        device_id: Option<String>,
        direction: StreamDirection,
        stream_index: Option<usize>,
        frequency: Option<f64>,
        sample_rate: Option<f64>,
        bandwidth: Option<f64>,
        gains: BTreeMap<String, f64>,
        sample_format: Option<IqSampleFormat>,
        full_scale: Option<f64>,
        dc_block: Option<bool>,
        active: Option<bool>,
    },
    HardwareSetActive {
        device_id: Option<String>,
        direction: StreamDirection,
        stream_index: Option<usize>,
        active: bool,
    },
    PreferencesGet,
    PreferencesSet {
        target_bin_width_hz: Option<f64>,
        averaging_count: Option<usize>,
        processor_target_bin_width_hz: Option<f64>,
        processing_batch_target_ms: Option<f64>,
        continuous_recording_duration_seconds: Option<f64>,
        transmit_buffer_size_ms: Option<f64>,
    },
    DocumentNew,
    DocumentOpen {
        path: PathBuf,
    },
    DocumentSave {
        path: PathBuf,
    },
    DocumentGetState,
    DocumentListClips,
    RecordFor {
        duration: Duration,
        start_time: Option<f64>,
        name: Option<String>,
        output: Option<PathBuf>,
    },
    SpectrogramRenderPng {
        clip_id: usize,
        output: PathBuf,
        time_range: Option<(f64, f64)>,
        frequency_range: Option<(f64, f64)>,
        width: u32,
        height: u32,
        db_range: Option<(f32, f32)>,
    },
}

fn normalize_name(value: &str) -> String {
    value.to_ascii_lowercase().replace('_', "-")
}

fn normalize_flag(flag: &str) -> String {
    format!("--{}", flag.trim_start_matches('-').replace('_', "-"))
}

fn parse_cli(args: &[String]) -> Result<ParsedCli, String> {
    let mut config = StartupConfig::default();
    let mut commands = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--help" || arg == "-h" {
            return Ok(ParsedCli::Help);
        }
        if arg.starts_with("--") {
            let flag = normalize_flag(arg);
            index += 1;
            let value = args
                .get(index)
                .ok_or_else(|| format!("{flag} requires a value"))?;
            index += 1;
            match flag.as_str() {
                "--source" => {
                    if !commands.is_empty() {
                        return Err(
                            "--source is a startup option and must precede commands".to_string()
                        );
                    }
                    config.synthetic = match value.as_str() {
                        "hardware" => false,
                        "synthetic" => true,
                        other => return Err(format!("unknown source {other:?}")),
                    };
                }
                "--synthetic-chunk-size" => {
                    if !commands.is_empty() {
                        return Err(
                            "--synthetic-chunk-size is a startup option and must precede commands"
                                .to_string(),
                        );
                    }
                    config.synthetic_chunk_size = parse_usize(value, &flag)?;
                    if config.synthetic_chunk_size == 0 {
                        return Err("--synthetic-chunk-size must be a positive integer".to_string());
                    }
                }
                other => {
                    return Err(format!(
                        "unknown startup option {other:?}; commands must follow startup options"
                    ));
                }
            }
            continue;
        }

        let command = normalize_name(arg);
        index += 1;
        let mut options = Vec::new();
        while index < args.len() && args[index].starts_with("--") {
            let flag = normalize_flag(&args[index]);
            index += 1;
            let value = args
                .get(index)
                .ok_or_else(|| format!("{command}: {flag} requires a value"))?;
            index += 1;
            options.push((flag, value.clone()));
        }
        commands.push(parse_command(command, options)?);
    }
    if commands.is_empty() {
        return Err("at least one command is required; use --help for usage".to_string());
    }
    Ok(ParsedCli::Run { config, commands })
}

struct CommandOptions {
    command: String,
    values: Vec<(String, String)>,
}

impl CommandOptions {
    fn new(command: String, values: Vec<(String, String)>) -> Self {
        CommandOptions { command, values }
    }

    fn take_all(&mut self, flag: &str) -> Vec<String> {
        let mut values = Vec::new();
        let mut index = 0;
        while index < self.values.len() {
            if self.values[index].0 == flag {
                values.push(self.values.remove(index).1);
            } else {
                index += 1;
            }
        }
        values
    }

    fn take(&mut self, flag: &str) -> Result<Option<String>, String> {
        let mut values = self.take_all(flag);
        if values.len() > 1 {
            return Err(format!("{}: {flag} specified more than once", self.command));
        }
        Ok(values.pop())
    }

    fn required(&mut self, flag: &str) -> Result<String, String> {
        self.take(flag)?
            .ok_or_else(|| format!("{}: missing required option {flag}", self.command))
    }

    fn optional_parsed<T>(
        &mut self,
        flag: &str,
        parse: impl FnOnce(&str, &str) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let Some(value) = self.take(flag)? else {
            return Ok(None);
        };
        parse(&value, flag)
            .map(Some)
            .map_err(|error| format!("{}: {error}", self.command))
    }

    fn required_parsed<T>(
        &mut self,
        flag: &str,
        parse: impl FnOnce(&str, &str) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(value) = self.take(flag)? else {
            return Err(format!("{}: missing required option {flag}", self.command));
        };
        parse(&value, flag).map_err(|error| format!("{}: {error}", self.command))
    }

    fn finish(self) -> Result<(), String> {
        if let Some((flag, _)) = self.values.first() {
            Err(format!("{}: unknown option {flag}", self.command))
        } else {
            Ok(())
        }
    }
}

fn parse_f64(value: &str, flag: &str) -> Result<f64, String> {
    let value: f64 = value
        .parse()
        .map_err(|_| format!("{flag} must be a number"))?;
    if !value.is_finite() {
        return Err(format!("{flag} must be a finite number"));
    }
    Ok(value)
}

fn parse_nonnegative_f64(value: &str, flag: &str) -> Result<f64, String> {
    let value = parse_f64(value, flag)?;
    if value < 0.0 {
        return Err(format!("{flag} must be a non-negative number"));
    }
    Ok(value)
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} must be a non-negative integer"))
}

fn parse_positive_u32(value: &str, flag: &str) -> Result<u32, String> {
    let value: u32 = value
        .parse()
        .map_err(|_| format!("{flag} must be a positive integer"))?;
    if value == 0 {
        return Err(format!("{flag} must be positive"));
    }
    Ok(value)
}

fn parse_bool(value: &str, flag: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("{flag} must be true or false")),
    }
}

fn parse_pair_f64(value: &str, flag: &str) -> Result<(f64, f64), String> {
    let (first, second) = value
        .split_once(':')
        .ok_or_else(|| format!("{flag} must be START:END"))?;
    Ok((parse_f64(first, flag)?, parse_f64(second, flag)?))
}

fn parse_db_range(value: &str, flag: &str) -> Result<(f32, f32), String> {
    let (min, max) = parse_pair_f64(value, flag)?;
    let (min, max) = (min as f32, max as f32);
    if !min.is_finite() || !max.is_finite() || max <= min {
        return Err(format!("{flag} must be MIN:MAX with MAX greater than MIN"));
    }
    Ok((min, max))
}

fn parse_duration_seconds(value: &str, flag: &str) -> Result<Duration, String> {
    let seconds = parse_f64(value, flag)?;
    if seconds <= 0.0 {
        return Err(format!("{flag} must be a positive number"));
    }
    if seconds > MAX_JOB_SECONDS {
        return Err(format!("{flag} must be at most {MAX_JOB_SECONDS} seconds"));
    }
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| format!("{flag} is outside the supported duration range"))
}

fn parse_gains(options: &mut CommandOptions) -> Result<BTreeMap<String, f64>, String> {
    let mut gains = BTreeMap::new();
    for spec in options.take_all("--gain") {
        let (name, value) = spec.split_once('=').ok_or_else(|| {
            format!(
                "{}: --gain must be NAME=DB (for example --gain LNA=24)",
                options.command
            )
        })?;
        if name.is_empty() {
            return Err(format!(
                "{}: --gain requires a non-empty gain name",
                options.command
            ));
        }
        let value =
            parse_f64(value, "--gain").map_err(|error| format!("{}: {error}", options.command))?;
        gains.insert(name.to_string(), value);
    }
    Ok(gains)
}

fn parse_command(command: String, values: Vec<(String, String)>) -> Result<Command, String> {
    let mut options = CommandOptions::new(command.clone(), values);
    let parsed = match command.as_str() {
        "app-status" => {
            options.finish()?;
            Command::AppStatus
        }
        "hardware-enumerate" => {
            options.finish()?;
            Command::HardwareEnumerate
        }
        "hardware-list" | "hardware-get-state" => {
            options.finish()?;
            Command::HardwareList
        }
        "hardware-configure" => {
            let device_id = options.take("--device-id")?;
            let direction = options
                .optional_parsed("--direction", |value, flag| {
                    StreamDirection::parse(value).ok_or_else(|| format!("{flag} must be rx or tx"))
                })?
                .unwrap_or(StreamDirection::Rx);
            let stream_index = options.optional_parsed("--stream-index", parse_usize)?;
            let frequency = options.optional_parsed("--frequency", parse_f64)?;
            let sample_rate = options.optional_parsed("--sample-rate", parse_f64)?;
            let bandwidth = options.optional_parsed("--bandwidth", parse_f64)?;
            let gains = parse_gains(&mut options)?;
            let sample_format = options.optional_parsed("--sample-format", |value, flag| {
                IqSampleFormat::parse(value)
                    .ok_or_else(|| format!("{flag} must be one of i8, i16, or f32"))
            })?;
            let full_scale = options.optional_parsed("--full-scale", parse_f64)?;
            let dc_block = options.optional_parsed("--dc-block", parse_bool)?;
            let active = options.optional_parsed("--active", parse_bool)?;
            options.finish()?;
            Command::HardwareConfigure {
                device_id,
                direction,
                stream_index,
                frequency,
                sample_rate,
                bandwidth,
                gains,
                sample_format,
                full_scale,
                dc_block,
                active,
            }
        }
        "hardware-set-active" => {
            let device_id = options.take("--device-id")?;
            let direction = options
                .optional_parsed("--direction", |value, flag| {
                    StreamDirection::parse(value).ok_or_else(|| format!("{flag} must be rx or tx"))
                })?
                .unwrap_or(StreamDirection::Rx);
            let stream_index = options.optional_parsed("--stream-index", parse_usize)?;
            let active = options.required_parsed("--active", parse_bool)?;
            options.finish()?;
            Command::HardwareSetActive {
                device_id,
                direction,
                stream_index,
                active,
            }
        }
        "preferences-get" => {
            options.finish()?;
            Command::PreferencesGet
        }
        "preferences-set" => {
            let target_bin_width_hz =
                options.optional_parsed("--target-bin-width-hz", parse_f64)?;
            let averaging_count = options.optional_parsed("--averaging-count", parse_usize)?;
            let processor_target_bin_width_hz =
                options.optional_parsed("--processor-target-bin-width-hz", parse_f64)?;
            let processing_batch_target_ms =
                options.optional_parsed("--processing-batch-target-ms", parse_f64)?;
            let continuous_recording_duration_seconds =
                options.optional_parsed("--continuous-recording-duration-seconds", parse_f64)?;
            let transmit_buffer_size_ms =
                options.optional_parsed("--transmit-buffer-size-ms", parse_f64)?;
            options.finish()?;
            Command::PreferencesSet {
                target_bin_width_hz,
                averaging_count,
                processor_target_bin_width_hz,
                processing_batch_target_ms,
                continuous_recording_duration_seconds,
                transmit_buffer_size_ms,
            }
        }
        "document-new" => {
            options.finish()?;
            Command::DocumentNew
        }
        "document-open" => {
            let path = PathBuf::from(options.required("--path")?);
            options.finish()?;
            Command::DocumentOpen { path }
        }
        "document-save" => {
            let path = PathBuf::from(options.required("--path")?);
            options.finish()?;
            Command::DocumentSave { path }
        }
        "document-get-state" => {
            options.finish()?;
            Command::DocumentGetState
        }
        "document-list-clips" => {
            options.finish()?;
            Command::DocumentListClips
        }
        "record-for" => {
            let duration = options.required_parsed("--seconds", parse_duration_seconds)?;
            let start_time = options.optional_parsed("--start-time", parse_nonnegative_f64)?;
            let name = options.take("--name")?;
            let output = options.take("--output")?;
            let save_alias = options.take("--save")?;
            if output.is_some() && save_alias.is_some() {
                return Err(
                    "record-for: specify only one of --output and its alias --save".to_string(),
                );
            }
            let output = output.or(save_alias).map(PathBuf::from);
            options.finish()?;
            Command::RecordFor {
                duration,
                start_time,
                name,
                output,
            }
        }
        "spectrogram-render-png" => {
            let clip_id = options.required_parsed("--clip-id", parse_usize)?;
            let output = PathBuf::from(options.required("--output")?);
            let time_range = options.optional_parsed("--time-range", parse_pair_f64)?;
            let frequency_range = options.optional_parsed("--frequency-range", parse_pair_f64)?;
            let width = options
                .optional_parsed("--width", parse_positive_u32)?
                .unwrap_or(DEFAULT_WIDTH);
            let height = options
                .optional_parsed("--height", parse_positive_u32)?
                .unwrap_or(DEFAULT_HEIGHT);
            let db_range = options.optional_parsed("--db-range", parse_db_range)?;
            options.finish()?;
            Command::SpectrogramRenderPng {
                clip_id,
                output,
                time_range,
                frequency_range,
                width,
                height,
                db_range,
            }
        }
        other => return Err(format!("unknown command {other:?}")),
    };
    Ok(parsed)
}

fn core_reply(reply: CoreReply, command: &str) -> Result<Value, String> {
    reply.map_err(|error| format!("{command}: {error:?}"))
}

/// Tick the core until the requested device/stream appears, or the timeout
/// expires. Callers then get a structured error from the hardware command if
/// enumeration genuinely found nothing.
fn wait_for_hardware(
    core: &mut Core,
    device_id: Option<&str>,
    direction: StreamDirection,
    stream_index: Option<usize>,
    timeout: Duration,
) {
    core.hardware_params.enumerate = true;
    let deadline = Instant::now() + timeout;
    loop {
        core.tick();
        let ready = core.hardware_params.devices.iter().any(|(id, device)| {
            let stream_count = match direction {
                StreamDirection::Rx => device.rx_streams.len(),
                StreamDirection::Tx => device.tx_streams.len(),
            };
            device_id.is_none_or(|target| target == id)
                && stream_count > 0
                && stream_index.is_none_or(|index| index < stream_count)
        });
        if ready || Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn record_for(
    core: &mut Core,
    duration: Duration,
    start_time: Option<f64>,
    name: Option<String>,
    output: Option<PathBuf>,
) -> Result<Value, String> {
    if let Some(playhead) = start_time {
        core_reply(
            core.execute(CoreCommand::PlaybackSeek { playhead }),
            "record-for",
        )?;
    }
    core_reply(core.execute(CoreCommand::RecordingStart), "record-for")?;
    let deadline = Instant::now()
        .checked_add(duration)
        .ok_or_else(|| "record-for: duration is outside the supported range".to_string())?;
    loop {
        core.tick();
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        std::thread::sleep(core.tick_interval().min(deadline - now));
    }
    core_reply(
        core.execute(CoreCommand::RecordingStop {
            name,
            path: output,
            recording_id: None,
        }),
        "record-for",
    )
}

fn execute_command(core: &mut Core, command: &Command) -> Result<Value, String> {
    match command {
        Command::AppStatus => core_reply(core.execute(CoreCommand::AppStatus), "app-status"),
        Command::HardwareEnumerate => {
            let result = core_reply(
                core.execute(CoreCommand::HardwareEnumerate),
                "hardware-enumerate",
            )?;
            core.tick();
            Ok(result)
        }
        Command::HardwareList => {
            core.tick();
            core_reply(core.execute(CoreCommand::HardwareGetState), "hardware-list")
        }
        Command::HardwareConfigure {
            device_id,
            direction,
            stream_index,
            frequency,
            sample_rate,
            bandwidth,
            gains,
            sample_format,
            full_scale,
            dc_block,
            active,
        } => {
            let changes = frequency.is_some()
                || sample_rate.is_some()
                || bandwidth.is_some()
                || !gains.is_empty()
                || sample_format.is_some()
                || full_scale.is_some()
                || dc_block.is_some()
                || active.is_some();
            if changes {
                wait_for_hardware(
                    core,
                    device_id.as_deref(),
                    *direction,
                    *stream_index,
                    Duration::from_secs(2),
                );
            }
            core_reply(
                core.execute(CoreCommand::HardwareConfigure {
                    direction: *direction,
                    device_id: device_id.clone(),
                    stream_index: *stream_index,
                    frequency: *frequency,
                    sample_rate: *sample_rate,
                    bandwidth: *bandwidth,
                    gains: if gains.is_empty() {
                        None
                    } else {
                        Some(gains.clone())
                    },
                    sample_format: *sample_format,
                    full_scale: *full_scale,
                    dc_block: *dc_block,
                    active: *active,
                }),
                "hardware-configure",
            )
        }
        Command::HardwareSetActive {
            device_id,
            direction,
            stream_index,
            active,
        } => {
            wait_for_hardware(
                core,
                device_id.as_deref(),
                *direction,
                *stream_index,
                Duration::from_secs(2),
            );
            core_reply(
                core.execute(CoreCommand::HardwareSetActive {
                    direction: *direction,
                    device_id: device_id.clone(),
                    stream_index: *stream_index,
                    active: *active,
                }),
                "hardware-set-active",
            )
        }
        Command::PreferencesGet => {
            core_reply(core.execute(CoreCommand::PreferencesGet), "preferences-get")
        }
        Command::PreferencesSet {
            target_bin_width_hz,
            averaging_count,
            processor_target_bin_width_hz,
            processing_batch_target_ms,
            continuous_recording_duration_seconds,
            transmit_buffer_size_ms,
        } => core_reply(
            core.execute(CoreCommand::PreferencesSet {
                target_bin_width_hz: *target_bin_width_hz,
                averaging_count: *averaging_count,
                processor_target_bin_width_hz: *processor_target_bin_width_hz,
                processing_batch_target_ms: *processing_batch_target_ms,
                continuous_recording_duration_seconds: *continuous_recording_duration_seconds,
                transmit_buffer_size_ms: *transmit_buffer_size_ms,
            }),
            "preferences-set",
        ),
        Command::DocumentNew => core_reply(core.execute(CoreCommand::DocumentNew), "document-new"),
        Command::DocumentOpen { path } => core_reply(
            core.execute(CoreCommand::DocumentOpen { path: path.clone() }),
            "document-open",
        ),
        Command::DocumentSave { path } => core_reply(
            core.execute(CoreCommand::DocumentSave { path: path.clone() }),
            "document-save",
        ),
        Command::DocumentGetState => core_reply(
            core.execute(CoreCommand::DocumentGetState),
            "document-get-state",
        ),
        Command::DocumentListClips => core_reply(
            core.execute(CoreCommand::DocumentListClips),
            "document-list-clips",
        ),
        Command::RecordFor {
            duration,
            start_time,
            name,
            output,
        } => record_for(core, *duration, *start_time, name.clone(), output.clone()),
        Command::SpectrogramRenderPng {
            clip_id,
            output,
            time_range,
            frequency_range,
            width,
            height,
            db_range,
        } => core_reply(
            core.execute(CoreCommand::SpectrogramRenderPng {
                clip_id: *clip_id,
                output: output.clone(),
                time_range: *time_range,
                frequency_range: *frequency_range,
                width: *width,
                height: *height,
                db_range: *db_range,
            }),
            "spectrogram-render-png",
        ),
    }
}

fn print_json(value: &Value) -> Result<(), String> {
    let text = serde_json::to_string(value)
        .map_err(|error| format!("could not serialize result: {error}"))?;
    println!("{text}");
    Ok(())
}

/// Run GPU initialization, treating a panic (for example from a broken EGL
/// context) as a structured initialization failure instead of crashing.
fn catch_init_panic<T>(init: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match catch_unwind(AssertUnwindSafe(init)) {
        Ok(result) => result,
        Err(payload) => {
            let message = if let Some(message) = payload.downcast_ref::<&str>() {
                (*message).to_string()
            } else if let Some(message) = payload.downcast_ref::<String>() {
                message.clone()
            } else {
                "unknown panic payload".to_string()
            };
            Err(format!("GPU initialization panicked: {message}"))
        }
    }
}

/// Create the CLI wgpu device and queue.
fn init_gpu() -> Result<(wgpu::Device, wgpu::Queue), String> {
    catch_init_panic(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|error| format!("no GPU adapter available for CLI mode: {error}"))?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr CLI wgpu device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|error| format!("could not create CLI wgpu device: {error}"))
    })
}

fn run(config: StartupConfig, commands: &[Command]) -> Result<(), String> {
    let (analysis, analysis_error) = match init_gpu() {
        Ok((device, queue)) => (Some(sdr::analysis::Analysis::new(device, queue)), None),
        Err(error) => (None, Some(error)),
    };
    if let Some(error) = &analysis_error {
        eprintln!("sdr-cli: GPU analysis unavailable: {error}");
    }

    let source: Box<dyn SignalSource> = if config.synthetic {
        if commands
            .iter()
            .any(|command| matches!(command, Command::RecordFor { .. }))
        {
            // Real-time chunks make the recorded clip duration match the
            // requested wall-clock duration without a radio.
            Box::new(SyntheticSource::realtime())
        } else {
            Box::new(SyntheticSource::new(config.synthetic_chunk_size))
        }
    } else {
        Box::new(Hardware::new())
    };

    // The synthetic source is a deterministic stand-in for tests and offline
    // runs; only a real hardware source reads and writes the hardware state.
    let state_store = if config.synthetic {
        None
    } else {
        StateStore::system()
    };
    let mut core = Core::new(
        AppMode::Headless,
        Some(source),
        analysis,
        PreferencesStore::system(),
        state_store,
    );
    if let Some(error) = analysis_error {
        core.mark_analysis_unavailable(error);
    }

    let result = (|| {
        for command in commands {
            let value = execute_command(&mut core, command)?;
            print_json(&value)?;
        }
        Ok(())
    })();
    core.shutdown();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(values: &[&str]) -> Result<(StartupConfig, Vec<Command>), String> {
        let args: Vec<String> = values.iter().map(|value| value.to_string()).collect();
        match parse_cli(&args)? {
            ParsedCli::Run { config, commands } => Ok((config, commands)),
            ParsedCli::Help => Err("help".to_string()),
        }
    }

    #[test]
    fn parses_ordered_command_stream_and_snake_case_aliases() {
        let (config, commands) = parse(&[
            "--source",
            "synthetic",
            "--synthetic-chunk-size",
            "512",
            "hardware_configure",
            "--frequency",
            "110000000",
            "--gain",
            "LNA=24",
            "--sample_format",
            "i16",
            "hardware-list",
            "document_open",
            "--path",
            "in.sdr",
        ])
        .unwrap();
        assert!(config.synthetic);
        assert_eq!(config.synthetic_chunk_size, 512);
        assert_eq!(commands.len(), 3);
        match &commands[0] {
            Command::HardwareConfigure {
                frequency,
                gains,
                sample_format,
                ..
            } => {
                assert_eq!(*frequency, Some(110_000_000.0));
                assert_eq!(gains["LNA"], 24.0);
                assert_eq!(*sample_format, Some(IqSampleFormat::I16));
            }
            other => panic!("unexpected first command: {other:?}"),
        }
        assert!(matches!(commands[1], Command::HardwareList));
        match &commands[2] {
            Command::DocumentOpen { path } => assert_eq!(path, &PathBuf::from("in.sdr")),
            other => panic!("unexpected third command: {other:?}"),
        }
    }

    #[test]
    fn startup_options_must_precede_commands() {
        assert!(parse(&["hardware-list", "--source", "synthetic"]).is_err());
        assert!(parse(&["--source", "synthetic"]).is_err());
        assert!(parse(&["hardware-list", "--synthetic-chunk-size", "256"]).is_err());
        assert!(parse(&["--source", "other", "hardware-list"]).is_err());
    }

    #[test]
    fn rejects_invalid_command_arguments() {
        assert!(parse(&["record-for", "--seconds", "0"]).is_err());
        assert!(parse(&["record-for", "--seconds", "1e300"]).is_err());
        assert!(parse(&["record-for", "--start-time", "-1"]).is_err());
        assert!(parse(&["record-for", "--output", "a", "--save", "b"]).is_err());
        assert!(parse(&["hardware-set-active"]).is_err());
        assert!(parse(&["hardware-set-active", "--active", "maybe"]).is_err());
        assert!(parse(&["hardware-configure", "--gain", "LNA"]).is_err());
        assert!(parse(&["hardware-configure", "--sample-format", "i24"]).is_err());
        assert!(
            parse(&[
                "spectrogram-render-png",
                "--clip-id",
                "0",
                "--output",
                "out.png",
                "--width",
                "0",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "spectrogram-render-png",
                "--clip-id",
                "0",
                "--output",
                "out.png",
                "--db-range",
                "0:-20",
            ])
            .is_err()
        );
    }

    #[test]
    fn executes_commands_in_argument_order() {
        let (_, commands) = parse(&[
            "hardware-list",
            "hardware-configure",
            "--frequency",
            "110000000",
            "--sample-rate",
            "20000000",
            "--gain",
            "LNA=24",
            "--stream-index",
            "0",
            "hardware-list",
        ])
        .unwrap();
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));

        let first = execute_command(&mut core, &commands[0]).unwrap();
        let stream = &first["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 100_000_000.0);

        let configured = execute_command(&mut core, &commands[1]).unwrap();
        let stream = &configured["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 110_000_000.0);
        assert_eq!(stream["sample_rate"], 20_000_000.0);
        assert_eq!(stream["gains"]["LNA"], 24.0);

        let third = execute_command(&mut core, &commands[2]).unwrap();
        let stream = &third["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 110_000_000.0);
        assert_eq!(stream["sample_rate"], 20_000_000.0);
    }

    #[test]
    fn preferences_set_accepts_processor_target_bin_width() {
        let (_, commands) = parse(&[
            "preferences-set",
            "--processor-target-bin-width-hz",
            "1250",
            "--processing-batch-target-ms",
            "30",
            "--transmit-buffer-size-ms",
            "75",
        ])
        .unwrap();
        match &commands[0] {
            Command::PreferencesSet {
                processor_target_bin_width_hz,
                processing_batch_target_ms,
                transmit_buffer_size_ms,
                ..
            } => {
                assert_eq!(*processor_target_bin_width_hz, Some(1250.0));
                assert_eq!(*processing_batch_target_ms, Some(30.0));
                assert_eq!(*transmit_buffer_size_ms, Some(75.0));
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let mut core = Core::without_gpu(None);
        let reply = execute_command(&mut core, &commands[0]).unwrap();
        assert_eq!(reply["processor_target_bin_width_hz"], 1250.0);
        assert_eq!(reply["processing_batch_target_ms"], 30.0);
        assert_eq!(reply["transmit_buffer_size_ms"], 75.0);
    }

    #[test]
    fn hardware_overrides_reach_the_synthetic_source() {
        let (_, commands) = parse(&[
            "hardware-configure",
            "--frequency",
            "110000000",
            "--sample-rate",
            "20000000",
            "--bandwidth",
            "20000000",
            "--gain",
            "LNA=24",
            "--stream-index",
            "0",
            "--active",
            "true",
        ])
        .unwrap();
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        execute_command(&mut core, &commands[0]).unwrap();

        let stream = &core.hardware_params.devices[SyntheticSource::DEVICE_ID].rx_streams[0];
        assert_eq!(stream.frequency, Some(110_000_000.0));
        assert_eq!(stream.sample_rate, Some(20_000_000.0));
        assert_eq!(stream.bandwidth, Some(20_000_000.0));
        assert_eq!(stream.gains["LNA"], 24.0);
        assert!(stream.active);

        core.tick();
        assert_eq!(core.last_active_streams.len(), 1);
        assert_eq!(core.last_active_streams[0].1.frequency, 110_000_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 20_000_000.0);
    }

    #[test]
    fn record_for_saves_and_reloads_the_document() {
        let dir = std::env::temp_dir().join(format!(
            "sdr-cli-record-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("capture.sdr");

        let Ok((device, queue)) = init_gpu() else {
            eprintln!("no GPU adapter, skipping record+reload test");
            return;
        };
        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(SyntheticSource::realtime())),
            Some(sdr::analysis::Analysis::new(device.clone(), queue.clone())),
            None,
            None,
        );
        let result = record_for(
            &mut core,
            Duration::from_secs_f64(0.4),
            None,
            Some("Capture".to_string()),
            Some(path.clone()),
        )
        .unwrap();

        assert_eq!(result["clips"].as_array().unwrap().len(), 1);
        assert_eq!(result["clips"][0]["name"], "Capture");
        let duration = result["duration_seconds"].as_f64().unwrap();
        assert!(
            (duration - 0.4).abs() < 0.1,
            "recorded {duration} s for a 0.4 s request"
        );
        assert_eq!(result["saved"], path.display().to_string());

        let stored = sdr::document::read_stored_document(&path).unwrap();
        let mut loaded =
            sdr::core_state::CoreState::new(device.limits().max_storage_buffer_binding_size);
        loaded
            .load_from_stored(stored, Some((&device, &queue)))
            .unwrap();
        assert_eq!(loaded.document.clips.len(), 1);
        let clip = loaded.document.clips.values().next().unwrap();
        let loaded_duration = clip.descriptor.time(clip.chunks.end_index() as f64)
            - clip.descriptor.time(clip.chunks.start_index() as f64);
        assert!((loaded_duration - 0.4).abs() < 0.1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn record_then_render_writes_a_png() {
        let Ok((device, queue)) = init_gpu() else {
            eprintln!("no GPU adapter, skipping record+render test");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "sdr-cli-record-render-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let document_path = dir.join("capture.sdr");
        let png_path = dir.join("capture.png");

        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(SyntheticSource::realtime())),
            Some(sdr::analysis::Analysis::new(device, queue)),
            None,
            None,
        );
        record_for(
            &mut core,
            Duration::from_millis(300),
            None,
            Some("Capture".to_string()),
            Some(document_path.clone()),
        )
        .unwrap();
        let clip_id = *core.document.document.clips.keys().next().unwrap();

        let (_, commands) = parse(&[
            "spectrogram-render-png",
            "--clip-id",
            &clip_id.to_string(),
            "--output",
            png_path.to_str().unwrap(),
            "--width",
            "320",
            "--height",
            "240",
        ])
        .unwrap();
        let metadata = execute_command(&mut core, &commands[0]).unwrap();
        assert_eq!(metadata["clip_id"], clip_id);
        assert_eq!(metadata["width"], 320);
        assert_eq!(metadata["height"], 240);

        let bytes = std::fs::read(&png_path).unwrap();
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
