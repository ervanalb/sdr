//! Headless SDR runner.
//!
//! Creates its own wgpu device without eframe/winit, owns a [`Core`] on the
//! main thread, and serves MCP over stdio when `--mcp stdio` is given. No
//! window, swapchain, or spectrogram work exists in this process; the core
//! tick runs hardware, recording, document, analysis, and expiry only.

use sdr::core::{AppMode, Core, CoreCommand, CoreHandle, drain_commands};
use sdr::hardware::{Hardware, SignalSource, SyntheticSource};
use sdr::preferences::PreferencesStore;
use sdr::spectrogram_render::{DEFAULT_HEIGHT, DEFAULT_WIDTH};
use sdr::state::StateStore;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn main() {
    env_logger::init();
    if let Err(error) = run() {
        eprintln!("sdr-headless: {error}");
        std::process::exit(1);
    }
}

struct Options {
    mcp_stdio: bool,
    synthetic: bool,
    synthetic_chunk_size: usize,
    open: Option<PathBuf>,
    frequency: Option<f64>,
    sample_rate: Option<f64>,
    bandwidth: Option<f64>,
    gains: Vec<(String, f64)>,
    device_id: Option<String>,
    stream_index: Option<usize>,
    activate: bool,
    deactivate: bool,
    list_hardware: bool,
    record_seconds: Option<f64>,
    save: Option<PathBuf>,
    name: Option<String>,
    render_png: Option<PathBuf>,
    render_clip: Option<usize>,
    render_time: Option<(f64, f64)>,
    render_freq: Option<(f64, f64)>,
    render_size: Option<(u32, u32)>,
    render_db: Option<(f32, f32)>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            mcp_stdio: false,
            synthetic: false,
            synthetic_chunk_size: 256,
            open: None,
            frequency: None,
            sample_rate: None,
            bandwidth: None,
            gains: Vec::new(),
            device_id: None,
            stream_index: None,
            activate: false,
            deactivate: false,
            list_hardware: false,
            record_seconds: None,
            save: None,
            name: None,
            render_png: None,
            render_clip: None,
            render_time: None,
            render_freq: None,
            render_size: None,
            render_db: None,
        }
    }
}

fn parse_args() -> Result<Options, String> {
    parse_args_from(std::env::args().skip(1))
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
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

/// Parse a `START:END` pair of finite numbers.
fn parse_pair(value: &str, flag: &str) -> Result<(f64, f64), String> {
    let (first, second) = value
        .split_once(':')
        .ok_or_else(|| format!("{flag} must be START:END"))?;
    Ok((parse_f64(first, flag)?, parse_f64(second, flag)?))
}

/// Parse a `WIDTHxHEIGHT` output size.
fn parse_size(value: &str, flag: &str) -> Result<(u32, u32), String> {
    let (width, height) = value
        .split_once('x')
        .or_else(|| value.split_once('X'))
        .ok_or_else(|| format!("{flag} must be WIDTHxHEIGHT"))?;
    let width: u32 = width
        .parse()
        .map_err(|_| format!("{flag} width must be a positive integer"))?;
    let height: u32 = height
        .parse()
        .map_err(|_| format!("{flag} height must be a positive integer"))?;
    if width == 0 || height == 0 {
        return Err(format!("{flag} width and height must be positive"));
    }
    Ok((width, height))
}

fn parse_args_from(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mcp" => {
                let transport = next_value(&mut args, "--mcp")?;
                if transport != "stdio" {
                    return Err(format!(
                        "unsupported MCP transport {transport:?}; only stdio is implemented"
                    ));
                }
                options.mcp_stdio = true;
            }
            "--source" => {
                let source = next_value(&mut args, "--source")?;
                match source.as_str() {
                    "hardware" => options.synthetic = false,
                    "synthetic" => options.synthetic = true,
                    other => return Err(format!("unknown source {other:?}")),
                }
            }
            "--synthetic-chunk-size" => {
                let value = next_value(&mut args, "--synthetic-chunk-size")?;
                options.synthetic_chunk_size = value
                    .parse()
                    .map_err(|_| "--synthetic-chunk-size must be a positive integer".to_string())?;
                if options.synthetic_chunk_size == 0 {
                    return Err("--synthetic-chunk-size must be positive".to_string());
                }
            }
            "--open" => {
                options.open = Some(PathBuf::from(next_value(&mut args, "--open")?));
            }
            "--frequency" => {
                let value = next_value(&mut args, "--frequency")?;
                options.frequency = Some(parse_f64(&value, "--frequency")?);
            }
            "--sample-rate" => {
                let value = next_value(&mut args, "--sample-rate")?;
                options.sample_rate = Some(parse_f64(&value, "--sample-rate")?);
            }
            "--bandwidth" => {
                let value = next_value(&mut args, "--bandwidth")?;
                options.bandwidth = Some(parse_f64(&value, "--bandwidth")?);
            }
            "--gain" => {
                let spec = next_value(&mut args, "--gain")?;
                let (name, value) = spec.split_once('=').ok_or_else(|| {
                    "--gain must be NAME=DB (for example --gain LNA=24)".to_string()
                })?;
                if name.is_empty() {
                    return Err("--gain requires a non-empty gain name".to_string());
                }
                options
                    .gains
                    .push((name.to_string(), parse_f64(value, "--gain")?));
            }
            "--device-id" => {
                options.device_id = Some(next_value(&mut args, "--device-id")?);
            }
            "--stream-index" => {
                let value = next_value(&mut args, "--stream-index")?;
                options.stream_index =
                    Some(value.parse().map_err(|_| {
                        "--stream-index must be a non-negative integer".to_string()
                    })?);
            }
            "--activate" => options.activate = true,
            "--deactivate" => options.deactivate = true,
            "--list-hardware" => options.list_hardware = true,
            "--record-seconds" => {
                let value = next_value(&mut args, "--record-seconds")?;
                let seconds = parse_f64(&value, "--record-seconds")?;
                sdr::mcp::checked_job_duration("--record-seconds", seconds)?;
                options.record_seconds = Some(seconds);
            }
            "--save" => {
                options.save = Some(PathBuf::from(next_value(&mut args, "--save")?));
            }
            "--name" => {
                options.name = Some(next_value(&mut args, "--name")?);
            }
            "--render-png" => {
                options.render_png = Some(PathBuf::from(next_value(&mut args, "--render-png")?));
            }
            "--render-clip" => {
                let value = next_value(&mut args, "--render-clip")?;
                options.render_clip = Some(
                    value
                        .parse()
                        .map_err(|_| "--render-clip must be a non-negative integer".to_string())?,
                );
            }
            "--render-time" => {
                let value = next_value(&mut args, "--render-time")?;
                options.render_time = Some(parse_pair(&value, "--render-time")?);
            }
            "--render-freq" => {
                let value = next_value(&mut args, "--render-freq")?;
                options.render_freq = Some(parse_pair(&value, "--render-freq")?);
            }
            "--render-size" => {
                let value = next_value(&mut args, "--render-size")?;
                options.render_size = Some(parse_size(&value, "--render-size")?);
            }
            "--render-db" => {
                let value = next_value(&mut args, "--render-db")?;
                let (min, max) = parse_pair(&value, "--render-db")?;
                options.render_db = Some((min as f32, max as f32));
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: sdr-headless [--mcp stdio] [--source hardware|synthetic] \
                     [--synthetic-chunk-size N] [--open FILE.sdr] \
                     [--frequency HZ] [--sample-rate HZ] [--bandwidth HZ] \
                     [--gain NAME=DB ...] [--device-id ID] [--stream-index N] \
                     [--activate|--deactivate] [--list-hardware] \
                     [--record-seconds S] [--save PATH] [--name NAME] \
                     [--render-png PATH --render-clip ID \
                     [--render-time START:END] [--render-freq LOW:HIGH] \
                     [--render-size WxH] [--render-db MIN:MAX]]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if options.activate && options.deactivate {
        return Err("--activate and --deactivate are mutually exclusive".to_string());
    }
    if options.save.is_some() && options.record_seconds.is_none() {
        return Err("--save requires --record-seconds".to_string());
    }
    if options.name.is_some() && options.record_seconds.is_none() {
        return Err("--name requires --record-seconds".to_string());
    }
    if options.render_png.is_some() && options.render_clip.is_none() {
        return Err("--render-png requires --render-clip".to_string());
    }
    if options.render_png.is_none() && options.render_clip.is_some() {
        return Err("--render-clip requires --render-png".to_string());
    }
    if options.render_png.is_none()
        && (options.render_time.is_some()
            || options.render_freq.is_some()
            || options.render_size.is_some()
            || options.render_db.is_some())
    {
        return Err(
            "--render-time, --render-freq, --render-size, and --render-db require --render-png"
                .to_string(),
        );
    }
    if let Some((min, max)) = options.render_db
        && (!min.is_finite() || !max.is_finite() || max <= min)
    {
        return Err("--render-db must be MIN:MAX with MAX greater than MIN".to_string());
    }
    Ok(options)
}

/// Tick the core until the requested device/stream appears, or the timeout
/// expires. Callers then get a structured error from the hardware command if
/// enumeration genuinely found nothing.
fn wait_for_hardware(
    core: &mut Core,
    device_id: Option<&str>,
    stream_index: Option<usize>,
    timeout: Duration,
) {
    core.hardware_params.enumerate = true;
    let deadline = Instant::now() + timeout;
    loop {
        core.tick();
        let ready = core.hardware_params.devices.iter().any(|(id, device)| {
            device_id.map_or(true, |target| target == id)
                && !device.rx_streams.is_empty()
                && stream_index.map_or(true, |index| index < device.rx_streams.len())
        });
        if ready || Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Apply CLI hardware overrides through the same core commands MCP uses.
fn apply_hardware_options(core: &mut Core, options: &Options) -> Result<(), String> {
    let configures = options.frequency.is_some()
        || options.sample_rate.is_some()
        || options.bandwidth.is_some()
        || !options.gains.is_empty();
    let changes_active = options.activate || options.deactivate;
    if !configures && !changes_active {
        return Ok(());
    }

    wait_for_hardware(
        core,
        options.device_id.as_deref(),
        options.stream_index,
        Duration::from_secs(2),
    );

    if configures {
        let gains = if options.gains.is_empty() {
            None
        } else {
            Some(options.gains.iter().cloned().collect::<BTreeMap<_, _>>())
        };
        core.execute(CoreCommand::HardwareConfigure {
            device_id: options.device_id.clone(),
            stream_index: options.stream_index,
            frequency: options.frequency,
            sample_rate: options.sample_rate,
            bandwidth: options.bandwidth,
            gains,
            sample_format: None,
            full_scale: None,
            active: None,
        })
        .map_err(|error| format!("hardware configuration failed: {error:?}"))?;
    }

    if changes_active {
        core.execute(CoreCommand::HardwareSetActive {
            device_id: options.device_id.clone(),
            stream_index: options.stream_index,
            active: options.activate,
        })
        .map_err(|error| format!("hardware activation failed: {error:?}"))?;
    }
    Ok(())
}

/// Record for a wall-clock duration while the caller's tick closure keeps
/// draining commands and ticking the core, then stop and optionally save.
fn record_for_duration(
    core: &mut Core,
    mut tick: impl FnMut(&mut Core),
    seconds: f64,
    name: Option<String>,
    save: Option<PathBuf>,
) -> Result<serde_json::Value, String> {
    let duration = sdr::mcp::checked_job_duration("seconds", seconds)
        .map_err(|message| format!("invalid recording duration: {message}"))?;
    core.execute(CoreCommand::RecordingStart)
        .map_err(|error| format!("could not start recording: {error:?}"))?;
    let deadline = Instant::now() + duration;
    loop {
        tick(core);
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        std::thread::sleep(core.tick_interval().min(deadline - now));
    }
    core.execute(CoreCommand::RecordingStop {
        name,
        path: save,
        recording_id: None,
    })
    .map_err(|error| format!("could not stop recording: {error:?}"))
}

/// Whether a one-shot run should exit as soon as recording finishes.
///
/// A requested render must still run after the recording, and an MCP server
/// must stay up, so both fall through to the code after the recording block.
fn should_exit_after_recording(options: &Options) -> bool {
    !options.mcp_stdio && options.render_png.is_none()
}

/// Render the requested clip to a PNG through the core's GPU render path.
fn render_png(core: &mut Core, options: &Options) -> Result<serde_json::Value, String> {
    let output = options
        .render_png
        .clone()
        .ok_or_else(|| "--render-png is required".to_string())?;
    let clip_id = options
        .render_clip
        .ok_or_else(|| "--render-clip is required".to_string())?;
    let (width, height) = options
        .render_size
        .unwrap_or((DEFAULT_WIDTH, DEFAULT_HEIGHT));
    core.execute(CoreCommand::SpectrogramRenderPng {
        clip_id,
        output,
        time_range: options.render_time,
        frequency_range: options.render_freq,
        width,
        height,
        db_range: options.render_db,
    })
    .map_err(|error| format!("spectrogram render failed: {error:?}"))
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

/// Create the headless wgpu device and queue.
fn init_gpu() -> Result<(wgpu::Device, wgpu::Queue), String> {
    catch_init_panic(|| {
        // An instance without a display handle, the default adapter, and the
        // adapter's limits (matching the GUI device descriptor).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|error| format!("no GPU adapter available for headless mode: {error}"))?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr headless wgpu device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|error| format!("could not create headless wgpu device: {error}"))
    })
}

/// Install a handler for SIGINT and SIGTERM that requests the same clean
/// shutdown as the `app_shutdown` command.
fn install_signal_handler() -> Result<Arc<AtomicBool>, String> {
    let requested = Arc::new(AtomicBool::new(false));
    let handler_requested = requested.clone();
    ctrlc::set_handler(move || {
        handler_requested.store(true, Ordering::SeqCst);
    })
    .map_err(|error| format!("could not install SIGINT/SIGTERM handler: {error}"))?;
    Ok(requested)
}

/// Print a result value. Under `--mcp stdio`, stdout carries JSON-RPC
/// responses, so CLI reports go to stderr instead.
fn print_json(value: &serde_json::Value, mcp_stdio: bool) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("could not serialize result: {error}"))?;
    if mcp_stdio {
        eprintln!("{text}");
    } else {
        println!("{text}");
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let options = parse_args()?;

    let signal_shutdown = install_signal_handler()?;

    let (analysis, analysis_error) = match init_gpu() {
        Ok((device, queue)) => (Some(sdr::analysis::Analysis::new(device, queue)), None),
        Err(error) => (None, Some(error)),
    };
    if let Some(error) = &analysis_error {
        eprintln!("sdr-headless: GPU analysis unavailable: {error}");
    }

    let source: Box<dyn SignalSource> = if options.synthetic {
        if options.record_seconds.is_some() {
            // Real-time chunks make the recorded clip duration match the
            // requested wall-clock duration without a radio.
            Box::new(SyntheticSource::realtime())
        } else {
            Box::new(SyntheticSource::new(options.synthetic_chunk_size))
        }
    } else {
        Box::new(Hardware::new())
    };

    // The synthetic source is a deterministic stand-in for tests and offline
    // runs; only a real hardware source reads and writes the hardware state.
    let state_store = if options.synthetic {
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
        // Keep the process running (hardware, document, and MCP still work)
        // but report the structured `unavailable` analysis state.
        core.mark_analysis_unavailable(error);
    }

    if let Some(path) = &options.open {
        core.execute(CoreCommand::DocumentOpen { path: path.clone() })
            .map_err(|error| format!("could not open {}: {error:?}", path.display()))?;
    }

    // Hardware overrides are applied before recording or streaming starts.
    apply_hardware_options(&mut core, &options)?;

    if options.list_hardware {
        // Reflect the overrides in the emitted stream descriptors too.
        core.tick();
        let state = core.hardware_state_json();
        print_json(&state, options.mcp_stdio)?;
        core.shutdown();
        return Ok(());
    }

    let (job_sender, job_receiver) = mpsc::channel();
    let closed = Arc::new(AtomicBool::new(false));
    if options.mcp_stdio {
        let handle = CoreHandle::new(job_sender);
        let closed = closed.clone();
        std::thread::Builder::new()
            .name("sdr-mcp-stdio".to_string())
            .spawn(move || sdr::mcp::serve_stdio(handle, closed))
            .map_err(|error| format!("could not start MCP server: {error}"))?;
    }

    if let Some(seconds) = options.record_seconds {
        let result = record_for_duration(
            &mut core,
            |core| {
                drain_commands(&job_receiver, core);
                core.tick();
            },
            seconds,
            options.name.clone(),
            options.save.clone(),
        )?;
        print_json(&result, options.mcp_stdio)?;
        if should_exit_after_recording(&options) {
            core.shutdown();
            return Ok(());
        }
    }

    // A render may follow `--open` or a completed recording. Under
    // `--mcp stdio` the server stays up afterwards; otherwise the process
    // exits after writing the PNG.
    if options.render_png.is_some() {
        let result = render_png(&mut core, &options)?;
        print_json(&result, options.mcp_stdio)?;
        if !options.mcp_stdio {
            core.shutdown();
            return Ok(());
        }
    }

    while !core.shutdown_requested
        && !closed.load(Ordering::SeqCst)
        && !signal_shutdown.load(Ordering::SeqCst)
    {
        drain_commands(&job_receiver, &mut core);
        core.tick();
        std::thread::sleep(core.tick_interval());
    }

    if signal_shutdown.load(Ordering::SeqCst) {
        log::info!("received SIGINT/SIGTERM; shutting down cleanly");
    }

    // Same clean shutdown as `app_shutdown`: stop streams, save preferences.
    core.shutdown();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_init_errors_are_preserved() {
        let result = catch_init_panic(|| Err::<(), _>("no GPU adapter available".to_string()));
        assert_eq!(result.unwrap_err(), "no GPU adapter available".to_string());
    }

    #[test]
    fn gpu_init_panics_become_structured_errors() {
        let result = catch_init_panic(|| -> Result<(), String> {
            panic!("eglMakeCurrent failed");
        });
        let error = result.unwrap_err();
        assert!(
            error.contains("GPU initialization panicked") && error.contains("eglMakeCurrent"),
            "unexpected error: {error}"
        );
    }

    fn parse(values: &[&str]) -> Result<Options, String> {
        parse_args_from(values.iter().map(|value| value.to_string()))
    }

    #[test]
    fn parses_hardware_and_recording_flags() {
        let options = parse(&[
            "--frequency",
            "110000000",
            "--sample-rate",
            "20000000",
            "--bandwidth",
            "20000000",
            "--gain",
            "LNA=24",
            "--gain",
            "VGA=30",
            "--device-id",
            "synthetic-0",
            "--stream-index",
            "0",
            "--activate",
            "--record-seconds",
            "2.5",
            "--save",
            "out.sdr",
            "--name",
            "Capture",
        ])
        .unwrap();

        assert_eq!(options.frequency, Some(110_000_000.0));
        assert_eq!(options.sample_rate, Some(20_000_000.0));
        assert_eq!(options.bandwidth, Some(20_000_000.0));
        assert_eq!(
            options.gains,
            vec![("LNA".to_string(), 24.0), ("VGA".to_string(), 30.0)]
        );
        assert_eq!(options.device_id.as_deref(), Some("synthetic-0"));
        assert_eq!(options.stream_index, Some(0));
        assert!(options.activate);
        assert_eq!(options.record_seconds, Some(2.5));
        assert_eq!(options.save, Some(PathBuf::from("out.sdr")));
        assert_eq!(options.name.as_deref(), Some("Capture"));
    }

    #[test]
    fn rejects_conflicting_or_incomplete_recording_flags() {
        assert!(parse(&["--activate", "--deactivate"]).is_err());
        assert!(parse(&["--save", "out.sdr"]).is_err());
        assert!(parse(&["--name", "Capture"]).is_err());
        assert!(parse(&["--record-seconds", "0"]).is_err());
        assert!(parse(&["--record-seconds", "1e300"]).is_err());
        assert!(parse(&["--gain", "LNA"]).is_err());
    }

    #[test]
    fn parses_render_flags() {
        let options = parse(&[
            "--open",
            "capture.sdr",
            "--render-png",
            "out.png",
            "--render-clip",
            "3",
            "--render-time",
            "1.0:2.5",
            "--render-freq",
            "100000000:100200000",
            "--render-size",
            "800x600",
            "--render-db",
            "-90:-20",
        ])
        .unwrap();

        assert_eq!(options.open, Some(PathBuf::from("capture.sdr")));
        assert_eq!(options.render_png, Some(PathBuf::from("out.png")));
        assert_eq!(options.render_clip, Some(3));
        assert_eq!(options.render_time, Some((1.0, 2.5)));
        assert_eq!(options.render_freq, Some((100_000_000.0, 100_200_000.0)));
        assert_eq!(options.render_size, Some((800, 600)));
        assert_eq!(options.render_db, Some((-90.0, -20.0)));
    }

    #[test]
    fn rejects_incomplete_render_flags() {
        assert!(parse(&["--render-png", "out.png"]).is_err());
        assert!(parse(&["--render-clip", "1"]).is_err());
        assert!(parse(&["--render-time", "1:2"]).is_err());
        assert!(
            parse(&[
                "--render-png",
                "out.png",
                "--render-clip",
                "1",
                "--render-time",
                "1"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--render-png",
                "out.png",
                "--render-clip",
                "1",
                "--render-size",
                "0x10"
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--render-png",
                "out.png",
                "--render-clip",
                "1",
                "--render-db",
                "0:-20"
            ])
            .is_err()
        );
    }

    #[test]
    fn recording_exits_early_only_when_no_render_is_requested() {
        let record_only = parse(&["--record-seconds", "1", "--save", "out.sdr"]).unwrap();
        assert!(should_exit_after_recording(&record_only));

        let with_render = parse(&[
            "--record-seconds",
            "1",
            "--save",
            "out.sdr",
            "--render-png",
            "out.png",
            "--render-clip",
            "0",
        ])
        .unwrap();
        assert!(
            !should_exit_after_recording(&with_render),
            "a requested render must fall through after recording"
        );

        let serving = parse(&["--record-seconds", "1", "--mcp", "stdio"]).unwrap();
        assert!(!should_exit_after_recording(&serving));
    }

    #[test]
    fn cli_record_then_render_writes_a_png() {
        let Ok((device, queue)) = init_gpu() else {
            eprintln!("no GPU adapter, skipping record+render test");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "sdr-headless-record-render-{}-{}",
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
        // Record and save exactly as the one-shot CLI path does.
        record_for_duration(
            &mut core,
            |core| {
                core.tick();
            },
            0.3,
            Some("Capture".to_string()),
            Some(document_path.clone()),
        )
        .unwrap();
        let clip_id = *core.document.document.clips.keys().next().unwrap();

        let png_string = png_path.to_str().unwrap().to_string();
        let clip_string = clip_id.to_string();
        let options = parse(&[
            "--record-seconds",
            "0.3",
            "--save",
            document_path.to_str().unwrap(),
            "--render-png",
            &png_string,
            "--render-clip",
            &clip_string,
            "--render-size",
            "320x240",
        ])
        .unwrap();
        // The combined invocation must not exit before the render block.
        assert!(!should_exit_after_recording(&options));
        let metadata = render_png(&mut core, &options).unwrap();
        assert_eq!(metadata["clip_id"], clip_id);
        assert_eq!(metadata["width"], 320);
        assert_eq!(metadata["height"], 240);

        let bytes = std::fs::read(&png_path).unwrap();
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn headless_idle_ticks_do_no_spectrogram_work() {
        // The GUI frontend is the only place that computes spectrogram tiles;
        // headless idling (including live captures) must leave the counter
        // untouched. This is the headless-binary counterpart to the core's
        // `tick_does_not_compute_spectrograms` test.
        let before = sdr::document_graphics::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        let start = core.prev_time;
        for i in 1..=20 {
            core.tick_at(start + chrono::Duration::milliseconds(20 * i));
        }
        let after = sdr::document_graphics::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        assert_eq!(before, after, "headless idle must not touch graphics");
    }

    #[test]
    fn hardware_overrides_reach_the_synthetic_source() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        let options = parse(&[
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
            "--activate",
        ])
        .unwrap();

        apply_hardware_options(&mut core, &options).unwrap();

        let stream = &core.hardware_params.devices[SyntheticSource::DEVICE_ID].rx_streams[0];
        assert_eq!(stream.frequency, Some(110_000_000.0));
        assert_eq!(stream.sample_rate, Some(20_000_000.0));
        assert_eq!(stream.bandwidth, Some(20_000_000.0));
        assert_eq!(stream.gains["LNA"].value, 24.0);
        assert!(stream.active);

        // The next tick applies the configuration to the emitted stream.
        core.tick();
        assert_eq!(core.last_active_streams.len(), 1);
        assert_eq!(core.last_active_streams[0].1.frequency, 110_000_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 20_000_000.0);
    }

    #[test]
    fn cli_record_path_records_saves_and_loads() {
        let dir = std::env::temp_dir().join(format!(
            "sdr-headless-record-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("capture.sdr");

        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::realtime())));
        let result = record_for_duration(
            &mut core,
            |core| {
                core.tick();
            },
            0.4,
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

        let loaded = sdr::document::ActiveDocument::load_from_file(&path).unwrap();
        assert_eq!(loaded.document.clips.len(), 1);
        let clip = loaded.document.clips.values().next().unwrap();
        let loaded_duration = clip.descriptor.time(clip.chunks.end_index() as f64)
            - clip.descriptor.time(clip.chunks.start_index() as f64);
        assert!((loaded_duration - 0.4).abs() < 0.1);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
