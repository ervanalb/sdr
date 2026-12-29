//! Reproducible benchmark for the FM GPU chain (ticket 0003).
//!
//! Drives the production FM demodulator / `ClipProcessor` path the way the
//! analysis worker does: incoming IQ chunks are accumulated at the configured
//! processing cadence, uploaded once to a shared batch buffer, and delivered
//! to every attached processor in lockstep. All processors share one clip
//! chain, so the shared STFT runs once per batch and each batch costs one
//! submission regardless of processor count. `--batch-targets` varies the
//! global cadence target; `--flush-chunks` varies how many hardware chunks are
//! added between drain opportunities while the cadence controls submitted
//! batch sizes.
//! Optional `SDR_FM_PERF` instrumentation splits the time into stages.
//!
//! Examples:
//!
//! ```text
//! # 20 MSPS broadcast-FM fixture, 1/3/5 processors, 5/15/30 ms cadence and
//! # 5/15/30 ms batch targets
//! cargo run --release --bin fm_bench -- \
//!     --input /path/to/test_broadcast_fm.sdr --seconds 1 \
//!     --processors 1,3,5 --flush-chunks 1,3,6 --batch-targets 5,15,30
//!
//! # In-chain marginal STFT A/B: N recorded passes vs one, one submit/poll
//! cargo run --release --bin fm_bench -- \
//!     --input /path/to/test_broadcast_fm.sdr --stft-only \
//!     --stft-processors 1,2,4,8 --stft-batches 1,3
//!
//! # Dump the first N chunks as contiguous CS8 for the CPU baseline
//! cargo run --release --bin fm_bench -- \
//!     --input /path/to/test_broadcast_fm.sdr --chunks 200 --dump-cs8 /tmp/clip.cs8
//! ```
//!
//! Measurements are reported for steady state and for clip start separately.

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use num_complex::Complex;
use pollster::block_on;
use sdr::{
    Stft, TypedBufferSlice,
    batch::{BatchCadence, IqFormat, processor_quantum_samples},
    core_state::CoreState,
    document::ClipDescriptor,
    fm_perf::{self, Counter},
    hardware::{RawIqSamples, STREAM_CHUNK_PERIOD},
    processor::{
        BatchInput, Processor, ProcessorGroup, ProcessorHistory, fm::FmProcessorParameters,
        new_processor_group,
    },
};

// ---------------------------------------------------------------------------
// Input sources
// ---------------------------------------------------------------------------

struct Input {
    descriptor: ClipDescriptor,
    source: Source,
    label: String,
}

enum Source {
    /// Chunks owned by the bench.
    Owned(Vec<RawIqSamples>),
}

impl Input {
    fn len(&self) -> usize {
        match &self.source {
            Source::Owned(chunks) => chunks.len(),
        }
    }

    fn chunk(&self, index: usize) -> &RawIqSamples {
        match &self.source {
            Source::Owned(chunks) => &chunks[index],
        }
    }
}

fn load_sdr(gpu: &Gpu, path: &PathBuf) -> Result<Input, String> {
    let stored = sdr::document::read_stored_document(path)
        .map_err(|error| format!("load {path:?}: {error}"))?;
    let mut state = CoreState::new(gpu.device.limits().max_storage_buffer_binding_size);
    state
        .load_from_stored(stored, Some((&gpu.device, &gpu.queue)))
        .map_err(|error| format!("load {path:?}: {error}"))?;
    let (&clip_id, clip) = state
        .document
        .clips
        .iter()
        .next()
        .ok_or_else(|| format!("{path:?} contains no clips"))?;
    let descriptor = clip.descriptor.clone();
    let data = state
        .resolve_clip(clip_id)
        .ok_or_else(|| format!("{path:?}: clip {clip_id} has missing chunks"))?;
    let mut chunks = Vec::with_capacity(data.chunks.len());
    for chunk in data.chunks.iter() {
        chunks.push(
            chunk
                .read_samples()
                .map_err(|error| format!("read {path:?}: {error}"))?,
        );
    }
    Ok(Input {
        descriptor,
        source: Source::Owned(chunks),
        label: format!("{path:?} (clip {clip_id})"),
    })
}

/// Write the first `total_chunks` CS8 chunks back to back, using the same
/// loader the GPU benchmark uses so the CPU baseline sees identical bytes.
fn dump_cs8(input: &Input, path: &Path, total_chunks: usize) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|error| format!("create {path:?}: {error}"))?;
    let mut writer = std::io::BufWriter::new(file);
    for index in 0..total_chunks {
        match input.chunk(index) {
            RawIqSamples::CS8(samples) => writer
                .write_all(bytemuck::cast_slice(samples))
                .map_err(|error| format!("write {path:?}: {error}"))?,
            RawIqSamples::CS16 { .. } => {
                return Err("--dump-cs8 currently supports CS8 input only".into());
            }
            RawIqSamples::CF32(_) => {
                return Err("--dump-cs8 currently supports CS8 input only".into());
            }
        }
    }
    writer
        .flush()
        .map_err(|error| format!("flush {path:?}: {error}"))
}

fn load_raw(
    path: &PathBuf,
    sample_rate: f64,
    center_frequency: f64,
    format: &str,
) -> Result<Input, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {path:?}: {error}"))?;
    let chunk_size = (STREAM_CHUNK_PERIOD * sample_rate).round() as usize;
    let sample_bytes = match format {
        "cs8" => 2,
        "cf32" => 8,
        other => return Err(format!("unknown raw format {other:?} (use cs8 or cf32)")),
    };
    let chunk_bytes = chunk_size * sample_bytes;
    let mut chunks = Vec::new();
    for chunk in bytes.chunks_exact(chunk_bytes) {
        let samples = match format {
            "cs8" => RawIqSamples::CS8(
                chunk
                    .chunks_exact(2)
                    .map(|sample| Complex::new(sample[0] as i8, sample[1] as i8))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            _ => RawIqSamples::CF32(
                chunk
                    .chunks_exact(8)
                    .map(|sample| {
                        Complex::new(
                            f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]),
                            f32::from_le_bytes([sample[4], sample[5], sample[6], sample[7]]),
                        )
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        };
        chunks.push(samples);
    }
    Ok(Input {
        descriptor: ClipDescriptor {
            name: "raw".into(),
            direction: sdr::document::ClipDirection::Receive,
            frequency: center_frequency,
            sample_rate,
            reference_time: 0.0,
            chunk_size,
            fft_size: sdr::spectrogram_config::resolve_fft_size(sample_rate, 500.0),
            averaging_count: sdr::spectrogram_config::resolve_averaging_count(1.0),
        },
        source: Source::Owned(chunks),
        label: format!("{path:?} ({format})"),
    })
}

/// Deterministic synthetic IQ: a handful of FM-modulated carriers in CS8.
fn synthetic(sample_rate: f64, center_frequency: f64, seconds: f64, format: &str) -> Input {
    let chunk_size = (STREAM_CHUNK_PERIOD * sample_rate).round() as usize;
    let chunk_count = (seconds / STREAM_CHUNK_PERIOD).ceil() as usize;
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut phase = [0.0f64; 5];
    let station_offsets = [-3.2e6, -1.1e6, 0.4e6, 2.3e6, 4.7e6];
    for chunk_index in 0..chunk_count {
        let mut samples = Vec::with_capacity(chunk_size);
        for sample_index in 0..chunk_size {
            let absolute = (chunk_index * chunk_size + sample_index) as f64;
            let mut value = Complex::new(0.0f32, 0.0f32);
            for (station, offset) in station_offsets.iter().enumerate() {
                let audio = (std::f64::consts::TAU * (300.0 + 140.0 * station as f64) * absolute
                    / sample_rate)
                    .sin();
                // FM: instantaneous frequency deviation of 75 kHz.
                phase[station] += std::f64::consts::TAU * (offset + 75e3 * audio) / sample_rate;
                value += Complex::new(
                    (phase[station] + station as f64).cos() as f32,
                    (phase[station] + station as f64).sin() as f32,
                );
            }
            // Deterministic noise from a small LCG.
            let noise_seed = chunk_index
                .wrapping_mul(1_000_003)
                .wrapping_add(sample_index)
                .wrapping_mul(2_654_435_761);
            let noise = (noise_seed.rotate_left(13) as f32 / u32::MAX as f32 - 0.5) * 0.02;
            value *= 0.2;
            value.re += noise;
            value.im -= noise;
            samples.push(value);
        }
        let chunk = match format {
            "cs8" => RawIqSamples::CS8(
                samples
                    .iter()
                    .map(|sample| {
                        Complex::new(
                            (sample.re * 127.0).clamp(-127.0, 127.0) as i8,
                            (sample.im * 127.0).clamp(-127.0, 127.0) as i8,
                        )
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            _ => RawIqSamples::CF32(samples.into_boxed_slice()),
        };
        chunks.push(chunk);
    }
    Input {
        descriptor: ClipDescriptor {
            name: "synthetic".into(),
            direction: sdr::document::ClipDirection::Receive,
            frequency: center_frequency,
            sample_rate,
            reference_time: 0.0,
            chunk_size,
            fft_size: sdr::spectrogram_config::resolve_fft_size(sample_rate, 500.0),
            averaging_count: sdr::spectrogram_config::resolve_averaging_count(1.0),
        },
        source: Source::Owned(chunks),
        label: format!("synthetic ({format}, {seconds}s)"),
    }
}

// ---------------------------------------------------------------------------
// GPU setup
// ---------------------------------------------------------------------------

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    /// All processor instances for this bench share one clip chain, matching
    /// the analysis worker.
    group: ProcessorGroup,
}

fn gpu() -> Result<Gpu, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|error| format!("no GPU adapter: {error}"))?;
    let info = adapter.get_info();
    let adapter_name = format!(
        "{} ({:?}, {:?}, driver {})",
        info.name, info.device_type, info.backend, info.driver
    );
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("sdr fm bench"),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|error| format!("request_device: {error}"))?;
    Ok(Gpu {
        device,
        queue,
        adapter: adapter_name,
        group: new_processor_group(),
    })
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

fn fft_size_for(sample_rate: f64) -> usize {
    sdr::batch::processor_stft_fft_size(
        sample_rate,
        sdr::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
    )
}

fn upload_input(queue: &wgpu::Queue, buffer: &wgpu::Buffer, bytes: &[u8]) {
    if bytes.len().is_multiple_of(4) {
        queue.write_buffer(buffer, 0, bytes);
    } else {
        let mut padded = vec![0u8; bytes.len().next_multiple_of(4)];
        padded[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(buffer, 0, &padded);
    }
}

fn drain_batches(
    pending: &mut Vec<u8>,
    pending_start_sample: &mut i128,
    cadence: &mut BatchCadence,
    input_buffer: &wgpu::Buffer,
    queue: &wgpu::Queue,
    format: IqFormat,
    sample_rate: f64,
    processors: &mut [Box<dyn Processor>],
    mut flush_times: Option<&mut Vec<Duration>>,
) {
    let bytes_per_sample = format.bytes_per_sample();
    let mut batches = 0usize;
    loop {
        let available = pending.len() as u64 / bytes_per_sample as u64;
        let required = cadence.required_samples();
        if available < required || required == 0 {
            break;
        }
        let bytes = required as usize * bytes_per_sample;
        upload_input(queue, input_buffer, &pending[..bytes]);
        let start_time = *pending_start_sample as f64 / sample_rate;
        let batch = BatchInput {
            buffer: input_buffer,
            format,
            samples: required,
            start_time,
            reset_front_end: false,
        };
        for processor in processors.iter_mut() {
            processor.begin_batch(1, &batch);
        }
        for processor in processors.iter_mut() {
            let flush_start = Instant::now();
            processor.flush_clip(1);
            if let Some(times) = flush_times.as_deref_mut() {
                times.push(flush_start.elapsed());
            }
        }
        pending.drain(..bytes);
        *pending_start_sample += required as i128;
        cadence.commit_batch();
        batches += 1;
    }
    let _ = batches;
}

fn percentile(sorted: &[Duration], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index].as_secs_f64() * 1e3
}

fn summarize(label: &str, mut durations: Vec<Duration>) -> String {
    if durations.is_empty() {
        return format!("{label}: no samples");
    }
    durations.sort_unstable();
    let total: Duration = durations.iter().sum();
    format!(
        "{label} n={} mean={:.3}ms p50={:.3}ms p90={:.3}ms p99={:.3}ms max={:.3}ms",
        durations.len(),
        total.as_secs_f64() * 1e3 / durations.len() as f64,
        percentile(&durations, 0.50),
        percentile(&durations, 0.90),
        percentile(&durations, 0.99),
        durations.last().unwrap().as_secs_f64() * 1e3,
    )
}

// ---------------------------------------------------------------------------
// Production-path benchmark
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct RunConfig {
    processors: usize,
    flush_chunks: usize,
    batch_target_ms: f64,
    squelch_db: f64,
    perf: bool,
}

fn station_frequency(descriptor: &ClipDescriptor, index: usize) -> f64 {
    // Spread stations across the clip so each processor reads different bins.
    let offsets = [0.0, 0.9e6, -1.4e6, 2.1e6, -2.8e6, 3.6e6, -4.5e6, 5.3e6];
    descriptor.frequency + offsets[index % offsets.len()]
}

fn apply_history_outputs(
    processors: &mut [Box<dyn Processor>],
    histories: &mut [Box<dyn ProcessorHistory>],
) {
    for (processor, history) in processors.iter_mut().zip(histories.iter_mut()) {
        for output in processor.take_outputs() {
            history.apply_output(output);
        }
    }
}

fn run_config(input: &Input, gpu: &Gpu, config: RunConfig, max_chunks: usize) -> String {
    fm_perf::set_enabled(config.perf);
    fm_perf::reset();
    sdr::batch::set_processing_batch_target_ms(config.batch_target_ms);

    let descriptor = &input.descriptor;
    let chunk_seconds = descriptor.chunk_size as f64 / descriptor.sample_rate;
    let total_chunks = input.len().min(max_chunks).max(1);
    if total_chunks < 2 {
        return "need at least 2 chunks".into();
    }

    // Clip start: pipeline, shader, and buffer creation.
    let created = Instant::now();
    let mut processors: Vec<Box<dyn Processor>> = Vec::with_capacity(config.processors);
    let mut histories: Vec<Box<dyn ProcessorHistory>> = Vec::with_capacity(config.processors);
    for index in 0..config.processors {
        let parameters = FmProcessorParameters {
            frequency: station_frequency(descriptor, index),
            bandwidth: 200e3,
            squelch_db: config.squelch_db,
            squelch_hysteresis_db: 0.0,
        };
        let processor = parameters.create_processor(
            &gpu.device,
            &gpu.queue,
            gpu.group,
            sdr::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
        );
        let history = parameters.create_history();
        processors.push(processor);
        histories.push(history);
    }
    for processor in &mut processors {
        processor.start_clip(1, descriptor);
    }
    let clip_start = created.elapsed();

    let format = IqFormat::of(input.chunk(0));
    let bytes_per_sample = format.bytes_per_sample();
    let quantum = processor_quantum_samples(
        descriptor,
        sdr::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
    );
    let mut cadence = BatchCadence::new(config.batch_target_ms, descriptor.sample_rate, quantum);
    let input_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fm_bench shared input batch"),
        size: (cadence.max_batch_samples() as usize * bytes_per_sample)
            .max(4)
            .next_multiple_of(4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut pending: Vec<u8> = Vec::new();
    let mut pending_start_sample: i128 = 0;

    // First cadence batch: includes STFT pipeline creation and the first GPU
    // chain submission.
    let first_group = {
        let samples_needed = cadence.required_samples();
        let chunk_samples = descriptor.chunk_size.max(1) as u64;
        (samples_needed.div_ceil(chunk_samples) as usize).clamp(1, total_chunks)
    };
    for index in 0..first_group {
        pending.extend_from_slice(IqFormat::bytes_of(input.chunk(index)));
    }
    let first_start = Instant::now();
    drain_batches(
        &mut pending,
        &mut pending_start_sample,
        &mut cadence,
        &input_buffer,
        &gpu.queue,
        format,
        descriptor.sample_rate,
        &mut processors,
        None,
    );
    let first_flush = first_start.elapsed();
    let startup = fm_perf::snapshot();
    apply_history_outputs(&mut processors, &mut histories);
    for history in &mut histories {
        history.expire(0.0);
    }

    fm_perf::reset();
    let mut flush_times = Vec::with_capacity(total_chunks / config.flush_chunks + 1);
    let steady_start = Instant::now();
    let mut next = first_group;
    while next < total_chunks {
        let end = (next + config.flush_chunks).min(total_chunks);
        for index in next..end {
            pending.extend_from_slice(IqFormat::bytes_of(input.chunk(index)));
        }
        drain_batches(
            &mut pending,
            &mut pending_start_sample,
            &mut cadence,
            &input_buffer,
            &gpu.queue,
            format,
            descriptor.sample_rate,
            &mut processors,
            Some(&mut flush_times),
        );
        apply_history_outputs(&mut processors, &mut histories);
        for history in &mut histories {
            history.expire(0.0);
        }
        next = end;
    }
    let steady_wall = steady_start.elapsed();
    let steady = fm_perf::snapshot();

    let steady_chunks = total_chunks - 1;
    let steady_seconds = steady_chunks as f64 * chunk_seconds;
    let total_seconds = total_chunks as f64 * chunk_seconds;
    let steady_rtf = steady_wall.as_secs_f64() / steady_seconds;
    let total_rtf =
        (clip_start.as_secs_f64() + first_flush.as_secs_f64() + steady_wall.as_secs_f64())
            / total_seconds;

    let submissions = steady.counter(Counter::Submissions);
    let batches = steady.counter(Counter::Batches);
    let fft_chunks = steady.counter(Counter::FftChunks);
    let max_sub_chunks = steady.counter(Counter::MaxFftChunksPerSubmission);
    let readbacks = steady.counter(Counter::Readbacks);
    let readback_bytes = steady.counter(Counter::ReadbackBytes);
    let input_bytes = steady.counter(Counter::InputBytes);
    let max_span_ms = max_sub_chunks as f64 * fft_size_for(descriptor.sample_rate) as f64
        / descriptor.sample_rate
        * 1e3;

    let mut out = String::new();
    out.push_str(&format!(
        "\n=== config: processors={} flush_chunks={} ({:.0}ms cadence) batch_target={:.0}ms \
         squelch={}dB perf={} ===\n",
        config.processors,
        config.flush_chunks,
        config.flush_chunks as f64 * STREAM_CHUNK_PERIOD * 1e3,
        config.batch_target_ms,
        config.squelch_db,
        config.perf
    ));
    out.push_str(&format!(
        "adapter: {}\ninput: {} sample_rate={:.0} chunk_size={} fft_size={} chunks={}\n",
        gpu.adapter,
        input.label,
        descriptor.sample_rate,
        descriptor.chunk_size,
        fft_size_for(descriptor.sample_rate),
        total_chunks
    ));
    out.push_str(&format!(
        "clip_start={:.1}ms first_chunk_flush={:.1}ms\n",
        clip_start.as_secs_f64() * 1e3,
        first_flush.as_secs_f64() * 1e3
    ));
    out.push_str(&format!(
        "steady: input={:.3}s wall={:.3}s RTF={:.3} throughput={:.2}x realtime\n",
        steady_seconds,
        steady_wall.as_secs_f64(),
        steady_rtf,
        if steady_rtf > 0.0 {
            1.0 / steady_rtf
        } else {
            f64::INFINITY
        }
    ));
    out.push_str(&format!("total including startup: RTF={:.3}\n", total_rtf));
    out.push_str(&format!(
        "submissions={} ({:.1}/s, {:.2}/chunk) batches={} submissions/batch={:.2} \
         frames_per_submission={:.1} max_span={:.2}ms\n",
        submissions,
        submissions as f64 / steady_seconds,
        submissions as f64 / steady_chunks as f64,
        batches,
        if batches > 0 {
            submissions as f64 / batches as f64
        } else {
            0.0
        },
        if submissions > 0 {
            fft_chunks as f64 / submissions as f64
        } else {
            0.0
        },
        max_span_ms
    ));
    out.push_str(&format!(
        "shared STFT passes={} ({:.2}/chunk)\n",
        steady.counter(Counter::SharedStftPasses),
        steady.counter(Counter::SharedStftPasses) as f64 / steady_chunks as f64
    ));
    out.push_str(&format!(
        "readbacks={} ({:.1}/s, {:.2}/batch) readback={:.1}MB ({:.1}MB/s) input={:.1}MB\n",
        readbacks,
        readbacks as f64 / steady_seconds,
        if batches > 0 {
            readbacks as f64 / batches as f64
        } else {
            0.0
        },
        readback_bytes as f64 / 1e6,
        readback_bytes as f64 / 1e6 / steady_seconds,
        input_bytes as f64 / 1e6
    ));
    out.push_str(&summarize("flush", flush_times));
    out.push('\n');

    if config.perf {
        out.push_str("startup stages (ms):\n");
        for field in fm_perf::ALL_FIELDS {
            let value = startup.field_ms(field);
            if value > 0.0 {
                out.push_str(&format!(
                    "  {:<22} {:>10.3}\n",
                    fm_perf::field_name(field),
                    value
                ));
            }
        }
        out.push_str("steady stages (sum over all processors):\n");
        let wall_ms = steady_wall.as_secs_f64() * 1e3;
        for field in fm_perf::ALL_FIELDS {
            let value = steady.field_ms(field);
            if value > 0.0 {
                out.push_str(&format!(
                    "  {:<22} {:>10.1}ms {:>6.1}% of wall\n",
                    fm_perf::field_name(field),
                    value,
                    value / wall_ms * 100.0
                ));
            }
        }
        out.push_str("counters:\n");
        for counter in fm_perf::ALL_COUNTERS {
            out.push_str(&format!(
                "  {:<30} {}\n",
                fm_perf::counter_name(counter),
                steady.counter(counter)
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Front-end STFT microbenchmark
// ---------------------------------------------------------------------------

/// Concrete `Stft` for either input sample format.
enum AnyStft {
    I8(Stft<i8>),
    F32(Stft<f32>),
}

impl AnyStft {
    fn new(device: &wgpu::Device, fft_size: usize, is_cs8: bool) -> Self {
        if is_cs8 {
            AnyStft::I8(Stft::<i8>::new(device, fft_size).unwrap())
        } else {
            AnyStft::F32(Stft::<f32>::new(device, fft_size).unwrap())
        }
    }

    fn scratch_size(&self, blocks: u64) -> u64 {
        match self {
            AnyStft::I8(stft) => stft.scratch_size(blocks),
            AnyStft::F32(stft) => stft.scratch_size(blocks),
        }
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        fft_size: usize,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        blocks: u64,
        scratch: &wgpu::Buffer,
        scratch_bytes: u64,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let in_shape = [blocks, fft_size as u64, 1];
        let out_shape = [2 * blocks, fft_size as u64, 1];
        match self {
            AnyStft::I8(stft) => stft
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), in_shape).unwrap(),
                    TypedBufferSlice::new(output.slice(..), out_shape).unwrap(),
                    scratch.slice(0..scratch_bytes),
                    encoder,
                )
                .unwrap(),
            AnyStft::F32(stft) => stft
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), in_shape).unwrap(),
                    TypedBufferSlice::new(output.slice(..), out_shape).unwrap(),
                    scratch.slice(0..scratch_bytes),
                    encoder,
                )
                .unwrap(),
        }
    }
}

struct StftFixture {
    stft: AnyStft,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    scratch: wgpu::Buffer,
    scratch_bytes: u64,
}

fn stft_fixture(
    device: &wgpu::Device,
    fft_size: usize,
    blocks: usize,
    sample_bytes: u64,
    is_cs8: bool,
    label: &str,
) -> StftFixture {
    let stft = AnyStft::new(device, fft_size, is_cs8);
    let input_size = blocks as u64 * fft_size as u64 * sample_bytes;
    let output_size = 2 * blocks as u64 * fft_size as u64 * 8;
    let scratch_bytes = stft.scratch_size(blocks as u64);
    StftFixture {
        input: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: input_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        output: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        scratch: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: scratch_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        stft,
        scratch_bytes,
    }
}

fn stft_microbench(gpu: &Gpu, input: &Input, processor_counts: &[usize], batches: &[usize]) {
    let descriptor = &input.descriptor;
    let fft_size = fft_size_for(descriptor.sample_rate);
    // Production processes `chunk_size / fft_size` whole blocks per 5 ms
    // chunk (the remainder carries to the next chunk), so use the floor here.
    let blocks_per_chunk = descriptor.chunk_size / fft_size;
    let is_cs8 = matches!(input.chunk(0), RawIqSamples::CS8(_));
    let sample_bytes: u64 = if is_cs8 { 2 } else { 8 };

    println!(
        "\n=== in-chain STFT A/B: fft_size={} blocks_per_5ms_chunk={} format={} ===",
        fft_size,
        blocks_per_chunk,
        if is_cs8 { "cs8" } else { "cf32" }
    );
    println!(
        "adapter: {} sample_rate={:.0}\n\
         each measurement records all passes into one encoder, then one submit and one poll;\n\
         the rest-of-chain work and the submit/poll count are identical on both sides",
        gpu.adapter, descriptor.sample_rate
    );

    let iterations = 40;
    let warmup = 5;
    for &batch_chunks in batches {
        let blocks = blocks_per_chunk * batch_chunks;
        if blocks == 0 {
            continue;
        }

        for &count in processor_counts {
            // Current architecture: one STFT pipeline per processor, each
            // submitting its own copy of the same input.
            let mut current: Vec<StftFixture> = (0..count)
                .map(|_| {
                    stft_fixture(
                        &gpu.device,
                        fft_size,
                        blocks,
                        sample_bytes,
                        is_cs8,
                        "stft bench per-processor",
                    )
                })
                .collect();

            // Shared architecture: one pipeline and one submission per batch.
            let mut shared = stft_fixture(
                &gpu.device,
                fft_size,
                blocks,
                sample_bytes,
                is_cs8,
                "stft bench shared",
            );

            // Both sides record everything into one encoder and pay one submit
            // and one poll, so submit/poll overhead cancels. The difference is
            // the marginal cost of the N-1 duplicated STFT passes in-chain.
            let measure = |fixtures: &mut [StftFixture]| {
                let mut elapsed = Duration::ZERO;
                for iteration in 0..(warmup + iterations) {
                    let start = Instant::now();
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    for fixture in fixtures.iter_mut() {
                        fixture.stft.encode(
                            &gpu.device,
                            fft_size,
                            &fixture.input,
                            &fixture.output,
                            blocks as u64,
                            &fixture.scratch,
                            fixture.scratch_bytes,
                            &mut encoder,
                        );
                    }
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .unwrap();
                    if iteration >= warmup {
                        elapsed += start.elapsed();
                    }
                }
                elapsed.as_secs_f64() * 1e3 / iterations as f64
            };

            let current_ms = measure(&mut current);
            let shared_ms = measure(std::slice::from_mut(&mut shared));
            let batch_seconds = batch_chunks as f64 * STREAM_CHUNK_PERIOD;
            let marginal_total_ms = current_ms - shared_ms;
            let marginal_per_pass_ms = if count > 1 {
                marginal_total_ms / (count - 1) as f64
            } else {
                0.0
            };
            println!(
                "batch={:.0}ms processors={}: N passes={:.2}ms/batch, one pass={:.2}ms/batch, \
                 marginal={:.2}ms/batch ({:.3}ms per duplicated pass; {:.3}ms per pass per 5ms chunk)",
                batch_seconds * 1e3,
                count,
                current_ms,
                shared_ms,
                marginal_total_ms,
                marginal_per_pass_ms,
                marginal_per_pass_ms / batch_chunks as f64
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn parse_list(value: &str) -> Vec<usize> {
    value
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse().expect("list element"))
        .collect()
}

fn main() {
    let mut input_path: Option<PathBuf> = None;
    let mut dump_path: Option<PathBuf> = None;
    let mut synthetic_mode = false;
    let mut sample_rate = 20e6;
    let mut center_frequency = 97.75879773304106e6;
    let mut raw_format = "cf32".to_string();
    let mut seconds = 1.0;
    let mut chunks = None;
    let mut processor_counts = vec![1, 3, 5];
    let mut flush_chunks = vec![1, 3, 6];
    let mut batch_targets = vec![15.0];
    let mut squelch_db = -100.0;
    let mut perf = true;
    let mut stft_only = false;
    let mut stft_processors = vec![1, 2, 4, 8];
    let mut stft_batches = vec![1, 3];

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().expect("missing argument value");
        match arg.as_str() {
            "--input" => input_path = Some(PathBuf::from(value())),
            "--dump-cs8" => dump_path = Some(PathBuf::from(value())),
            "--synthetic" => synthetic_mode = true,
            "--sample-rate" => sample_rate = value().parse().expect("sample rate"),
            "--center-freq" => center_frequency = value().parse().expect("center frequency"),
            "--format" => raw_format = value(),
            "--seconds" => seconds = value().parse().expect("seconds"),
            "--chunks" => chunks = Some(value().parse::<usize>().expect("chunk count")),
            "--processors" => processor_counts = parse_list(&value()),
            "--flush-chunks" => flush_chunks = parse_list(&value()),
            "--batch-targets" => {
                batch_targets = value()
                    .split(',')
                    .filter(|part| !part.trim().is_empty())
                    .map(|part| part.trim().parse().expect("batch target ms"))
                    .collect()
            }
            "--squelch-db" => squelch_db = value().parse().expect("squelch level"),
            "--perf-off" => perf = false,
            "--stft-only" => stft_only = true,
            "--stft-processors" => stft_processors = parse_list(&value()),
            "--stft-batches" => stft_batches = parse_list(&value()),
            "--help" | "-h" => {
                println!(
                    "fm_bench (--input PATH | --synthetic) [--sample-rate HZ] [--format cs8|cf32]\n\
                     [--seconds S|--chunks N] [--dump-cs8 PATH] [--processors 1,3,5]\n\
                     [--flush-chunks 1,3,6] [--batch-targets 5,15,30] [--squelch-db D]\n\
                     [--perf-off] [--stft-only] [--stft-processors 1,2,4,8] [--stft-batches 1,3]"
                );
                return;
            }
            other => panic!("unknown argument {other:?}"),
        }
    }

    let mut preloaded_gpu: Option<Gpu> = None;
    let input = if synthetic_mode {
        synthetic(sample_rate, center_frequency, seconds, &raw_format)
    } else {
        let Some(path) = input_path.as_ref() else {
            eprintln!("fm_bench: pass --input <path> or --synthetic");
            std::process::exit(2);
        };
        if path.extension().and_then(|ext| ext.to_str()) == Some("sdr") {
            let gpu = gpu().unwrap_or_else(|error| panic!("{error}"));
            let input = load_sdr(&gpu, path).unwrap_or_else(|error| panic!("{error}"));
            preloaded_gpu = Some(gpu);
            input
        } else {
            load_raw(path, sample_rate, center_frequency, &raw_format)
                .unwrap_or_else(|error| panic!("{error}"))
        }
    };

    let max_chunks = chunks
        .unwrap_or_else(|| {
            ((seconds * input.descriptor.sample_rate / input.descriptor.chunk_size as f64).ceil()
                as usize)
                .max(2)
        })
        .min(input.len());

    if let Some(path) = dump_path.as_ref() {
        dump_cs8(&input, path, max_chunks).unwrap_or_else(|error| panic!("{error}"));
        println!(
            "wrote {} chunks ({:.0} ms) to {:?}",
            max_chunks,
            max_chunks as f64 * input.descriptor.chunk_size as f64 / input.descriptor.sample_rate
                * 1e3,
            path
        );
        return;
    }

    let gpu = preloaded_gpu.unwrap_or_else(|| gpu().unwrap_or_else(|error| panic!("{error}")));
    println!("adapter: {}", gpu.adapter);

    if stft_only {
        stft_microbench(&gpu, &input, &stft_processors, &stft_batches);
        return;
    }

    println!(
        "max_chunks={} ({:.3}s of {:.0} sps)",
        max_chunks,
        max_chunks as f64 * input.descriptor.chunk_size as f64 / input.descriptor.sample_rate,
        input.descriptor.sample_rate
    );
    for count in processor_counts {
        for cadence in &flush_chunks {
            for target in &batch_targets {
                println!(
                    "{}",
                    run_config(
                        &input,
                        &gpu,
                        RunConfig {
                            processors: count,
                            flush_chunks: *cadence,
                            batch_target_ms: *target,
                            squelch_db,
                            perf,
                        },
                        max_chunks,
                    )
                );
            }
        }
    }
}
