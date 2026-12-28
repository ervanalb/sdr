//! Isolated GPU benchmarks for every stage in `sdr::stages`.
//!
//! Build and run with:
//!
//! ```console
//! cargo bench --bench stages
//! cargo bench --bench stages -- stft        # filter by name substring
//! ```
//!
//! Each benchmark builds one stage, uploads deterministic representative
//! input once, then times repeated `encode` calls recorded into a single
//! command buffer submitted and waited on as one round. The reported time is
//! the median per-call GPU time across rounds. No adapter silently skips the
//! suite, matching the GPU integration tests.
//!
//! Run in release mode (`cargo bench` does this automatically).

use std::time::{Duration, Instant};

use sdr::{
    AmDemodulator, ByteCopy, Complex, ComplexPower, CrossCorrelator, DcBlocker, FmDemodulator,
    IqConvert, IqPowerPeak, Istft, PeakDetector, RealGain, RealIstft, RealResampler, RealStft,
    ReassignedSpectrogram, Resampler, RowPowerSum, RowQuantiles, Slicer, Spectrogram,
    SpectrogramLevels, SpectrumAverager, SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit,
    Stft, TypedBufferSlice, normalized_signal,
};

/// Warm-up rounds before timing.
const WARMUP_ROUNDS: usize = 2;
/// Timed rounds; the median is reported.
const MEASURE_ROUNDS: usize = 7;
/// Target GPU time per round for the adaptive iteration count.
const TARGET_ROUND: Duration = Duration::from_millis(20);
/// Maximum encoded calls per round, bounding command-buffer size.
const MAX_ITERS_PER_ROUND: usize = 500;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!(
            "usage: cargo bench --bench stages [-- --list] [FILTER ...]\n\n\
             Each FILTER is matched as a case-insensitive substring of the \
             benchmark name."
        );
        return;
    }

    let Some((device, queue)) = gpu() else {
        eprintln!("stages bench: no wgpu adapter available; skipping");
        return;
    };
    let info = device_adapter_info(&device);
    println!("adapter: {info}");

    if args.iter().any(|arg| arg == "--list") {
        for name in BENCHMARK_NAMES {
            println!("{name}");
        }
        return;
    }

    let filters: Vec<String> = args
        .iter()
        .filter(|arg| !arg.starts_with('-'))
        .map(|arg| arg.to_ascii_lowercase())
        .collect();
    let selected = |name: &str| {
        filters.is_empty()
            || filters
                .iter()
                .any(|filter| name.to_ascii_lowercase().contains(filter))
    };

    println!(
        "{:<38} {:>11} {:>16} {:>10}",
        "stage", "ms/call", "throughput", "GB/s"
    );
    println!("{}", "-".repeat(79));

    macro_rules! run {
        ($name:literal, $func:ident) => {
            if selected($name) {
                $func(&device, &queue);
            }
        };
    }

    run!("Stft<f32>", bench_stft);
    run!("Spectrogram<f32>", bench_spectrogram);
    run!("ReassignedSpectrogram<f32>", bench_reassigned);
    run!("Istft", bench_istft);
    run!("RealStft", bench_real_stft);
    run!("RealIstft", bench_real_istft);
    run!("Resampler", bench_resampler);
    run!("RealResampler", bench_real_resampler);
    run!("RowPowerSum", bench_row_power);
    run!("SpectrumAverager", bench_spectrum_averager);
    run!("RowQuantiles", bench_row_quantiles);
    run!("SpectrogramLevels", bench_spectrogram_levels);
    run!("IqPowerPeak<f32>", bench_iq_power_peak);
    run!("FmDemodulator", bench_fm_demodulator);
    run!("AmDemodulator", bench_am_demodulator);
    run!("RealGain", bench_real_gain);
    run!("ComplexPower", bench_complex_power);
    run!("CrossCorrelator", bench_cross_correlator);
    run!("PeakDetector", bench_peak_detector);
    run!("Slicer", bench_slicer);
    run!("ByteCopy", bench_byte_copy);
    run!("IqConvert<i16>", bench_iq_convert);
    run!("SpectrumRegionEdit", bench_spectrum_edit);
    run!("DcBlocker<f32>", bench_dc_blocker);
}

const BENCHMARK_NAMES: &[&str] = &[
    "Stft<f32>",
    "Spectrogram<f32>",
    "ReassignedSpectrogram<f32>",
    "Istft",
    "RealStft",
    "RealIstft",
    "Resampler",
    "RealResampler",
    "RowPowerSum",
    "SpectrumAverager",
    "RowQuantiles",
    "SpectrogramLevels",
    "IqPowerPeak<f32>",
    "FmDemodulator",
    "AmDemodulator",
    "RealGain",
    "ComplexPower",
    "CrossCorrelator",
    "PeakDetector",
    "Slicer",
    "ByteCopy",
    "IqConvert<i16>",
    "SpectrumRegionEdit",
    "DcBlocker<f32>",
];

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("sdr stage bench device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue))
}

fn device_adapter_info(device: &wgpu::Device) -> String {
    let info = device.adapter_info();
    format!("{} ({:?})", info.name, info.backend)
}

fn buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size.max(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn upload<T: bytemuck::Pod>(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[T]) {
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
}

/// Deterministic pseudo-random real samples in `[-1, 1)`.
fn real_data(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// Deterministic pseudo-random interleaved complex samples in `[-1, 1)`.
fn complex_data(len: usize, seed: u32) -> Vec<f32> {
    real_data(len * 2, seed)
}

/// Sparse pulse train for peak detection: low noise with occasional spikes.
fn pulsed_data(len: usize, seed: u32) -> Vec<f32> {
    let mut data = real_data(len, seed);
    for value in data.iter_mut() {
        *value *= 0.05;
    }
    for index in (0..len).step_by(2048) {
        data[index] = 0.9;
    }
    data
}

fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
}

fn run_round<F: FnMut(&mut wgpu::CommandEncoder)>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    iters: usize,
    encode: &mut F,
) -> Duration {
    let start = Instant::now();
    let mut encoder = device.create_command_encoder(&Default::default());
    for _ in 0..iters {
        encode(&mut encoder);
    }
    queue.submit([encoder.finish()]);
    wait(device);
    start.elapsed()
}

/// Time repeated calls to `encode` and print a result row.
///
/// `items` is the logical amount of data processed per call (samples, rows,
/// or bytes depending on `unit`); `bytes` is the input plus output traffic
/// per call used for the GB/s column.
fn measure<F>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    name: &str,
    items: u64,
    unit: &str,
    bytes: u64,
    mut encode: F,
) where
    F: FnMut(&mut wgpu::CommandEncoder),
{
    // One warm-up call also compiles/creates any lazy resources.
    let mut encoder = device.create_command_encoder(&Default::default());
    encode(&mut encoder);
    queue.submit([encoder.finish()]);
    wait(device);

    // Calibrate the number of calls in a round from a single timed call.
    let start = Instant::now();
    let mut encoder = device.create_command_encoder(&Default::default());
    encode(&mut encoder);
    queue.submit([encoder.finish()]);
    wait(device);
    let single = start.elapsed().max(Duration::from_nanos(1));
    let iters = (TARGET_ROUND.as_nanos() / single.as_nanos().max(1))
        .clamp(1, MAX_ITERS_PER_ROUND as u128) as usize;

    for _ in 0..WARMUP_ROUNDS {
        run_round(device, queue, iters, &mut encode);
    }

    let mut rounds: Vec<Duration> = (0..MEASURE_ROUNDS)
        .map(|_| run_round(device, queue, iters, &mut encode))
        .collect();
    rounds.sort();
    let median = rounds[rounds.len() / 2];
    let per_call = median.as_secs_f64() / iters as f64;
    let rate = items as f64 / per_call;
    let gb_per_s = bytes as f64 / per_call / 1.0e9;

    println!(
        "{:<38} {:>11.3} {:>16} {:>10.2}",
        name,
        per_call * 1.0e3,
        format_rate(rate, unit),
        gb_per_s
    );
}

fn format_rate(rate: f64, unit: &str) -> String {
    if rate >= 1.0e9 {
        format!("{:.2} G{unit}/s", rate / 1.0e9)
    } else if rate >= 1.0e6 {
        format!("{:.2} M{unit}/s", rate / 1.0e6)
    } else if rate >= 1.0e3 {
        format!("{:.2} K{unit}/s", rate / 1.0e3)
    } else {
        format!("{rate:.2} {unit}/s")
    }
}

// --- FFT stages -----------------------------------------------------------

const FFT_CHUNK: usize = 1024;
const FFT_CHUNKS: u64 = 256;

fn bench_stft(device: &wgpu::Device, queue: &wgpu::Queue) {
    let chunk = FFT_CHUNK as u64;
    let chunks = FFT_CHUNKS;
    let samples = chunks * chunk;
    let mut stage = Stft::<f32>::new(device, FFT_CHUNK).expect("Stft::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 1));
    let output_size = stage.output_size(chunks);
    let output = buffer(device, output_size);
    let scratch = buffer(device, stage.scratch_size(chunks));
    measure(
        device,
        queue,
        "Stft<f32> chunk=1024 chunks=256",
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [chunks, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * chunks, chunk, 1]).unwrap(),
                    scratch.slice(..),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_spectrogram(device: &wgpu::Device, queue: &wgpu::Queue) {
    let chunk = FFT_CHUNK as u64;
    let chunks = FFT_CHUNKS;
    let samples = chunks * chunk;
    let mut stage = Spectrogram::<f32>::new(device, FFT_CHUNK).expect("Spectrogram::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 2));
    let output_size = stage.output_size(chunks);
    let output = buffer(device, output_size);
    let scratch_size = stage.scratch_size(chunks);
    let scratch = [buffer(device, scratch_size), buffer(device, scratch_size)];
    measure(
        device,
        queue,
        "Spectrogram<f32> chunk=1024 chunks=256",
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [chunks, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * chunks, chunk, 1]).unwrap(),
                    [scratch[0].slice(..), scratch[1].slice(..)],
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_reassigned(device: &wgpu::Device, queue: &wgpu::Queue) {
    let chunk = FFT_CHUNK as u64;
    let chunks = 128;
    let samples = chunks * chunk;
    let mut stage =
        ReassignedSpectrogram::<f32>::new(device, FFT_CHUNK).expect("ReassignedSpectrogram::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 3));
    let output_size = stage.output_size(chunks);
    let output = buffer(device, output_size);
    let spectrum_size = stage.scratch_size(chunks);
    let cell_size = stage.cell_scratch_size(chunks);
    let scratch: Vec<wgpu::Buffer> = (0..5)
        .map(|index| buffer(device, if index < 4 { spectrum_size } else { cell_size }))
        .collect();
    measure(
        device,
        queue,
        "ReassignedSpectrogram<f32> 1024x128",
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [chunks, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * chunks, chunk, 4]).unwrap(),
                    std::array::from_fn(|index| scratch[index].slice(..)),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_istft(device: &wgpu::Device, queue: &wgpu::Queue) {
    const ROWS: u64 = 512;
    const INPUT_WIDTH: u64 = FFT_CHUNK as u64;
    const OUTPUT_CHUNK: u64 = 512;
    const SYNTHESIS_LENGTH: u64 = 256;
    let mut stage =
        Istft::new(device, 384, 256, 0, 0, OUTPUT_CHUNK as usize, 0.0).expect("Istft::new");
    let input = buffer(device, ROWS * INPUT_WIDTH * 8);
    upload(
        queue,
        &input,
        &complex_data((ROWS * INPUT_WIDTH) as usize, 4),
    );
    // The number of full output rows varies slightly with the streaming
    // remainder; size the buffer for the worst case.
    let max_chunks = (ROWS / 2) * SYNTHESIS_LENGTH / OUTPUT_CHUNK + 2;
    let output = buffer(device, max_chunks * OUTPUT_CHUNK * 8);
    let scratch_size = stage.scratch_size(ROWS);
    let scratch = [buffer(device, scratch_size), buffer(device, scratch_size)];
    let bytes = ROWS * INPUT_WIDTH * 8 + ROWS / 2 * SYNTHESIS_LENGTH * 8;
    measure(
        device,
        queue,
        "Istft rows=512 bins=256 chunk=512",
        ROWS / 2 * SYNTHESIS_LENGTH,
        "samples",
        bytes,
        |encoder| {
            let out_chunks = stage.output_chunks(ROWS);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, INPUT_WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [out_chunks, OUTPUT_CHUNK, 1]).unwrap(),
                    [scratch[0].slice(..), scratch[1].slice(..)],
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_real_stft(device: &wgpu::Device, queue: &wgpu::Queue) {
    let chunk = FFT_CHUNK as u64;
    let chunks = FFT_CHUNKS;
    let samples = chunks * chunk;
    let mut stage = RealStft::new(device, FFT_CHUNK).expect("RealStft::new");
    let input = buffer(device, samples * 4);
    upload(queue, &input, &real_data(samples as usize, 5));
    let output_size = stage.output_size(chunks);
    let output = buffer(device, output_size);
    let scratch = buffer(device, stage.scratch_size(chunks));
    let bins = FFT_CHUNK as u64 / 2 + 1;
    measure(
        device,
        queue,
        "RealStft chunk=1024 chunks=256",
        samples,
        "samples",
        samples * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [chunks, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * chunks, bins, 1]).unwrap(),
                    scratch.slice(..),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_real_istft(device: &wgpu::Device, queue: &wgpu::Queue) {
    const ROWS: u64 = 512;
    const INPUT_WIDTH: u64 = FFT_CHUNK as u64 / 2 + 1;
    const OUTPUT_CHUNK: u64 = 512;
    let mut stage =
        RealIstft::new(device, 256, 257, 0, 0, OUTPUT_CHUNK as usize).expect("RealIstft::new");
    let input = buffer(device, ROWS * INPUT_WIDTH * 8);
    upload(
        queue,
        &input,
        &complex_data((ROWS * INPUT_WIDTH) as usize, 6),
    );
    let half = 256;
    let max_chunks = (ROWS / 2) * (2 * half) / OUTPUT_CHUNK + 2;
    let output = buffer(device, max_chunks * OUTPUT_CHUNK * 4);
    let scratch_size = stage.scratch_size(ROWS);
    let scratch = [buffer(device, scratch_size), buffer(device, scratch_size)];
    let produced = (ROWS / 2) * 2 * half;
    let bytes = ROWS * INPUT_WIDTH * 8 + produced * 4;
    measure(
        device,
        queue,
        "RealIstft rows=512 bins=257 chunk=512",
        produced,
        "samples",
        bytes,
        |encoder| {
            let out_chunks = stage.output_chunks(ROWS);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, INPUT_WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [out_chunks, OUTPUT_CHUNK, 1]).unwrap(),
                    [scratch[0].slice(..), scratch[1].slice(..)],
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Resamplers -----------------------------------------------------------

fn bench_resampler(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let rate = 48_000.0 / 44_100.0;
    let mut stage = Resampler::new(device, rate).expect("Resampler::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 7));
    let output_size = stage.output_size(SAMPLES);
    // Phase drift can add up to a couple of samples to the produced length.
    let output = buffer(device, output_size + 8 * 8);
    measure(
        device,
        queue,
        "Resampler 48k->44.1k",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            // The streaming phase shifts the produced length by a sample.
            let out_len = stage.output_len(SAMPLES);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [out_len, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_real_resampler(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let rate = 48_000.0 / 44_100.0;
    let mut stage = RealResampler::new(device, rate).expect("RealResampler::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 8));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size + 8 * 4);
    measure(
        device,
        queue,
        "RealResampler 48k->44.1k",
        SAMPLES,
        "samples",
        SAMPLES * 4 + output_size,
        |encoder| {
            let out_len = stage.output_len(SAMPLES);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [out_len, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Row/spectrum reductions ---------------------------------------------

const ROWS: u64 = 1024;
const WIDTH: u64 = 1024;
const TOTAL_SAMPLES: u64 = ROWS * WIDTH;

fn bench_row_power(device: &wgpu::Device, queue: &wgpu::Queue) {
    let mut stage = RowPowerSum::new(device).expect("RowPowerSum::new");
    let input = buffer(device, TOTAL_SAMPLES * 8);
    upload(queue, &input, &complex_data(TOTAL_SAMPLES as usize, 9));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RowPowerSum 1024x1024",
        TOTAL_SAMPLES,
        "samples",
        TOTAL_SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_spectrum_averager(device: &wgpu::Device, queue: &wgpu::Queue) {
    const GROUP: u64 = 4;
    let rows = 4096;
    let total = rows * WIDTH;
    let mut stage = SpectrumAverager::new(device, GROUP as usize).expect("SpectrumAverager::new");
    let input = buffer(device, total * 4);
    upload(queue, &input, &real_data(total as usize, 10));
    let output = buffer(device, (rows / GROUP) * WIDTH * 4);
    measure(
        device,
        queue,
        "SpectrumAverager group=4 4096x1024",
        total,
        "samples",
        total * 4 + (rows / GROUP) * WIDTH * 4,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [rows, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [rows / GROUP, WIDTH, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_row_quantiles(device: &wgpu::Device, queue: &wgpu::Queue) {
    let mut stage = RowQuantiles::new(device, 0.1, 0.999, -140.0, 0.0).expect("RowQuantiles::new");
    let input = buffer(device, TOTAL_SAMPLES * 4);
    upload(queue, &input, &real_data(TOTAL_SAMPLES as usize, 11));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RowQuantiles 1024x1024",
        TOTAL_SAMPLES,
        "samples",
        TOTAL_SAMPLES * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, 2, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_spectrogram_levels(device: &wgpu::Device, queue: &wgpu::Queue) {
    const ROWS: u64 = 4096;
    let mut stage =
        SpectrogramLevels::new(device, 0.25, -140.0, 0.0).expect("SpectrogramLevels::new");
    let raw = real_data(ROWS as usize * 2, 24);
    let mut data = Vec::with_capacity(ROWS as usize * 2);
    for pair in raw.as_chunks::<2>().0 {
        let low = -140.0 + 130.0 * (pair[0] + 1.0) * 0.5;
        let high = low + 1.0 + 10.0 * (pair[1] + 1.0) * 0.5;
        data.extend_from_slice(&[low, high.min(0.0)]);
    }
    let input = buffer(device, ROWS * 2 * 4);
    upload(queue, &input, &data);
    let output = buffer(device, stage.output_size());
    measure(
        device,
        queue,
        "SpectrogramLevels rows=4096",
        ROWS,
        "rows",
        ROWS * 8 + stage.output_size(),
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, 2, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_iq_power_peak(device: &wgpu::Device, queue: &wgpu::Queue) {
    let mut stage = IqPowerPeak::<f32>::new(device, WIDTH as usize, 2).expect("IqPowerPeak::new");
    let input = buffer(device, TOTAL_SAMPLES * 8);
    upload(queue, &input, &complex_data(TOTAL_SAMPLES as usize, 12));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "IqPowerPeak<f32> 1024x1024 rank=2",
        TOTAL_SAMPLES,
        "samples",
        TOTAL_SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Demodulators, gain, power, and conversion ---------------------------

fn bench_fm_demodulator(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage =
        FmDemodulator::new(device, 0.1, std::f32::consts::PI).expect("FmDemodulator::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 13));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "FmDemodulator n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_am_demodulator(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage = AmDemodulator::new(device).expect("AmDemodulator::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 14));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "AmDemodulator n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_real_gain(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage = RealGain::new(device, 4800.0, 480.0, 24000.0, 0.8).expect("RealGain::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 15));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RealGain n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_complex_power(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage = ComplexPower::new(device).expect("ComplexPower::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 16));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "ComplexPower n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_iq_convert(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage = IqConvert::<i16>::new(device, 32768.0).expect("IqConvert::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 17));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "IqConvert<i16> n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::<Complex<i16>>::new(output.slice(..), [SAMPLES, 1, 1])
                        .unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_dc_blocker(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let mut stage = DcBlocker::<f32>::new(device, 1.2e5).expect("DcBlocker::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 18));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "DcBlocker<f32> n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Correlation, peak detection, slicing, copy, region edit -------------

fn bench_cross_correlator(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    let test_signal = normalized_signal(&real_data(64, 19)).expect("normalized_signal");
    let mut stage = CrossCorrelator::new(device, &test_signal).expect("CrossCorrelator::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 20));
    let output_len = stage.output_len(SAMPLES);
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "CrossCorrelator len=64 n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_peak_detector(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    const CAPACITY: u64 = 1024;
    let mut stage = PeakDetector::new(device, 0.8, 16, 64).expect("PeakDetector::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &pulsed_data(SAMPLES as usize, 21));
    let output_size = stage.output_size(CAPACITY);
    let peaks = buffer(device, output_size);
    let count = buffer(device, 4);
    let [trigger_size, offset_size] = stage.scratch_sizes(SAMPLES);
    let trigger = buffer(device, trigger_size);
    let offsets = buffer(device, offset_size);
    measure(
        device,
        queue,
        "PeakDetector window=16 holdoff=64 n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(peaks.slice(..), [CAPACITY, 1, 1]).unwrap(),
                    TypedBufferSlice::<u32>::new(count.slice(..), [1, 1, 1]).unwrap(),
                    [trigger.slice(..), offsets.slice(..)],
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_slicer(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 1_048_576;
    const OFFSET_COUNT: u64 = 4096;
    const CAPACITY: u64 = 4096;
    let mut stage = Slicer::new(device, 0..1024, 0..64).expect("Slicer::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 22));
    let offsets_data: Vec<i32> = (0..OFFSET_COUNT)
        .map(|index| ((index * 97) % 1024) as i32)
        .collect();
    let offsets = buffer(device, OFFSET_COUNT * 4);
    upload(queue, &offsets, &offsets_data);
    let slice_len = stage.slice_len();
    let output_size = stage.output_size(CAPACITY);
    let output = buffer(device, output_size);
    let count = buffer(device, 4);
    measure(
        device,
        queue,
        "Slicer offsets=4096 slice=64 n=1M",
        SAMPLES,
        "samples",
        SAMPLES * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(offsets.slice(..), [OFFSET_COUNT, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [CAPACITY, slice_len, 1]).unwrap(),
                    TypedBufferSlice::<u32>::new(count.slice(..), [1, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_byte_copy(device: &wgpu::Device, queue: &wgpu::Queue) {
    const BYTES: u64 = 16 * 1024 * 1024;
    let mut stage = ByteCopy::new(device).expect("ByteCopy::new");
    let input = buffer(device, BYTES);
    let source: Vec<u8> = (0..BYTES).map(|index| index as u8).collect();
    upload(queue, &input, &source);
    let output = buffer(device, BYTES);
    measure(
        device,
        queue,
        "ByteCopy 16 MiB",
        BYTES,
        "bytes",
        BYTES * 2,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [BYTES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [BYTES, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

fn bench_spectrum_edit(device: &wgpu::Device, queue: &wgpu::Queue) {
    const FFT_SIZE: usize = 1024;
    const EDIT_ROWS: u64 = 1024;
    let mut stage = SpectrumRegionEdit::new(
        device,
        SpectrumEditConfig {
            fft_size: FFT_SIZE,
            row_start: 128,
            row_end: 768,
            first_bin: 128,
            last_bin: 896,
            kind: SpectrumEditKind::Noise,
            noise_amplitude: 0.01,
            seed: 1,
        },
    )
    .expect("SpectrumRegionEdit::new");
    let samples = EDIT_ROWS * FFT_SIZE as u64;
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 23));
    let output = buffer(device, samples * 8);
    measure(
        device,
        queue,
        "SpectrumRegionEdit 1024x1024 noise",
        samples,
        "cells",
        samples * 8 * 2,
        |encoder| {
            // Restart the row cursor so every call edits the same region.
            stage.reset_state(encoder);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [EDIT_ROWS, FFT_SIZE as u64, 1])
                        .unwrap(),
                    TypedBufferSlice::new(output.slice(..), [EDIT_ROWS, FFT_SIZE as u64, 1])
                        .unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}
