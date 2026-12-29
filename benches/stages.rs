//! Isolated GPU benchmarks for every stage in `sdr::stages`.
//!
//! Build and run with:
//!
//! ```console
//! cargo bench --bench stages
//! cargo bench --bench stages -- stft        # filter by name substring
//! ```
//!
//! Each benchmark builds one stage and uploads deterministic representative
//! input sized as what would nominally be around 15 ms of data in a strenuous
//! plausible SDR use case (a HackRF 20 MSPS radio input, or a derived channel
//! or audio rate). Each benchmark's doc comment spells out its use-case
//! assumptions; the table reports median per-call time, real-time factor
//! (`nominal duration / actual call time`; `> 1x` keeps up with real time),
//! throughput, and bandwidth. Calls are recorded into one command buffer per
//! round, submitted, and waited on as a unit. No adapter silently skips the
//! suite, matching the GPU integration tests.
//!
//! Run in release mode (`cargo bench` does this automatically).

use std::time::{Duration, Instant};

use sdr::{
    AmDemodulator, ByteCopy, Complex, ComplexPower, CrossCorrelator, DcBlocker, FmDemodulator,
    FrequencyShift, IqConvert, IqPowerPeak, Istft, PeakDetector, RealGain, RealIstft,
    RealResampler, RealStft, ReassignedSpectrogram, Resampler, RowPowerSum, RowQuantiles, Slicer,
    Spectrogram, SpectrogramLevels, SpectrumAverager, SpectrumEditConfig, SpectrumEditKind,
    SpectrumPaste, SpectrumRegionEdit, Stft, TxConverter, TypedBufferSlice, normalized_signal,
};

/// HackRF nominal radio sample rate assumed by the benchmarks.
const RADIO_RATE_HZ: f64 = 20_000_000.0;
/// Warm-up rounds before timing.
const WARMUP_ROUNDS: usize = 2;
/// Timed rounds; the median is reported.
const MEASURE_ROUNDS: usize = 7;
/// Target GPU time per round for the adaptive iteration count.
const TARGET_ROUND: Duration = Duration::from_millis(20);
/// Maximum encoded calls per round, bounding command-buffer size.
const MAX_ITERS_PER_ROUND: usize = 2000;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!(
            "usage: cargo bench --bench stages [-- --list] [FILTER ...]\n\n\
             Each FILTER is matched as a case-insensitive substring of the \
             benchmark name.\n\
             Reported RTF is nominal data duration / measured call time; \
             values above 1x keep up with real time."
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
        "{:<38} {:>10} {:>9} {:>16} {:>9}",
        "stage", "ms/call", "RTF", "throughput", "GB/s"
    );
    println!("{}", "-".repeat(88));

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
    run!("FrequencyShift", bench_frequency_shift);
    run!("TxConverter<i8>", bench_tx_converter);
    run!("CrossCorrelator", bench_cross_correlator);
    run!("PeakDetector", bench_peak_detector);
    run!("Slicer", bench_slicer);
    run!("ByteCopy", bench_byte_copy);
    run!("IqConvert<i16>", bench_iq_convert);
    run!("SpectrumRegionEdit", bench_spectrum_edit);
    run!("SpectrumPaste", bench_spectrum_paste);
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
    "FrequencyShift",
    "TxConverter<i8>",
    "CrossCorrelator",
    "PeakDetector",
    "Slicer",
    "ByteCopy",
    "IqConvert<i16>",
    "SpectrumRegionEdit",
    "SpectrumPaste",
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
fn pulsed_data(len: usize, seed: u32, step: usize) -> Vec<f32> {
    let mut data = real_data(len, seed);
    for value in data.iter_mut() {
        *value *= 0.05;
    }
    for index in (0..len).step_by(step) {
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
/// `nominal_seconds` is the duration of data a call represents; the reported
/// RTF is `nominal_seconds / call time`. `items` is the logical amount of data
/// processed per call (samples, rows, cells, or bytes depending on `unit`);
/// `bytes` is the input plus output traffic per call for the GB/s column.
#[allow(clippy::too_many_arguments)]
fn measure<F>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    name: &str,
    nominal_seconds: f64,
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
    let realtime_factor = nominal_seconds / per_call;
    let rate = items as f64 / per_call;
    let gb_per_s = bytes as f64 / per_call / 1.0e9;

    println!(
        "{:<38} {:>10.3} {:>8.1}x {:>16} {:>9.2}",
        name,
        per_call * 1.0e3,
        realtime_factor,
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

/// `processor_stft_fft_size(20e6)` front-end STFT chunk size.
const FRONT_END_FFT: usize = 8192;
/// `resolve_fft_size(20e6, 1500.0)` waterfall FFT size.
const WATERFALL_FFT: usize = 16_384;
/// Default waterfall spectrum averaging count.
const WATERFALL_AVERAGING: usize = 8;

/// Use case: HackRF 20 MSPS complex f32 IQ; FM/demod front-end 8192-point STFT
/// (processor_stft_fft_size); 37 chunks = 303,104 samples
fn bench_stft(device: &wgpu::Device, queue: &wgpu::Queue) {
    const CHUNKS: u64 = 37;
    let chunk = FRONT_END_FFT as u64;
    let samples = CHUNKS * chunk;
    let nominal = samples as f64 / RADIO_RATE_HZ;
    let mut stage = Stft::<f32>::new(device, FRONT_END_FFT).expect("Stft::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 1));
    let output_size = stage.output_size(CHUNKS);
    let output = buffer(device, output_size);
    let scratch = buffer(device, stage.scratch_size(CHUNKS));
    measure(
        device,
        queue,
        "Stft<f32> 20MSPS 8192x37",
        nominal,
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [CHUNKS, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * CHUNKS, chunk, 1]).unwrap(),
                    scratch.slice(..),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS IQ; waterfall FFT 16,384 (1500 Hz target bin width, 8x
/// averaging); 20 chunks = 40 frames = 5 display rows
fn bench_spectrogram(device: &wgpu::Device, queue: &wgpu::Queue) {
    const CHUNKS: u64 = 20;
    let chunk = WATERFALL_FFT as u64;
    let samples = CHUNKS * chunk;
    let nominal = samples as f64 / RADIO_RATE_HZ;
    let mut stage = Spectrogram::<f32>::new(device, WATERFALL_FFT).expect("Spectrogram::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 2));
    let output_size = stage.output_size(CHUNKS);
    let output = buffer(device, output_size);
    let scratch_size = stage.scratch_size(CHUNKS);
    let scratch = [buffer(device, scratch_size), buffer(device, scratch_size)];
    measure(
        device,
        queue,
        "Spectrogram<f32> 20MSPS 16384x20",
        nominal,
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [CHUNKS, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * CHUNKS, chunk, 1]).unwrap(),
                    [scratch[0].slice(..), scratch[1].slice(..)],
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS IQ; high-resolution reassigned analysis FFT 16,384; 20
/// chunks = 40 frames = 5 display rows
fn bench_reassigned(device: &wgpu::Device, queue: &wgpu::Queue) {
    const CHUNKS: u64 = 20;
    let chunk = WATERFALL_FFT as u64;
    let samples = CHUNKS * chunk;
    let nominal = samples as f64 / RADIO_RATE_HZ;
    let mut stage = ReassignedSpectrogram::<f32>::new(device, WATERFALL_FFT)
        .expect("ReassignedSpectrogram::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 3));
    let output_size = stage.output_size(CHUNKS);
    let output = buffer(device, output_size);
    let spectrum_size = stage.scratch_size(CHUNKS);
    let cell_size = stage.cell_scratch_size(CHUNKS);
    let scratch: Vec<wgpu::Buffer> = (0..5)
        .map(|index| buffer(device, if index < 4 { spectrum_size } else { cell_size }))
        .collect();
    measure(
        device,
        queue,
        "ReassignedSpectrogram 20MSPS 16384x20",
        nominal,
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [CHUNKS, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * CHUNKS, chunk, 4]).unwrap(),
                    std::array::from_fn(|index| scratch[index].slice(..)),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS IQ; ADS-B channel extraction: 8192-bin front-end STFT,
/// 820-bin band + 2x2870 guard bins -> 6560-sample synthesis; 74 rows from 37
/// chunks, output chunk 1024
fn bench_istft(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B channel extraction at 20 MSPS: 8192-bin STFT, 2 MHz band (820
    // signal bins), 8x frequency-domain upsampling -> synthesis length 6560,
    // with 2870 guard bins on each side.
    const CHUNKS: u64 = 37;
    const ROWS: u64 = 2 * CHUNKS;
    const INPUT_WIDTH: u64 = FRONT_END_FFT as u64;
    const START_BIN: usize = 3686;
    const N_BINS: usize = 820;
    const PAD: usize = 2870;
    const SYNTHESIS_LENGTH: u64 = 6560;
    const OUTPUT_CHUNK: u64 = 1024;
    let nominal = (CHUNKS * INPUT_WIDTH) as f64 / RADIO_RATE_HZ;
    let mut stage = Istft::new(
        device,
        START_BIN,
        N_BINS,
        PAD,
        PAD,
        OUTPUT_CHUNK as usize,
        0.0,
    )
    .expect("Istft::new");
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
    let produced = ROWS / 2 * SYNTHESIS_LENGTH;
    let bytes = ROWS * INPUT_WIDTH * 8 + produced * 8;
    measure(
        device,
        queue,
        "Istft ADS-B 8192fft rows=74 K=6560",
        nominal,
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

/// Use case: 20 MSPS -> 200 kHz FM channel (8192-bin STFT, 92-sample synthesis
/// -> 224.61 kSPS baseband); 3 chunks of 1024 real samples
fn bench_real_stft(device: &wgpu::Device, queue: &wgpu::Queue) {
    // FM broadcast channel chain at 20 MSPS: 200 kHz bandwidth, 8192-bin
    // front-end STFT, 92-sample synthesis -> 224.61 kSPS real baseband.
    const CHUNK: usize = 1024;
    const CHUNKS: u64 = 3;
    const BASEBAND_RATE_HZ: f64 = 224_609.375;
    let chunk = CHUNK as u64;
    let samples = CHUNKS * chunk;
    let nominal = samples as f64 / BASEBAND_RATE_HZ;
    let mut stage = RealStft::new(device, CHUNK).expect("RealStft::new");
    let input = buffer(device, samples * 4);
    upload(queue, &input, &real_data(samples as usize, 5));
    let output_size = stage.output_size(CHUNKS);
    let output = buffer(device, output_size);
    let scratch = buffer(device, stage.scratch_size(CHUNKS));
    let bins = (CHUNK / 2 + 1) as u64;
    measure(
        device,
        queue,
        "RealStft FM baseband 1024x3",
        nominal,
        samples,
        "samples",
        samples * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [CHUNKS, chunk, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [2 * CHUNKS, bins, 1]).unwrap(),
                    scratch.slice(..),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: FM audio band from 224.61 kSPS baseband: 6 spectral rows (3
/// chunks), 13-bin lattice selecting 101 bins + 10 guard bins, output chunk 220
/// -> 48.26 kSPS
fn bench_real_istft(device: &wgpu::Device, queue: &wgpu::Queue) {
    // FM audio band from the 224.61 kSPS baseband: 6 rows (3 real STFT chunks),
    // 13-bin lattice selecting 101 bins with 10 guard bins, output chunk 220
    // -> 48.26 kSPS audio.
    const ROWS: u64 = 6;
    const INPUT_WIDTH: u64 = 513;
    const AUDIO_BINS: usize = 101;
    const AUDIO_GUARD: usize = 10;
    const SYNTHESIS_LENGTH: u64 = 111;
    const OUTPUT_CHUNK: u64 = 220;
    const AUDIO_RATE_HZ: f64 = 48_255.920_410_156_25;
    let produced = (ROWS / 2) * 2 * (SYNTHESIS_LENGTH - 1);
    let nominal = produced as f64 / AUDIO_RATE_HZ;
    let mut stage = RealIstft::new(device, 0, AUDIO_BINS, 0, AUDIO_GUARD, OUTPUT_CHUNK as usize)
        .expect("RealIstft::new");
    let input = buffer(device, ROWS * INPUT_WIDTH * 8);
    upload(
        queue,
        &input,
        &complex_data((ROWS * INPUT_WIDTH) as usize, 6),
    );
    let max_chunks = (ROWS / 2) * 2 * (SYNTHESIS_LENGTH - 1) / OUTPUT_CHUNK + 2;
    let output = buffer(device, max_chunks * OUTPUT_CHUNK * 4);
    let scratch_size = stage.scratch_size(ROWS);
    let scratch = [buffer(device, scratch_size), buffer(device, scratch_size)];
    let bytes = ROWS * INPUT_WIDTH * 8 + produced * 4;
    measure(
        device,
        queue,
        "RealIstft FM audio rows=6 chunk=220",
        nominal,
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

/// Use case: 20 MSPS HackRF complex IQ resampled to 16 MSPS (rate 1.25);
/// 300,000 complex samples
fn bench_resampler(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 300_000;
    let rate = 20_000_000.0 / 16_000_000.0;
    let nominal = SAMPLES as f64 / RADIO_RATE_HZ;
    let mut stage = Resampler::new(device, rate).expect("Resampler::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 7));
    let output_size = stage.output_size(SAMPLES);
    // Phase drift can add up to a couple of samples to the produced length.
    let output = buffer(device, output_size + 8 * 8);
    measure(
        device,
        queue,
        "Resampler 20MSPS->16MSPS",
        nominal,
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

/// Use case: ADS-B channel at 16.015625 MSPS (20 MSPS * 6560/8192) resampled to
/// 16 MSPS (rate 1.00098); 242,688 real samples = 237 rows of 1024
fn bench_real_resampler(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B channel: 20 MSPS -> 6560/8192 synthesis at 16.015625 MSPS,
    // resampled to the 16 MSPS target (2 MHz * 8x upsampling).
    const SAMPLES: u64 = 242_688;
    const INPUT_RATE_HZ: f64 = 16_015_625.0;
    let rate = INPUT_RATE_HZ / 16_000_000.0;
    let nominal = SAMPLES as f64 / INPUT_RATE_HZ;
    let mut stage = RealResampler::new(device, rate).expect("RealResampler::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 8));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size + 8 * 4);
    measure(
        device,
        queue,
        "RealResampler ADS-B 16.016->16MSPS",
        nominal,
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

/// Use case: FM demod channel power over 3 ISTFT rows of 1024 complex baseband
/// samples at 224.61 kSPS (one 15 ms source batch)
fn bench_row_power(device: &wgpu::Device, queue: &wgpu::Queue) {
    // FM channel output: 3 full ISTFT rows of 1024 complex baseband samples.
    const ROWS: u64 = 3;
    const WIDTH: u64 = 1024;
    const BASEBAND_RATE_HZ: f64 = 224_609.375;
    let total = ROWS * WIDTH;
    let nominal = total as f64 / BASEBAND_RATE_HZ;
    let mut stage = RowPowerSum::new(device).expect("RowPowerSum::new");
    let input = buffer(device, total * 8);
    upload(queue, &input, &complex_data(total as usize, 9));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RowPowerSum FM 3x1024",
        nominal,
        total,
        "samples",
        total * 8 + output_size,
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

/// Use case: 20 MSPS waterfall: 16,384-bin FFT hop, 8-frame averaging; 40 input
/// spectra = 5 display rows (20 chunks of 16,384 samples)
fn bench_spectrum_averager(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Waterfall: 40 spectra rows (20 hops of 8192 samples) averaged 8:1 into
    // 5 display rows.
    const INPUT_ROWS: u64 = 40;
    const GROUP: u64 = WATERFALL_AVERAGING as u64;
    let width = WATERFALL_FFT as u64;
    let rows = INPUT_ROWS;
    let total = rows * width;
    let nominal = (rows * (WATERFALL_FFT as u64 / 2)) as f64 / RADIO_RATE_HZ;
    let mut stage = SpectrumAverager::new(device, GROUP as usize).expect("SpectrumAverager::new");
    let input = buffer(device, total * 4);
    upload(queue, &input, &real_data(total as usize, 10));
    let output_bytes = (rows / GROUP) * width * 4;
    let output = buffer(device, output_bytes);
    measure(
        device,
        queue,
        "SpectrumAverager 16384x40 group=8",
        nominal,
        total,
        "cells",
        total * 4 + output_bytes,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [rows, width, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [rows / GROUP, width, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS waterfall: 16,384-bin FFT, 8x averaging (40 frames = 5
/// display rows); 5 rows of 16,384 power bins
fn bench_row_quantiles(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Waterfall display rows: 5 averaged rows of 16,384 power bins.
    const ROWS: u64 = 5;
    let width = WATERFALL_FFT as u64;
    let total = ROWS * width;
    let nominal =
        (ROWS * WATERFALL_AVERAGING as u64 * (WATERFALL_FFT as u64 / 2)) as f64 / RADIO_RATE_HZ;
    let mut stage = RowQuantiles::new(device, 0.1, 0.999, -140.0, 0.0).expect("RowQuantiles::new");
    let input = buffer(device, total * 4);
    upload(queue, &input, &real_data(total as usize, 11));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RowQuantiles 16384x5",
        nominal,
        total,
        "cells",
        total * 4 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, width, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, 2, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS waterfall: 16,384-bin FFT, 8x averaging (3.28 ms/display
/// row), 1 s smoothing time constant (alpha ~0.00327); 5 quantile rows
fn bench_spectrogram_levels(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Waterfall adaptive levels: 5 display rows per 15 ms batch, row period
    // 8 * (16384/2) / 20e6 = 3.28 ms, 1 s smoothing time constant.
    const ROWS: u64 = 5;
    let row_period = WATERFALL_AVERAGING as f64 * (WATERFALL_FFT as f64 / 2.0) / RADIO_RATE_HZ;
    let alpha = (row_period / (1.0 + row_period)) as f32;
    let nominal = ROWS as f64 * row_period;
    let mut stage =
        SpectrogramLevels::new(device, alpha, -140.0, 0.0).expect("SpectrogramLevels::new");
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
        "SpectrogramLevels rows=5",
        nominal,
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

/// Use case: 20 MSPS receive stream meter: 1024-sample windows, rank 2 (P99.9);
/// 293 windows = 300,032 complex samples
fn bench_iq_power_peak(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Receive meter: 1024-sample windows, rank 2 (P99.9); 293 windows cover
    // 300,032 samples of a 20 MSPS stream.
    const SET_SIZE: u64 = 1024;
    const ROWS: u64 = 293;
    let total = ROWS * SET_SIZE;
    let nominal = total as f64 / RADIO_RATE_HZ;
    let mut stage =
        IqPowerPeak::<f32>::new(device, SET_SIZE as usize, 2).expect("IqPowerPeak::new");
    let input = buffer(device, total * 8);
    upload(queue, &input, &complex_data(total as usize, 12));
    let output_size = stage.output_size(ROWS);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "IqPowerPeak<f32> meter 293x1024",
        nominal,
        total,
        "samples",
        total * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, SET_SIZE, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, 1, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Demodulators, gain, power, and conversion ---------------------------

/// Use case: 200 kHz FM broadcast channel at 20 MSPS -> 224.61 kSPS baseband,
/// 75 kHz max deviation; 3 rows of 1024 complex samples
fn bench_fm_demodulator(device: &wgpu::Device, queue: &wgpu::Queue) {
    // FM broadcast channel: 3 rows of 1024 complex baseband samples at
    // 224.61 kSPS, 75 kHz maximum deviation.
    const ROWS: u64 = 3;
    const WIDTH: u64 = 1024;
    const BASEBAND_RATE_HZ: f64 = 224_609.375;
    let samples = ROWS * WIDTH;
    let nominal = samples as f64 / BASEBAND_RATE_HZ;
    let omega_max = (std::f64::consts::TAU * 75_000.0 / BASEBAND_RATE_HZ) as f32;
    let mut stage = FmDemodulator::new(device, 0.0, omega_max).expect("FmDemodulator::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 13));
    let output_size = stage.output_size(samples);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "FmDemodulator FM 3x1024",
        nominal,
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: ADS-B channel magnitude at 16.016 MSPS (20 MSPS, 6560/8192
/// synthesis); 237 rows of 1024 complex samples
fn bench_am_demodulator(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B channel: 237 ISTFT rows of 1024 complex samples at 16.016 MSPS.
    const ROWS: u64 = 237;
    const WIDTH: u64 = 1024;
    const CHANNEL_RATE_HZ: f64 = 16_015_625.0;
    let samples = ROWS * WIDTH;
    let nominal = samples as f64 / CHANNEL_RATE_HZ;
    let mut stage = AmDemodulator::new(device).expect("AmDemodulator::new");
    let input = buffer(device, samples * 8);
    upload(queue, &input, &complex_data(samples as usize, 14));
    let output_size = stage.output_size(samples);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "AmDemodulator ADS-B 237x1024",
        nominal,
        samples,
        "samples",
        samples * 8 + output_size,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, WIDTH, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 48 kHz demodulated audio (655 samples from one 3-row FM batch);
/// 100 ms gain-up, 10 ms gain-down, 500 ms DC time constants, target 0.8
fn bench_real_gain(device: &wgpu::Device, queue: &wgpu::Queue) {
    // 48 kHz demodulated audio: 655 samples produced by the RealResampler
    // from the 3-row FM audio batch; 10 ms gain-down, 100 ms gain-up,
    // 500 ms DC time constants, 0.8 target amplitude.
    const SAMPLES: u64 = 655;
    const AUDIO_RATE_HZ: f64 = 48_000.0;
    let nominal = SAMPLES as f64 / AUDIO_RATE_HZ;
    let mut stage = RealGain::new(device, 4800.0, 480.0, 24000.0, 0.8).expect("RealGain::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 15));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "RealGain 48kHz audio 655",
        nominal,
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

/// Use case: 20 MSPS HackRF IQ stream; 300,000 complex samples
fn bench_complex_power(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 300_000;
    let nominal = SAMPLES as f64 / RADIO_RATE_HZ;
    let mut stage = ComplexPower::new(device).expect("ComplexPower::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 16));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "ComplexPower 20MSPS 300k",
        nominal,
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

/// Use case: 20 MSPS complex baseband frequency conversion; 300,000 samples
fn bench_frequency_shift(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 300_000;
    let nominal = SAMPLES as f64 / RADIO_RATE_HZ;
    let mut stage = FrequencyShift::new(device, 0.037).expect("FrequencyShift::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 19));
    let output = buffer(device, SAMPLES * 8);
    measure(
        device,
        queue,
        "FrequencyShift 20MSPS 300k",
        nominal,
        SAMPLES,
        "samples",
        SAMPLES * 16,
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

/// Use case: 2.4 MSPS transmit clip converted for a 20 MSPS TX channel at the
/// default 2500 Hz target bin width (8192-point ISTFT, 988-sample STFT frame,
/// resample rate 2.4e6 / (988 * 2441.40625) = 0.99498); 36,000 complex i8
/// samples (15 ms of clip audio)
fn bench_tx_converter(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 36_000;
    const FRAME_SIZE: u64 = 988;
    const CLIP_RATE_HZ: f64 = 2_400_000.0;
    const RATE: f64 = CLIP_RATE_HZ / (FRAME_SIZE as f64 * (20_000_000.0 / 8192.0));
    const OMEGA: f64 = 0.001;
    let nominal = SAMPLES as f64 / CLIP_RATE_HZ;
    let mut stage =
        TxConverter::<i8>::new(device, FRAME_SIZE as usize, RATE, OMEGA).expect("TxConverter::new");
    let mut input_bytes = Vec::with_capacity(SAMPLES as usize * 2);
    for index in 0..SAMPLES {
        let re = ((index * 37) % 251) as i16 - 125;
        let im = ((index * 53) % 241) as i16 - 120;
        input_bytes.push(re as i8 as u8);
        input_bytes.push(im as i8 as u8);
    }
    let input = buffer(device, SAMPLES * 2);
    upload(queue, &input, &input_bytes);
    let max_frames = (SAMPLES as f64 / RATE / FRAME_SIZE as f64).ceil() as u64 + 4;
    let output = buffer(device, max_frames * FRAME_SIZE * 8);
    let output_bytes = (SAMPLES as f64 / RATE) as u64 * 8;
    measure(
        device,
        queue,
        "TxConverter<i8> 2.4MSPS 36k",
        nominal,
        SAMPLES,
        "samples",
        SAMPLES * 2 + output_bytes,
        |encoder| {
            let frames = stage.frame_count(SAMPLES);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [SAMPLES, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [frames, FRAME_SIZE, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}

/// Use case: 20 MSPS clip IQ converted from f32 to complex i16 (full scale
/// 32768); 300,000 complex samples
fn bench_iq_convert(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 300_000;
    let nominal = SAMPLES as f64 / RADIO_RATE_HZ;
    let mut stage = IqConvert::<i16>::new(device, 32768.0).expect("IqConvert::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 17));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "IqConvert<i16> 20MSPS 300k",
        nominal,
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

/// Use case: 20 MSPS HackRF IQ with receive DC blocking (0.05 s time constant =
/// 1,000,000 samples); 300,000 complex samples
fn bench_dc_blocker(device: &wgpu::Device, queue: &wgpu::Queue) {
    const SAMPLES: u64 = 300_000;
    let time_constant = (RADIO_RATE_HZ * 0.05) as f32;
    let nominal = SAMPLES as f64 / RADIO_RATE_HZ;
    let mut stage = DcBlocker::<f32>::new(device, time_constant).expect("DcBlocker::new");
    let input = buffer(device, SAMPLES * 8);
    upload(queue, &input, &complex_data(SAMPLES as usize, 18));
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "DcBlocker<f32> 20MSPS 300k",
        nominal,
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

/// Use case: pasting/accumulating a 1024-bin, 256-row narrow spectrum into an
/// 8192-bin wide spectrum (transmit clip synthesis)
fn bench_spectrum_paste(device: &wgpu::Device, queue: &wgpu::Queue) {
    const ROWS: u64 = 256;
    const INPUT_WIDTH: u64 = 1024;
    const OUTPUT_WIDTH: u64 = 8192;
    const DEST: usize = 2048;
    let nominal = (ROWS * INPUT_WIDTH) as f64 / RADIO_RATE_HZ;
    let mut stage = SpectrumPaste::new(
        device,
        INPUT_WIDTH as usize,
        OUTPUT_WIDTH as usize,
        DEST,
        true,
    )
    .expect("SpectrumPaste::new");
    let input = buffer(device, ROWS * INPUT_WIDTH * 8);
    upload(
        queue,
        &input,
        &complex_data((ROWS * INPUT_WIDTH) as usize, 20),
    );
    let output = buffer(device, ROWS * OUTPUT_WIDTH * 8);
    measure(
        device,
        queue,
        "SpectrumPaste 256x1024->8192",
        nominal,
        ROWS * OUTPUT_WIDTH,
        "cells",
        ROWS * (INPUT_WIDTH + OUTPUT_WIDTH) * 8,
        |encoder| {
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, INPUT_WIDTH, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, OUTPUT_WIDTH, 1]).unwrap(),
                    0,
                    encoder,
                )
                .unwrap();
        },
    );
}

// --- Correlation, peak detection, slicing, copy, region edit -------------

/// ADS-B preamble template (16 chips, each repeated by the 8x upsampling
/// factor) normalized like the processor's preamble correlator template.
fn adsb_preamble_signal() -> Vec<f32> {
    const PREAMBLE: &str = "1010000101000000";
    const UPSAMPLING: usize = 8;
    let mut raw = Vec::with_capacity(PREAMBLE.len() * UPSAMPLING);
    for chip in PREAMBLE.chars() {
        let value = if chip == '1' { 1.0f32 } else { 0.0f32 };
        raw.extend(std::iter::repeat_n(value, UPSAMPLING));
    }
    normalized_signal(&raw).expect("normalized_signal")
}

/// Use case: ADS-B preamble correlation at 16 MSPS: 128-sample normalized
/// template (16 chips x 8x), energy-normalized with minimum window energy
/// 0.0064; 242,450 samples
fn bench_cross_correlator(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B resampled stream at 16 MSPS: 242,450 samples are produced from the
    // 237-row batch by the 1.00098x real resampler.
    const SAMPLES: u64 = 242_450;
    const OUTPUT_RATE_HZ: f64 = 16_000_000.0;
    let nominal = SAMPLES as f64 / OUTPUT_RATE_HZ;
    let test_signal = adsb_preamble_signal();
    let mut stage = CrossCorrelator::with_options(device, &test_signal, false, true, 0.0064)
        .expect("CrossCorrelator::with_options");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 20));
    let output_len = stage.output_len(SAMPLES);
    let output_size = stage.output_size(SAMPLES);
    let output = buffer(device, output_size);
    measure(
        device,
        queue,
        "CrossCorrelator ADS-B preamble",
        nominal,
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

/// Use case: ADS-B correlator output at 16 MSPS: -8 dBFS threshold, 128-sample
/// preamble window, 1920-sample packet holdoff, 64-peak capacity; 242,450
/// samples
fn bench_peak_detector(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B peak detection on the correlator output at 16 MSPS: -8 dBFS
    // threshold, 128-sample preamble window, 1920-sample packet holdoff,
    // capacity 64 peaks per batch.
    const SAMPLES: u64 = 242_450;
    const CAPACITY: u64 = 64;
    const OUTPUT_RATE_HZ: f64 = 16_000_000.0;
    let threshold = 10f32.powf(-8.0 / 20.0);
    let nominal = SAMPLES as f64 / OUTPUT_RATE_HZ;
    let mut stage = PeakDetector::new(device, threshold, 128, 1920).expect("PeakDetector::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &pulsed_data(SAMPLES as usize, 21, 4096));
    let output_size = stage.output_size(CAPACITY);
    let peaks = buffer(device, output_size);
    let count = buffer(device, 4);
    let [trigger_size, offset_size] = stage.scratch_sizes(SAMPLES);
    let trigger = buffer(device, trigger_size);
    let offsets = buffer(device, offset_size);
    measure(
        device,
        queue,
        "PeakDetector ADS-B 242k",
        nominal,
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

/// Use case: ADS-B packet slicing at 16 MSPS: 242,450-sample stream, 64 peak
/// offsets (32 valid), 32-packet capacity, 1920-sample slices (-127 lead-in ..
/// 1793)
fn bench_slicer(device: &wgpu::Device, queue: &wgpu::Queue) {
    // ADS-B packet slicer at 16 MSPS: 1920-sample packets (127-sample
    // preamble lead-in + packet), 32-packet output capacity, 64 peak offsets.
    const SAMPLES: u64 = 242_450;
    const OFFSET_COUNT: u64 = 64;
    const VALID_OFFSETS: usize = 32;
    const CAPACITY: u64 = 32;
    const SLICE_START: i32 = -127;
    const SLICE_END: i32 = 1793;
    const OUTPUT_RATE_HZ: f64 = 16_000_000.0;
    let nominal = SAMPLES as f64 / OUTPUT_RATE_HZ;
    let offset_range = SLICE_START..(i32::MAX / 2);
    let mut stage = Slicer::new(device, offset_range, SLICE_START..SLICE_END).expect("Slicer::new");
    let input = buffer(device, SAMPLES * 4);
    upload(queue, &input, &real_data(SAMPLES as usize, 22));
    let slice_len = stage.slice_len();
    let stride = ((SAMPLES - (slice_len + 128)) / VALID_OFFSETS as u64).max(1);
    let mut offsets_data = vec![i32::MIN; OFFSET_COUNT as usize];
    for (index, offset) in offsets_data.iter_mut().take(VALID_OFFSETS).enumerate() {
        *offset = (index as u64 * stride) as i32;
    }
    let offsets = buffer(device, OFFSET_COUNT * 4);
    upload(queue, &offsets, &offsets_data);
    let output_size = stage.output_size(CAPACITY);
    let output = buffer(device, output_size);
    let count = buffer(device, 4);
    measure(
        device,
        queue,
        "Slicer ADS-B 242k",
        nominal,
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

/// Use case: 20 MSPS HackRF CS8 clip copy (2 bytes per complex sample): 600,000
/// bytes = 300,000 samples
fn bench_byte_copy(device: &wgpu::Device, queue: &wgpu::Queue) {
    // HackRF native CS8: 2 bytes per complex sample, 300,000 samples in 15 ms.
    const BYTES: u64 = 600_000;
    let nominal = (BYTES / 2) as f64 / RADIO_RATE_HZ;
    let mut stage = ByteCopy::new(device).expect("ByteCopy::new");
    let input = buffer(device, BYTES);
    let source: Vec<u8> = (0..BYTES).map(|index| index as u8).collect();
    upload(queue, &input, &source);
    let output = buffer(device, BYTES);
    measure(
        device,
        queue,
        "ByteCopy 600kB CS8",
        nominal,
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

/// Use case: 20 MSPS clip spectra at 16,384-bin FFT: 40 rows from 20 chunks;
/// noise-edit (amplitude 0.01) rows 8..32 and center bins 4096..=12287
fn bench_spectrum_edit(device: &wgpu::Device, queue: &wgpu::Queue) {
    // Waterfall clip conversion: 20 chunks of 16,384 samples -> 40 spectral
    // rows; noise-edit the center half of the spectrum over 24 rows.
    const CHUNKS: u64 = 20;
    const ROWS: u64 = 2 * CHUNKS;
    let fft_size = WATERFALL_FFT;
    let nominal = (CHUNKS * fft_size as u64) as f64 / RADIO_RATE_HZ;
    let mut stage = SpectrumRegionEdit::new(
        device,
        SpectrumEditConfig {
            fft_size,
            row_start: 8,
            row_end: 32,
            first_bin: 4096,
            last_bin: 12_287,
            kind: SpectrumEditKind::Noise,
            noise_amplitude: 0.01,
            seed: 1,
        },
    )
    .expect("SpectrumRegionEdit::new");
    let cells = ROWS * fft_size as u64;
    let input = buffer(device, cells * 8);
    upload(queue, &input, &complex_data(cells as usize, 23));
    let output = buffer(device, cells * 8);
    measure(
        device,
        queue,
        "SpectrumRegionEdit 16384fft 40rows",
        nominal,
        cells,
        "cells",
        cells * 8 * 2,
        |encoder| {
            // Restart the row cursor so every call edits the same region.
            stage.reset_state(encoder);
            stage
                .encode(
                    device,
                    TypedBufferSlice::new(input.slice(..), [ROWS, fft_size as u64, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [ROWS, fft_size as u64, 1]).unwrap(),
                    encoder,
                )
                .unwrap();
        },
    );
}
