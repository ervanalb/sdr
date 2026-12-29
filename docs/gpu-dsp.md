# GPU DSP stages

GPU-accelerated signal processing for software-defined radio, built on
[wgpu](https://wgpu.rs) and WGSL compute shaders. The same code targets native
Vulkan/Metal/DX12/OpenGL and the browser through WebGPU, with no DSP
dependencies: the FFT planning and shaders live in this crate.

The DSP stages live in the `sdr` crate at `sdr::stages` (with kernels, FFT
planning, and slices under `sdr::kernels`, `sdr::fft`, and `sdr::slice`). The
stage API is always available, including in a lightweight library build with
default features disabled:

```console
cargo build --lib --no-default-features
```

## What's included

| Stage | Turns | Into |
|-----------|-------|------|
| `Stft<T>` | complex `i8`, `i16`, or `f32` samples | overlapping, windowed, DC-centered spectra (arbitrary lengths via Bluestein) |
| `Spectrogram<T>` | complex `i8`, `i16`, or `f32` samples | windowed power spectra |
| `ReassignedSpectrogram<T>` | complex `i8`, `i16`, or `f32` samples | reassigned `[x, y, power, confidence]` points |
| `Istft` | DC-centered spectra | complex time samples at a new rate |
| `RealStft` | real `f32` samples | one-sided complex spectra |
| `RealIstft` | one-sided spectra | real `f32` samples |
| `Resampler` / `RealResampler` | complex or real `f32` | the same stream at a new sample rate |
| `FrequencyShift` | complex `f32` samples | samples multiplied by a streaming complex exponential |
| `RowPowerSum` | a block of complex `f32` | one real power value per row |
| `SpectrumAverager` | real `f32` rows | group-averaged real `f32` rows |
| `RowQuantiles` | real `f32` power rows | low/high dB levels per row |
| `SpectrogramLevels` | `[low, high]` dB quantile rows | smoothed adaptive display min/max dB pair |
| `IqPowerPeak<T>` | complex `i8`, `i16`, or `f32` samples | k-th largest dB power per fixed-size row |
| `FmDemodulator` | complex `f32` baseband | real frequency-deviation samples |
| `AmDemodulator` | complex `f32` baseband | real magnitude samples |
| `RealGain` | real `f32` samples | automatic gain control and DC-removed real `f32` |
| `ComplexPower` | complex `f32` samples | real squared magnitude `|x|^2` per sample |
| `CrossCorrelator` | real `f32` samples | streaming correlation with a fixed test signal |
| `PeakDetector` | real `f32` samples | indices of threshold-triggered window maxima |
| `Slicer` | real `f32` + `i32` offsets | fixed-length slices at those offsets |
| `ByteCopy` | byte-typed slices at arbitrary offsets | the same bytes at a destination offset |
| `IqConvert<T>` | complex `f32` samples | complex `i8`, `i16`, or `f32` storage samples |
| `SpectrumRegionEdit` | complex `f32` spectra | spectra with a row/bin region zeroed or noised |
| `SpectrumPaste` | complex `f32` spectrum rows | a narrow slice pasted/accumulated into a wider spectrum |
| `DcBlocker<T>` | complex `i8`, `i16`, or `f32` samples | complex samples with tracked DC offset removed |
| `TxConverter<T>` | complex `i8`, `i16`, or `f32` samples | resampled, frequency-shifted fixed-size frames |

Complex input stages take `f32`, `i8` (two bytes per sample, divided by
128), or `i16` (four bytes per sample, divided by a caller-supplied
`full_scale` at construction). `IqConvert<T>` performs the inverse storage
conversion; `ByteCopy` handles arbitrary byte ranges including the two-byte
alignment of complex `i8` sample ranges that `copy_buffer_to_buffer` cannot
express; `SpectrumRegionEdit` streams spectra with consecutive row
numbering across calls to zero or noise a selected time/frequency region; and
`DcBlocker<T>` subtracts a leaky-integrator DC estimate from a complex stream
using a parallel segment scan, adding 1 LSB peak-to-peak uniform dithering for
integer sample formats; `SpectrogramLevels` smooths adaptive display-level
pairs with the same shared EMA segment scan, writing the rendered level buffer
the waterfall shader reads; and `TxConverter<T>` chains input decoding,
streaming cubic resampling, frequency shifting, and fixed-frame packing
entirely on the GPU for transmit clip conversion.

Each stage's module documentation contains an overview, a complete example,
and its exact buffer contract. Run `cargo doc --open` to read it.

Pipelines bake their parameters into the shader, so building one compiles.
`Spectrogram::<T>::pipelines` builds the FFT and state-update pipelines for a
chunk size once; `Spectrogram::<T>::with_pipelines` then creates independent
streams (each with its own window, twiddle, and overlap-state buffers) that
share them. `SpectrumAverager` and `RowQuantiles` are `Clone` for the same
reason: a configured instance can be reused across streams.
`SpectrogramLevelsPipelines` shares the EMA segment pipelines across
independent `SpectrogramLevels` streams with the same coefficient and dB
bounds.

## Example: a spectrogram

Stages record work into a command encoder that the caller submits. They
never submit, read back, or require a particular event-loop model.

```rust
use sdr::{Spectrogram, TypedBufferSlice};

fn spectrogram(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: wgpu::Buffer,
) -> sdr::Result<()> {
    let mut spectrogram = Spectrogram::<f32>::new(device, 1024)?;
    let chunks = samples.size() / spectrogram.chunk_bytes();

    // One `f32` power per time-frequency cell.
    let powers = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("powers"),
        size: spectrogram.output_size(chunks),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let scratch_size = spectrogram.scratch_size(chunks);
    let scratch: Vec<wgpu::Buffer> = (0..2)
        .map(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scratch"),
                size: scratch_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        })
        .collect();

    let mut encoder = device.create_command_encoder(&Default::default());
    spectrogram.encode(
        device,
        TypedBufferSlice::new(samples.slice(..), [chunks, 1024, 1])?,
        TypedBufferSlice::new(powers.slice(..), [2 * chunks, 1024, 1])?,
        [scratch[0].slice(..), scratch[1].slice(..)],
        &mut encoder,
    )?;
    queue.submit([encoder.finish()]);
    Ok(())
}
```

## Example: chaining stages

Inputs are never mutated, so one buffer can feed several stages. Scratch is
dead after a call and can be shared; here the real STFT's spectra feed a
row-wise power sum in the same pass.

```rust
use sdr::{RealStft, RowPowerSum, TypedBufferSlice};

fn spectral_power(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: wgpu::Buffer,
) -> sdr::Result<()> {
    let mut stft = RealStft::new(device, 1024)?;
    let mut power = RowPowerSum::new(device)?;

    let chunks = samples.size() / stft.chunk_bytes();
    let frames = 2 * chunks;
    let bins = 513u64;

    let spectra = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spectra"),
        size: stft.output_size(chunks),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let scratch = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scratch"),
        size: stft.scratch_size(chunks),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let row_power = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("row power"),
        size: power.output_size(frames),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    stft.encode(
        device,
        TypedBufferSlice::new(samples.slice(..), [chunks, 1024, 1])?,
        TypedBufferSlice::new(spectra.slice(..), [frames, bins, 1])?,
        scratch.slice(..),
        &mut encoder,
    )?;
    power.encode(
        device,
        TypedBufferSlice::new(spectra.slice(..), [frames, bins, 1])?,
        TypedBufferSlice::new(row_power.slice(..), [frames, 1, 1])?,
        &mut encoder,
    )?;
    queue.submit([encoder.finish()]);
    Ok(())
}
```

## Design

The crate has two layers.

**Templated compute kernels** (`sdr::kernels`) are WGSL source assembled
with `format!`: compile-time parameters and fused helper definitions let an
operation be spliced directly into an FFT stage. This layer is public for
advanced users but is not the primary API.

**Stages** own the GPU resources for one operation: pipelines, bind-group
layouts, windows, twiddle tables, and run-to-run streaming state. A stage is
constructed once with a `&wgpu::Device`, then `encode` validates the caller's
slices and records dispatches into the caller's encoder.

Buffers are described by `TypedBufferSlice`, which carries the element type and
a three-dimensional shape, so the bytes a stage needs are checked before any
dispatch is recorded. Input and output buffers are caller-owned and reusable;
per-stream state such as overlap history lives inside the stage, so
consecutive calls continue a stream seamlessly. Query size helpers such as
`output_size`, `output_len`, and `flush_len` immediately before each call.

In the application, the single core thread owns its wgpu device and queue and
schedules all stage work on that FIFO queue (including frontend-requested
one-shot operations at the lowest priority); frontends never share the core
device/queue across threads, and the GUI's eframe renderer has its own device.

## Requirements

- Rust 1.85 or newer (edition 2024).
- `wgpu` 30 with any WebGPU backend: Vulkan, Metal, DX12, or OpenGL.
- `wasm32-unknown-unknown` for browser builds.

## Testing

```console
cargo test
```

Unit tests pin the FFT plan against [rustfft](https://github.com/ejmahler/RustFFT),
an independent FFT implementation, and validate every generated
WGSL module with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga).
The stage correctness tests live in `tests/stages/` (one module per stage)
and run the stages end to end against CPU reference algorithms on any
available adapter, including software rasterizers; they skip automatically when
none is available:

```console
cargo test --test stages
```

Isolated stage benchmarks live in `benches/stages.rs` and time each stage on
roughly 15 ms of data sized for a stated strenuous plausible SDR use case
(20 MSPS HackRF input or a derived channel/audio rate). Use-case assumptions
are documented alongside each benchmark in `benches/stages.rs`; each result
reports its real-time factor (`nominal duration / call time`), and `--list`
or a name substring selects a subset:

```console
cargo bench --bench stages
cargo bench --bench stages -- stft
```

## License

Licensed under either of [Apache License, Version 2.0](../LICENSE-APACHE) or
[MIT license](../LICENSE-MIT) at your option.
