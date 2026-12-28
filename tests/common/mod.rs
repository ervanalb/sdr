//! Shared helpers for GPU integration tests.
//!
//! Integration tests in this directory skip themselves when no wgpu adapter is
//! available, so `cargo test` works on headless CI machines as well.

// Each integration test binary compiles this module and uses a different
// subset of the helpers.
#![allow(dead_code)]

use pollster::block_on;
use sdr::{Complex, ReassignedSpectrogram, Spectrogram, Stft, TypedBufferSlice, TypedElement};

/// Obtain a device and queue for a stage correctness test.
///
/// Prints a skip notice and returns `None` when no adapter is available.
pub fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("GPU tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

/// Try to create a device and queue. Returns `None` when no adapter is
/// available, which makes tests skip rather than fail.
pub fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    eprintln!(
        "sdr tests: using adapter `{}` ({:?})",
        info.name, info.backend
    );
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("sdr test device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue))
}

pub fn storage_buffer(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Upload `bytes` into a new storage buffer padded to a four-byte multiple.
pub fn upload(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let padded = bytes.len().max(4).next_multiple_of(4);
    let buffer = storage_buffer(device, padded as u64, "test input");
    let mut content = vec![0u8; padded];
    content[..bytes.len()].copy_from_slice(bytes);
    queue.write_buffer(&buffer, 0, &content);
    buffer
}

/// Allocate `count` distinct scratch buffers of `size` bytes each.
pub fn scratch_buffers(
    device: &wgpu::Device,
    size: u64,
    count: usize,
    label: &str,
) -> Vec<wgpu::Buffer> {
    (0..count)
        .map(|index| storage_buffer(device, size, &format!("{label} {index}")))
        .collect()
}

/// Allocate the five scratch buffers expected by `ReassignedSpectrogram`.
///
/// The first four are spectrum-sized and the fifth holds unquantized cells.
pub fn reassigned_scratch(
    device: &wgpu::Device,
    spectrum_size: u64,
    cell_size: u64,
    label: &str,
) -> Vec<wgpu::Buffer> {
    let mut buffers: Vec<wgpu::Buffer> = (0..4)
        .map(|index| storage_buffer(device, spectrum_size, &format!("{label} {index}")))
        .collect();
    buffers.push(storage_buffer(device, cell_size, &format!("{label} 4")));
    buffers
}

/// Full slices of the five scratch buffers expected by `ReassignedSpectrogram`.
pub fn scratch_slices(scratch: &[wgpu::Buffer]) -> [wgpu::BufferSlice<'_>; 5] {
    std::array::from_fn(|index| scratch[index].slice(..))
}

/// Allocate the two scratch buffers expected by `Spectrogram`.
pub fn spectrogram_scratch(device: &wgpu::Device, size: u64, label: &str) -> Vec<wgpu::Buffer> {
    scratch_buffers(device, size, 2, label)
}

pub fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
    let size = buffer.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
    rx.recv()
        .expect("map callback dropped")
        .expect("map failed");

    let data = slice
        .get_mapped_range()
        .expect("mapped range unavailable")
        .to_vec();
    staging.unmap();
    data
}

/// Run one encoded command buffer to completion.
pub fn submit(device: &wgpu::Device, queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) {
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
}

/// Host-side reference STFT.
///
/// `stream` is a complex interleaved `f64` stream. Returns interleaved complex
/// `f64` output frames, already windowed, shifted, and scaled.
///
/// The per-frame transform is delegated to [rustfft], so the GPU pipeline is
/// checked against an independent, widely used FFT implementation.
pub fn reference_stft(stream: &[(f64, f64)], chunk: usize) -> Vec<(f64, f64)> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;

    let half = chunk / 2;
    let chunks = stream.len() / chunk;
    let frames = chunks * 2;
    let window: Vec<f64> = (0..chunk)
        .map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / chunk as f64).cos())
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(chunk);

    let mut out = vec![(0.0, 0.0); frames * chunk];
    for frame in 0..frames {
        let chunk_index = frame / 2;
        let mut time = vec![Complex::new(0.0, 0.0); chunk];
        for (i, sample) in time.iter_mut().enumerate() {
            let value = if frame % 2 == 1 {
                stream[chunk_index * chunk + i]
            } else if i < half {
                if chunk_index == 0 {
                    (0.0, 0.0)
                } else {
                    stream[(chunk_index - 1) * chunk + half + i]
                }
            } else {
                stream[chunk_index * chunk + i - half]
            };
            *sample = Complex::new(value.0 * window[i], value.1 * window[i]);
        }

        fft.process(&mut time);

        for (k, value) in time.iter().enumerate() {
            let shifted = (k + half) % chunk;
            out[frame * chunk + shifted] = (value.re / chunk as f64, value.im / chunk as f64);
        }
    }
    out
}

/// Host-side reference reassigned spectrogram.
///
/// `stream` is a complex interleaved `f64` stream. Each cell is
/// `[power, time adjustment (samples), frequency adjustment (bins)]`, with the
/// same framing and bin layout as the GPU stage.
pub fn reference_reassigned(stream: &[(f64, f64)], chunk: usize) -> Vec<[f64; 3]> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    use std::f64::consts::{PI, TAU};

    let half = chunk / 2;
    let chunks = stream.len() / chunk;
    let frames = chunks * 2;
    let n = chunk as f64;
    let window: Vec<f64> = (0..chunk)
        .map(|k| 0.5 - 0.5 * (TAU * k as f64 / n).cos())
        .collect();
    let ramped: Vec<f64> = (0..chunk)
        .map(|k| (k as f64 - n / 2.0) * window[k])
        .collect();
    let derivative: Vec<f64> = (0..chunk)
        .map(|k| (PI / n) * (TAU * k as f64 / n).sin())
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(chunk);

    let mut out = vec![[0.0f64; 3]; frames * chunk];
    for frame in 0..frames {
        let chunk_index = frame / 2;
        let mut raw = vec![(0.0f64, 0.0f64); chunk];
        for (i, value) in raw.iter_mut().enumerate() {
            *value = if frame % 2 == 1 {
                stream[chunk_index * chunk + i]
            } else if i < half {
                if chunk_index == 0 {
                    (0.0, 0.0)
                } else {
                    stream[(chunk_index - 1) * chunk + half + i]
                }
            } else {
                stream[chunk_index * chunk + i - half]
            };
        }

        let transform = |weights: &[f64]| {
            let mut time: Vec<Complex<f64>> = raw
                .iter()
                .zip(weights)
                .map(|(&(re, im), &w)| Complex::new(re * w, im * w))
                .collect();
            fft.process(&mut time);
            time
        };
        let windowed = transform(&window);
        let time_ramped = transform(&ramped);
        let derivative_windowed = transform(&derivative);

        for k in 0..chunk {
            let denom = windowed[k];
            let cell = if denom.norm_sqr() == 0.0 {
                [0.0, 0.0, 0.0]
            } else {
                let time_ratio = time_ramped[k] / denom;
                let frequency_ratio = derivative_windowed[k] / denom;
                [
                    denom.norm_sqr() / (n * n),
                    time_ratio.re,
                    -(n / (2.0 * PI)) * frequency_ratio.im,
                ]
            };
            let shifted = (k + half) % chunk;
            out[frame * chunk + shifted] = cell;
        }
    }
    out
}

/// Host-side spectrogram powers: `abs(X_w)^2` per cell.
pub fn reference_spectrogram(stream: &[(f64, f64)], chunk: usize) -> Vec<f32> {
    reference_stft(stream, chunk)
        .iter()
        .map(|&(re, im)| (re * re + im * im) as f32)
        .collect()
}

/// Host plane-fit confidence for one reassigned cell.
///
/// Mirrors the GPU confidence kernel in `f64`; `cells` holds
/// `[power, time adjustment, frequency adjustment]` in the shifted cell order.
pub fn reference_confidence(
    cells: &[[f64; 3]],
    row: usize,
    col: usize,
    chunk: usize,
    frames: usize,
) -> f64 {
    const RIDGE: f64 = 1.0e-3;
    const PRIOR_VARIANCE: f64 = 0.25;
    const PRIOR_WEIGHT: f64 = 2.0;
    const INCOHERENCE: f64 = 0.25;
    const PRIOR: f64 = 0.5;

    let center_power = cells[row * chunk + col][0];
    let time_scale = 2.0 / chunk as f64;

    let mut sum_w = 0.0;
    let mut count = 0usize;
    let mut s_u = 0.0;
    let mut s_v = 0.0;
    let mut s_uu = 0.0;
    let mut s_uv = 0.0;
    let mut s_vv = 0.0;
    let mut b_t0 = 0.0;
    let mut b_t1 = 0.0;
    let mut b_t2 = 0.0;
    let mut b_f0 = 0.0;
    let mut b_f1 = 0.0;
    let mut b_f2 = 0.0;

    for dr in -1i32..=1 {
        for dc in -1i32..=1 {
            if dr == 0 && dc == 0 {
                continue;
            }
            let nr = row as i32 + dr;
            let nc = col as i32 + dc;
            if nr < 0 || nr >= frames as i32 || nc < 0 || nc >= chunk as i32 {
                continue;
            }
            let neighbor = nr as usize * chunk + nc as usize;
            let weight = cells[neighbor][0];
            if weight <= 0.0 {
                continue;
            }
            let u = f64::from(dr);
            let v = f64::from(dc);
            let t = cells[neighbor][1] * time_scale;
            let f = cells[neighbor][2];
            sum_w += weight;
            count += 1;
            s_u += weight * u;
            s_v += weight * v;
            s_uu += weight * u * u;
            s_uv += weight * u * v;
            s_vv += weight * v * v;
            b_t0 += weight * t;
            b_t1 += weight * u * t;
            b_t2 += weight * v * t;
            b_f0 += weight * f;
            b_f1 += weight * u * f;
            b_f2 += weight * v * f;
        }
    }

    if count == 0 || sum_w <= 1.0e-30 {
        return PRIOR;
    }
    if center_power <= 0.0 {
        return 0.0;
    }

    let inv_w = 1.0 / sum_w;
    let a00 = 1.0 + RIDGE;
    let a01 = s_u * inv_w;
    let a02 = s_v * inv_w;
    let a11 = s_uu * inv_w + RIDGE;
    let a12 = s_uv * inv_w;
    let a22 = s_vv * inv_w + RIDGE;

    let c00 = a11 * a22 - a12 * a12;
    let c01 = a02 * a12 - a01 * a22;
    let c02 = a01 * a12 - a02 * a11;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = a01 * a02 - a00 * a12;
    let c22 = a00 * a11 - a01 * a01;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    let inv_det = 1.0 / det;

    let bt0 = b_t0 * inv_w;
    let bt1 = b_t1 * inv_w;
    let bt2 = b_t2 * inv_w;
    let bf0 = b_f0 * inv_w;
    let bf1 = b_f1 * inv_w;
    let bf2 = b_f2 * inv_w;

    let beta_t0 = (c00 * bt0 + c01 * bt1 + c02 * bt2) * inv_det;
    let beta_t1 = (c01 * bt0 + c11 * bt1 + c12 * bt2) * inv_det;
    let beta_t2 = (c02 * bt0 + c12 * bt1 + c22 * bt2) * inv_det;
    let beta_f0 = (c00 * bf0 + c01 * bf1 + c02 * bf2) * inv_det;
    let beta_f1 = (c01 * bf0 + c11 * bf1 + c12 * bf2) * inv_det;
    let beta_f2 = (c02 * bf0 + c12 * bf1 + c22 * bf2) * inv_det;
    let inv00 = c00 * inv_det;

    let mut ss_t = 0.0;
    let mut ss_f = 0.0;
    for dr in -1i32..=1 {
        for dc in -1i32..=1 {
            if dr == 0 && dc == 0 {
                continue;
            }
            let nr = row as i32 + dr;
            let nc = col as i32 + dc;
            if nr < 0 || nr >= frames as i32 || nc < 0 || nc >= chunk as i32 {
                continue;
            }
            let neighbor = nr as usize * chunk + nc as usize;
            let weight = cells[neighbor][0];
            if weight <= 0.0 {
                continue;
            }
            let u = f64::from(dr);
            let v = f64::from(dc);
            let q = weight * inv_w;
            let rt = cells[neighbor][1] * time_scale - (beta_t0 + beta_t1 * u + beta_t2 * v);
            let rf = cells[neighbor][2] - (beta_f0 + beta_f1 * u + beta_f2 * v);
            ss_t += q * rt * rt;
            ss_f += q * rf * rf;
        }
    }

    let dof = (count as f64 - 3.0).max(0.0);
    let sigma_t = (ss_t + PRIOR_WEIGHT * PRIOR_VARIANCE) / (dof + PRIOR_WEIGHT);
    let sigma_f = (ss_f + PRIOR_WEIGHT * PRIOR_VARIANCE) / (dof + PRIOR_WEIGHT);
    let variance_t = (sigma_t * inv00).max(1.0e-12);
    let variance_f = (sigma_f * inv00).max(1.0e-12);

    let center_t = cells[row * chunk + col][1] * time_scale;
    let center_f = cells[row * chunk + col][2];
    let residual_t = center_t - beta_t0;
    let residual_f = center_f - beta_f0;

    let log_ratio = 0.5
        * ((variance_t + INCOHERENCE) * (variance_f + INCOHERENCE) / (variance_t * variance_f))
            .ln()
        - 0.5
            * (residual_t * residual_t * (1.0 / variance_t - 1.0 / (variance_t + INCOHERENCE))
                + residual_f * residual_f * (1.0 / variance_f - 1.0 / (variance_f + INCOHERENCE)));
    let logit = (PRIOR / (1.0 - PRIOR)).ln() + log_ratio;
    let clamped = logit.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Host reference point list for the reassigned spectrogram.
pub fn reference_reassigned_points(stream: &[(f64, f64)], chunk: usize) -> Vec<[f32; 4]> {
    let cells = reference_reassigned(stream, chunk);
    let frames = cells.len() / chunk;
    let half = chunk as f64 / 2.0;
    let mut points = vec![[0.0f32; 4]; cells.len()];
    for index in 0..cells.len() {
        let row = index / chunk;
        let col = index % chunk;
        let [power, time, frequency] = cells[index];
        let x = col as f64 + frequency;
        let y = row as f64 + time / half;
        let confidence = reference_confidence(&cells, row, col, chunk, frames);
        points[index] = [x as f32, y as f32, power as f32, confidence as f32];
    }
    points
}

/// Read the point list produced by a `ReassignedSpectrogram` call.
pub fn read_points(bytes: &[u8]) -> Vec<[f32; 4]> {
    assert_eq!(bytes.len() % 16, 0);
    bytes
        .chunks_exact(16)
        .map(|chunk| {
            [
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
            ]
        })
        .collect()
}

/// Run a reassigned spectrogram end-to-end in one call and compare it against
/// the host reference.
pub fn check_reassigned<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stage: &mut ReassignedSpectrogram<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) where
    Complex<T>: TypedElement,
{
    let chunk_bytes = stage.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(
        device,
        stage.output_size(chunks as u64),
        "reassigned output",
    );
    let scratch = reassigned_scratch(
        device,
        stage.scratch_size(chunks as u64),
        stage.cell_scratch_size(chunks as u64),
        "reassigned scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned"),
    });
    stage
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::<f32>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 4])
                .expect("output shape"),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let actual = read_points(&read(device, queue, &output));
    let reference = reference_reassigned_points(stream, chunk);
    assert_points_close(&actual, &reference, chunk, chunks);
}

/// Compare two reassigned point lists within f32/f64 tolerance.
pub fn assert_points_close(
    actual: &[[f32; 4]],
    reference: &[[f32; 4]],
    chunk: usize,
    chunks: usize,
) {
    assert_eq!(actual.len(), reference.len());
    let _ = chunks;
    for index in 0..reference.len() {
        let frame = index / chunk;
        let bin = index % chunk;
        let [ax, ay, ap, ac] = actual[index];
        let [rx, ry, rp, rc] = reference[index];

        // Reassignment divides by the windowed component, so cells far below
        // their frame's peak are numerically unstable and not useful to
        // compare between f32 and f64.
        let frame_peak = reference[frame * chunk..(frame + 1) * chunk]
            .iter()
            .map(|point| point[2])
            .fold(0.0f32, f32::max);
        let reliable = rp > 0.0 && rp > frame_peak * 1.0e-4;

        if reliable {
            assert!(
                (f64::from(ax) - f64::from(rx)).abs() <= 1.0e-2 + 5.0e-3 * f64::from(rx).abs(),
                "chunk {chunk}, frame {frame}, bin {bin}: x {ax} vs {rx}"
            );
            assert!(
                (f64::from(ay) - f64::from(ry)).abs() <= 1.0e-2 + 5.0e-3 * f64::from(ry).abs(),
                "chunk {chunk}, frame {frame}, bin {bin}: y {ay} vs {ry}"
            );
        }

        assert!(
            (f64::from(ap) - f64::from(rp)).abs() <= 1.0e-5 + 1.0e-2 * f64::from(rp).abs(),
            "chunk {chunk}, frame {frame}, bin {bin}: power {ap:e} vs {rp:e}"
        );

        let saturated = |value: f32| value <= 0.01 || value >= 0.99;
        assert!(
            (ac - rc).abs() <= 0.01 || (saturated(ac) && saturated(rc)),
            "chunk {chunk}, frame {frame}, bin {bin}: confidence {ac} vs {rc}"
        );
    }
}

/// Run a spectrogram end-to-end in one call and return its real power output.
pub fn spectrogram_output<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stage: &mut Spectrogram<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
) -> Vec<f32>
where
    Complex<T>: TypedElement,
{
    let chunk_bytes = stage.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(
        device,
        stage.output_size(chunks as u64),
        "spectrogram output",
    );
    let scratch = spectrogram_scratch(
        device,
        stage.scratch_size(chunks as u64),
        "spectrogram scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("spectrogram"),
    });
    stage
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::<f32>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1])
                .expect("output shape"),
            [scratch[0].slice(..), scratch[1].slice(..)],
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let bytes = read(device, queue, &output);
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// Run a spectrogram end-to-end in one call and compare it against the host
/// reference.
pub fn check_spectrogram<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stage: &mut Spectrogram<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) where
    Complex<T>: TypedElement,
{
    let actual = spectrogram_output(device, queue, stage, chunk, chunks, samples);
    let reference = reference_spectrogram(stream, chunk);
    assert_eq!(actual.len(), reference.len());
    for (index, (&a, &r)) in actual.iter().zip(&reference).enumerate() {
        assert!(
            (f64::from(a) - f64::from(r)).abs() <= 1.0e-5 + 1.0e-3 * f64::from(r).abs(),
            "chunk {chunk}, frame {}, bin {}: power {a:e} vs {r:e}",
            index / chunk,
            index % chunk
        );
    }
}

/// Convert interleaved complex `f32` samples to `Complex<f64>`.
pub fn complex_f64(samples: &[f32]) -> Vec<Complex<f64>> {
    samples
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0] as f64, pair[1] as f64))
        .collect()
}

/// Host-side reference inverse STFT.
///
/// `spectra` holds `rows * input_width` complex samples in DC-centered bin
/// order; `rows` must be even. `carry` and `overlap` are the persistent state
/// from earlier calls (`overlap` must have `K` entries: the pending output
/// first half followed by the previous row's second half). Returns the full
/// output rows, the new remainder, and the new overlap.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn reference_istft(
    spectra: &[Complex<f64>],
    input_width: usize,
    start_bin: usize,
    n_bins: usize,
    left_pad: usize,
    right_pad: usize,
    output_chunk: usize,
    carry: &[Complex<f64>],
    overlap: &[Complex<f64>],
) -> (Vec<Complex<f64>>, Vec<Complex<f64>>, Vec<Complex<f64>>) {
    use rustfft::FftPlanner;

    let k = left_pad + n_bins + right_pad;
    let half = k / 2;
    assert_eq!(overlap.len(), k);
    let rows = spectra.len() / input_width;
    assert!(
        rows.is_multiple_of(2),
        "inverse STFT input rows must be even"
    );
    let dc_input_bin = start_bin as i128 + half as i128 - left_pad as i128;
    let flip_odd_rows = (dc_input_bin - (input_width / 2) as i128).rem_euclid(2) == 1;

    let mut planner = FftPlanner::<f64>::new();
    let inverse = planner.plan_fft_inverse(k);
    let transform = |row: usize| {
        let mut padded = vec![Complex::new(0.0, 0.0); k];
        for bin in 0..n_bins {
            padded[left_pad + bin] = spectra[row * input_width + start_bin + bin];
        }
        let mut time: Vec<Complex<f64>> = (0..k).map(|index| padded[(index + half) % k]).collect();
        inverse.process(&mut time);
        if flip_odd_rows && row % 2 == 1 {
            for sample in &mut time {
                *sample = -*sample;
            }
        }
        time
    };

    let mut pending = overlap[..half].to_vec();
    let mut earlier = overlap[half..].to_vec();
    let mut stream: Vec<Complex<f64>> = carry.to_vec();

    for pair in 0..rows / 2 {
        let first = transform(2 * pair);
        let second = transform(2 * pair + 1);

        // First half: the pending reconstructed half-chunk. Second half: the
        // previous row's second half plus this row's first half.
        stream.extend_from_slice(&pending);
        for index in 0..half {
            stream.push(earlier[index] + first[index]);
        }

        for index in 0..half {
            pending[index] = first[half + index] + second[index];
            earlier[index] = second[half + index];
        }
    }

    let mut new_overlap = pending;
    new_overlap.extend_from_slice(&earlier);

    let chunks = stream.len() / output_chunk;
    let split = chunks * output_chunk;
    let output = stream[..split].to_vec();
    let new_carry = stream[split..].to_vec();
    (output, new_carry, new_overlap)
}

/// Run an `f32` STFT and return its raw interleaved complex output.
pub fn stft_f32_output(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: usize,
    chunks: usize,
    samples: &[f32],
) -> Vec<f32> {
    let mut stft = Stft::<f32>::new(device, chunk).expect("Stft::new");
    stft_output(
        device,
        queue,
        &mut stft,
        chunk,
        chunks,
        bytemuck::cast_slice(samples),
    )
}

/// Convert complex interleaved `f32` samples to the reference stream.
pub fn stream_f32(input: &[f32]) -> Vec<(f64, f64)> {
    input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0] as f64, pair[1] as f64))
        .collect()
}

/// Convert complex interleaved `i8` samples to the reference stream.
pub fn stream_i8(input: &[i8]) -> Vec<(f64, f64)> {
    input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0] as f64 / 128.0, pair[1] as f64 / 128.0))
        .collect()
}

/// Deterministic pseudo-random complex `i8` samples in `-127..=127`.
pub fn i8_samples(count: usize) -> Vec<i8> {
    let mut state = 0x1234_5678u32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 24) as i32 - 128).clamp(-127, 127) as i8
        })
        .collect()
}

/// Convert complex interleaved `i16` samples normalized by `full_scale` to the
/// reference stream.
pub fn stream_i16(input: &[i16], full_scale: f32) -> Vec<(f64, f64)> {
    let scale = f64::from(full_scale);
    input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (f64::from(pair[0]) / scale, f64::from(pair[1]) / scale))
        .collect()
}

/// Convert complex interleaved `i16` samples to the equivalent `f32` samples
/// divided by `full_scale`.
pub fn normalized_f32(input: &[i16], full_scale: f32) -> Vec<f32> {
    input
        .iter()
        .map(|&value| value as f32 / full_scale)
        .collect()
}

/// Deterministic pseudo-random complex `i16` samples covering the full range.
pub fn i16_samples(count: usize) -> Vec<i16> {
    let mut state = 0x51ed_270bu32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as u16 as i16
        })
        .collect()
}

/// Deterministic pseudo-random complex `f32` samples in `[-1, 1)`.
pub fn f32_samples(count: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9u32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// Run an STFT end-to-end in one call and return its interleaved complex
/// `f32` output.
pub fn stft_output<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stft: &mut Stft<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
) -> Vec<f32>
where
    Complex<T>: TypedElement,
{
    let chunk_bytes = stft.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft"),
    });
    stft.encode(
        device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
            .expect("input shape"),
        TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1])
            .expect("output shape"),
        scratch.slice(..),
        &mut encoder,
    )
    .expect("encode");
    submit(device, queue, encoder);

    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

/// Run an STFT end-to-end in one call and compare against the reference.
///
/// `samples` are the raw input bytes and `stream` is the same data converted
/// to the host reference representation.
pub fn check_stft<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stft: &mut Stft<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) where
    Complex<T>: TypedElement,
{
    let actual = stft_output(device, queue, stft, chunk, chunks, samples);
    let reference = reference_stft(stream, chunk);
    assert_close(&actual, &reference, chunk, chunks);
}

fn assert_close(actual: &[f32], reference: &[(f64, f64)], chunk: usize, chunks: usize) {
    assert_eq!(actual.len(), reference.len() * 2);
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (i, &(re, im)) in reference.iter().enumerate() {
        let dr = (actual[2 * i] as f64 - re).abs();
        let di = (actual[2 * i + 1] as f64 - im).abs();
        let error = dr.max(di);
        if error > worst {
            worst = error;
            worst_at = i;
        }
    }
    assert!(
        worst < 1e-4,
        "chunk {chunk}, {chunks} chunks: max error {worst:e} at complex sample {worst_at} \
         (frame {}, bin {})",
        worst_at / chunk,
        worst_at % chunk
    );
}
