//! End-to-end transmit converter tests against a host reference.

use crate::common::*;
use sdr::{Complex, TxConverter, TypedBufferSlice, TypedElement};

/// Catmull-Rom resampling with zeros outside the stream.
fn reference_resample(stream: &[Complex<f64>], rate: f64) -> Vec<Complex<f64>> {
    let mut out = Vec::new();
    let mut m = 0usize;
    loop {
        let position = m as f64 * rate;
        if position >= stream.len() as f64 {
            break;
        }
        let j = position.floor();
        let f = position - j;
        let j = j as isize;
        let tap = |index: isize| {
            if index < 0 || index as usize >= stream.len() {
                Complex::new(0.0, 0.0)
            } else {
                stream[index as usize]
            }
        };
        let p0 = tap(j - 1);
        let p1 = tap(j);
        let p2 = tap(j + 1);
        let p3 = tap(j + 2);
        let f2 = f * f;
        let f3 = f2 * f;
        out.push(
            0.5 * (p1 * 2.0
                + (p2 - p0) * f
                + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * f2
                + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * f3),
        );
        m += 1;
    }
    out
}

/// Shift a stream by `omega` radians per sample starting at phase zero.
fn reference_shift(stream: &[Complex<f64>], omega: f64) -> Vec<Complex<f64>> {
    stream
        .iter()
        .enumerate()
        .map(|(index, sample)| {
            let phase = omega * index as f64;
            *sample * Complex::new(phase.cos(), phase.sin())
        })
        .collect()
}

/// Split a stream into fixed frames, zero-padding the final partial frame.
fn reference_frames(stream: &[Complex<f64>], frame_size: usize) -> Vec<f32> {
    if stream.is_empty() {
        return Vec::new();
    }
    let frames = stream.len().div_ceil(frame_size);
    let mut out = vec![0.0f32; frames * frame_size * 2];
    for (index, sample) in stream.iter().enumerate() {
        out[index * 2] = sample.re as f32;
        out[index * 2 + 1] = sample.im as f32;
    }
    out
}

struct Run {
    encoded: Vec<f32>,
    flushed: Vec<f32>,
    expected_encode_frames: Vec<u64>,
    expected_flush_frames: u64,
}

fn run_converter<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: &[Complex<T>],
    parts: &[usize],
    frame_size: usize,
    mut make: impl FnMut(&wgpu::Device) -> TxConverter<T>,
) -> Run
where
    Complex<T>: TypedElement + bytemuck::Pod,
{
    let bytes = bytemuck::cast_slice(samples);
    let input = upload(device, queue, bytes);
    let mut stage = make(device);
    let mut encoded = Vec::new();
    let mut expected_encode_frames = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        let frames = stage.frame_count(part as u64);
        expected_encode_frames.push(frames);
        let output_bytes = frames * frame_size as u64 * 8;
        let output = storage_buffer(device, output_bytes.max(8), "tx frames");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tx converter encode"),
        });
        let element_bytes = core::mem::size_of::<Complex<T>>() as u64;
        let slice =
            input.slice(offset as u64 * element_bytes..(offset + part) as u64 * element_bytes);
        stage
            .encode(
                device,
                TypedBufferSlice::new(slice, [part as u64, 1, 1]).unwrap(),
                TypedBufferSlice::new(output.slice(..), [frames, frame_size as u64, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        submit(device, queue, encoder);
        if output_bytes > 0 {
            let raw = read(device, queue, &output);
            encoded.extend_from_slice(
                &bytemuck::cast_slice::<u8, f32>(&raw)[..(output_bytes / 4) as usize],
            );
        }
        offset += part;
    }
    let flush_frames = stage.flush_frames();
    let output_bytes = flush_frames * frame_size as u64 * 8;
    let output = storage_buffer(device, output_bytes.max(8), "tx flush");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tx converter flush"),
    });
    stage
        .flush(
            device,
            TypedBufferSlice::new(output.slice(..), [flush_frames, frame_size as u64, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);
    let flushed = if output_bytes > 0 {
        let raw = read(device, queue, &output);
        bytemuck::cast_slice::<u8, f32>(&raw)[..(output_bytes / 4) as usize].to_vec()
    } else {
        Vec::new()
    };
    Run {
        encoded,
        flushed,
        expected_encode_frames,
        expected_flush_frames: flush_frames,
    }
}

fn assert_frames_match(actual: &[f32], expected: &[f32], frame_size: usize, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: frame output length (frame_size {frame_size})"
    );
    let mut worst = 0.0f64;
    for (a, b) in actual.iter().zip(expected) {
        worst = worst.max((f64::from(*a) - f64::from(*b)).abs());
    }
    assert!(
        worst < 6e-3,
        "{label}: max frame error {worst:e} over {} frames",
        expected.len() / (frame_size * 2)
    );
}

#[test]
fn tx_converter_resamples_shifts_and_frames_a_streamed_f32_input() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let frame_size = 12usize;
    let rate = 48_000.0 / 56_250.0;
    let omega = 0.17_f64;
    let samples: Vec<Complex<f64>> = (0..503)
        .map(|i| Complex::new((i as f64 * 0.11).sin() * 0.7, (i as f64 * 0.07).cos() * 0.6))
        .collect();
    let input: Vec<Complex<f32>> = samples
        .iter()
        .map(|sample| Complex::new(sample.re as f32, sample.im as f32))
        .collect();
    // Deliberately unaligned part boundaries exercise the full-buffer binding
    // path as well as cross-chunk resampler state.
    let parts = [37usize, 149, 64, 200, 53];
    assert_eq!(parts.iter().sum::<usize>(), input.len());

    let run = run_converter(&device, &queue, &input, &parts, frame_size, |device| {
        TxConverter::<f32>::new(device, frame_size, rate, omega).unwrap()
    });
    let reference = reference_shift(&reference_resample(&samples, rate), omega);
    let mut expected = reference_frames(&reference, frame_size);
    let total_frames = expected.len() / (frame_size * 2);
    assert_eq!(
        run.expected_encode_frames.iter().sum::<u64>() + run.expected_flush_frames,
        total_frames as u64,
        "frame_count and flush_frames must cover every emitted frame"
    );
    let mut combined = run.encoded.clone();
    assert_eq!(
        combined.len() / (frame_size * 2),
        total_frames - run.expected_flush_frames as usize
    );
    combined.extend_from_slice(&run.flushed);
    assert_frames_match(&combined, &expected, frame_size, "f32 stream");

    // A stream shorter than one frame emits no full frames until flush, and
    // flush zero-pads the remaining frame samples.
    let short_input = input[..5].to_vec();
    let short_run = run_converter(&device, &queue, &short_input, &[5], frame_size, |device| {
        TxConverter::<f32>::new(device, frame_size, rate, omega).unwrap()
    });
    assert_eq!(short_run.expected_encode_frames[0], 0);
    let short_reference = reference_shift(&reference_resample(&samples[..5], rate), omega);
    expected = reference_frames(&short_reference, frame_size);
    let mut short_combined = short_run.encoded.clone();
    short_combined.extend_from_slice(&short_run.flushed);
    assert_frames_match(&short_combined, &expected, frame_size, "short f32");
}

#[test]
fn tx_converter_decodes_integer_input_formats() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let frame_size = 9usize;
    let rate = 1.0_f64;
    let omega = 0.0_f64;
    let parts = [17usize, 46, 21];

    let i8_samples: Vec<Complex<i8>> = (0..84)
        .map(|i| Complex::new((i * 3) as i8, (i * 5 - 40) as i8))
        .collect();
    let i8_reference: Vec<Complex<f64>> = i8_samples
        .iter()
        .map(|sample| Complex::new(f64::from(sample.re) / 128.0, f64::from(sample.im) / 128.0))
        .collect();
    let run = run_converter(&device, &queue, &i8_samples, &parts, frame_size, |device| {
        TxConverter::<i8>::new(device, frame_size, rate, omega).unwrap()
    });
    let expected = reference_frames(&reference_resample(&i8_reference, rate), frame_size);
    let mut combined = run.encoded;
    combined.extend_from_slice(&run.flushed);
    assert_frames_match(&combined, &expected, frame_size, "i8 decode");

    let i16_samples: Vec<Complex<i16>> = (0..84)
        .map(|i| Complex::new((i * 317) as i16, (i * 501 - 9000) as i16))
        .collect();
    let full_scale = 32768.0f32;
    let i16_reference: Vec<Complex<f64>> = i16_samples
        .iter()
        .map(|sample| {
            Complex::new(
                f64::from(sample.re) / f64::from(full_scale),
                f64::from(sample.im) / f64::from(full_scale),
            )
        })
        .collect();
    let run = run_converter(
        &device,
        &queue,
        &i16_samples,
        &parts,
        frame_size,
        |device| TxConverter::<i16>::new(device, frame_size, rate, omega, full_scale).unwrap(),
    );
    let expected = reference_frames(&reference_resample(&i16_reference, rate), frame_size);
    let mut combined = run.encoded;
    combined.extend_from_slice(&run.flushed);
    assert_frames_match(&combined, &expected, frame_size, "i16 decode");
}

#[test]
fn tx_converter_records_multiple_calls_in_one_encoder() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let frame_size = 8usize;
    let rate = 0.8_f64;
    let omega = 0.05_f64;
    let samples: Vec<Complex<f32>> = (0..200)
        .map(|i| Complex::new((i as f32 * 0.13).sin(), (i as f32 * 0.17).cos()))
        .collect();
    let input = upload(&device, &queue, bytemuck::cast_slice(&samples));
    let mut stage = TxConverter::<f32>::new(&device, frame_size, rate, omega).unwrap();
    let parts = [23usize, 45, 132];
    let max_frames = (samples.len() as f64 / (rate * frame_size as f64)).ceil() as u64 + 4;
    let output = storage_buffer(&device, max_frames * frame_size as u64 * 8, "one encoder");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tx converter shared encoder"),
    });
    let mut offset = 0usize;
    let mut frame_offset = 0u64;
    for part in parts {
        let frames = stage.frame_count(part as u64);
        let input_slice = input.slice((offset * 8) as u64..((offset + part) * 8) as u64);
        let output_slice = output.slice(
            frame_offset * frame_size as u64 * 8..(frame_offset + frames) * frame_size as u64 * 8,
        );
        stage
            .encode(
                &device,
                TypedBufferSlice::new(input_slice, [part as u64, 1, 1]).unwrap(),
                TypedBufferSlice::new(output_slice, [frames, frame_size as u64, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        offset += part;
        frame_offset += frames;
    }
    let flush_frames = stage.flush_frames();
    let output_slice = output.slice(
        frame_offset * frame_size as u64 * 8..(frame_offset + flush_frames) * frame_size as u64 * 8,
    );
    stage
        .flush(
            &device,
            TypedBufferSlice::new(output_slice, [flush_frames, frame_size as u64, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    frame_offset += flush_frames;
    submit(&device, &queue, encoder);
    let raw = read(&device, &queue, &output);
    let actual =
        bytemuck::cast_slice::<u8, f32>(&raw)[..(frame_offset as usize * frame_size * 2)].to_vec();
    let samples64: Vec<Complex<f64>> = samples
        .iter()
        .map(|sample| Complex::new(f64::from(sample.re), f64::from(sample.im)))
        .collect();
    let expected = reference_frames(
        &reference_shift(&reference_resample(&samples64, rate), omega),
        frame_size,
    );
    assert_frames_match(&actual, &expected, frame_size, "shared encoder");
}
