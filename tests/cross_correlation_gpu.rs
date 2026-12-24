//! End-to-end tests for the cross-correlation stage.

mod common;

use common::*;
use sdr::{CrossCorrelator, TypedBufferSlice, normalized_signal};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("GPU tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn unit_energy_signal(signal: &[f32]) -> Vec<f32> {
    let energy = signal
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    let scale = 1.0 / energy.sqrt();
    signal
        .iter()
        .map(|value| (f64::from(*value) * scale) as f32)
        .collect()
}

fn reference(input: &[f32], test_signal: &[f32]) -> Vec<f32> {
    let len = test_signal.len();
    let test_signal = unit_energy_signal(test_signal);
    (0..input.len())
        .map(|n| {
            let mut sum = 0.0f64;
            for (k, &tap) in test_signal.iter().enumerate() {
                let index = n as isize - len as isize + 1 + k as isize;
                if index >= 0 && (index as usize) < input.len() {
                    sum += f64::from(tap) * f64::from(input[index as usize]);
                }
            }
            sum as f32
        })
        .collect()
}

fn run_chunked(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    correlator: &mut CrossCorrelator,
    input: &[f32],
    parts: &[usize],
) -> Vec<f32> {
    let input_buffer = storage_buffer(device, (input.len() * 4) as u64, "input");

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        queue.write_buffer(
            &input_buffer,
            0,
            bytemuck::cast_slice(&input[offset..offset + part]),
        );
        let output = storage_buffer(device, (part * 4).max(4) as u64, "output");
        let mut encoder = device.create_command_encoder(&Default::default());
        let output_len = correlator.output_len(part as u64);
        correlator
            .encode(
                device,
                TypedBufferSlice::new(input_buffer.slice(0..part as u64 * 4), [part as u64, 1, 1])
                    .unwrap(),
                TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
                &mut encoder,
            )
            .expect("encode");
        submit(device, queue, encoder);
        let raw = read(device, queue, &output);
        combined.extend_from_slice(&bytemuck::cast_slice::<u8, f32>(&raw)[..output_len as usize]);
        offset += part;
    }
    assert_eq!(offset, input.len());
    combined
}

#[test]
fn cross_correlation_matches_host_reference_across_chunkings() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let test_signal = normalized_signal(&[1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let input = f32_samples(517);
    let expected = reference(&input, &test_signal);

    let chunkings: &[Vec<usize>] = &[vec![517], vec![3, 1, 7, 60, 2, 200, 244], vec![1; 517]];
    for parts in chunkings {
        let mut correlator = CrossCorrelator::new(&device, &test_signal).unwrap();
        let actual = run_chunked(&device, &queue, &mut correlator, &input, parts);
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-4,
                "chunking {parts:?}, sample {index}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn cross_correlation_detects_a_delayed_impulse() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[0.0, 1.0, 0.0, -1.0]).unwrap();
    let mut input = vec![0.0f32; 32];
    let match_start = 9usize;
    input[match_start..match_start + template.len()].copy_from_slice(&template);
    let mut correlator = CrossCorrelator::new(&device, &template).unwrap();
    let output = run_chunked(&device, &queue, &mut correlator, &input, &[5, 22, 5]);
    let peak = output
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap();
    assert_eq!(peak, match_start + template.len() - 1);
    let expected_peak = template
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    assert!((output[peak] - expected_peak).abs() < 1e-3);
}

#[test]
fn reset_state_restarts_the_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, -0.5, 0.25]).unwrap();
    let input = f32_samples(41);
    let expected = reference(&input, &template);
    let mut correlator = CrossCorrelator::new(&device, &template).unwrap();
    let _ = run_chunked(&device, &queue, &mut correlator, &input, &[20, 21]);
    let mut encoder = device.create_command_encoder(&Default::default());
    correlator.reset_state(&mut encoder);
    submit(&device, &queue, encoder);
    let actual = run_chunked(&device, &queue, &mut correlator, &input, &[41]);
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-4,
            "sample {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn cross_correlation_validates_parameters_and_shapes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    assert!(CrossCorrelator::new(&device, &[]).is_err());
    assert!(CrossCorrelator::new(&device, &[1.0, f32::NAN]).is_err());
    assert!(CrossCorrelator::new(&device, &[0.0, 0.0]).is_err());
    assert!(CrossCorrelator::with_options(&device, &[1.0, 0.0], false, true, -1.0).is_err());
    assert!(CrossCorrelator::with_options(&device, &[1.0, 0.0], false, true, f32::NAN).is_err());
    let mut correlator = CrossCorrelator::new(&device, &[1.0, 0.0]).unwrap();
    let input = storage_buffer(&device, 4 * 4, "input");
    let output = storage_buffer(&device, 3 * 4, "output");
    let mut encoder = device.create_command_encoder(&Default::default());
    let error = correlator
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [4, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [3, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(error, sdr::Error::InvalidShape { .. }));
}

fn reference_decimated(input: &[f32], test_signal: &[f32]) -> Vec<f32> {
    let len = test_signal.len();
    let test_signal = unit_energy_signal(test_signal);
    (0..input.len() / len)
        .map(|block| {
            let mut sum = 0.0f64;
            for k in 0..len {
                sum += f64::from(test_signal[k]) * f64::from(input[block * len + k]);
            }
            sum as f32
        })
        .collect()
}

#[test]
fn decimation_matches_block_reference_across_chunkings() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, -0.5, 2.0, 0.25]).unwrap();
    let input = f32_samples(413);
    let expected = reference_decimated(&input, &template);

    let chunkings: &[Vec<usize>] = &[
        vec![413],
        vec![1, 2, 3, 4, 5, 60, 7, 200, 131],
        vec![3; 137].into_iter().chain([2]).collect(),
    ];
    for parts in chunkings {
        assert_eq!(parts.iter().sum::<usize>(), input.len());
        let mut correlator = CrossCorrelator::with_decimation(&device, &template, true).unwrap();
        let actual = run_chunked(&device, &queue, &mut correlator, &input, parts);
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-4,
                "chunking {parts:?}, block {index}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn decimation_decodes_manchester_symbols_by_sign() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let upsampling = 4usize;
    let mut raw = Vec::new();
    for chip in [1.0f32, 0.0] {
        for _ in 0..upsampling {
            raw.push(chip);
        }
    }
    let template = normalized_signal(&raw).unwrap();

    let bits = [1u8, 0, 1, 1, 0, 1, 0, 0];
    let mut input = Vec::new();
    for bit in bits {
        let chips = if bit == 1 { [1.0, 0.0] } else { [0.0, 1.0] };
        for chip in chips {
            for _ in 0..upsampling {
                input.push(chip * 2.5);
            }
        }
    }
    // Leave a trailing partial block to verify it is withheld.
    input.extend_from_slice(&[0.5, 0.25, 0.125]);

    let mut correlator = CrossCorrelator::with_decimation(&device, &template, true).unwrap();
    let output = run_chunked(
        &device,
        &queue,
        &mut correlator,
        &input,
        &[7, 5, 11, 9, 7, 28],
    );
    assert_eq!(output.len(), bits.len());
    for (index, (bit, &value)) in bits.iter().zip(&output).enumerate() {
        if *bit == 1 {
            assert!(value > 0.0, "bit {index} should be positive, got {value}");
        } else {
            assert!(value < 0.0, "bit {index} should be negative, got {value}");
        }
    }
}

#[test]
fn decimation_reset_restarts_block_alignment() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, 0.0, -1.0]).unwrap();
    let input = f32_samples(61);
    let expected = reference_decimated(&input, &template);
    let mut correlator = CrossCorrelator::with_decimation(&device, &template, true).unwrap();
    let _ = run_chunked(&device, &queue, &mut correlator, &input, &[61]);
    let mut encoder = device.create_command_encoder(&Default::default());
    correlator.reset_state(&mut encoder);
    submit(&device, &queue, encoder);
    let actual = run_chunked(&device, &queue, &mut correlator, &input, &[4, 9, 48]);
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-4,
            "block {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn energy_normalization_scores_unity_and_rejects_high_baseline() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap();
    let unit = unit_energy_signal(&template);

    for scale in [1.0f32, 7.0] {
        let match_start = 5usize;
        let mut input = vec![0.0f32; 32];
        for (index, &value) in unit.iter().enumerate() {
            input[match_start + index] = value * scale;
        }
        let mut correlator =
            CrossCorrelator::with_energy_normalization(&device, &template, true).unwrap();
        let output = run_chunked(&device, &queue, &mut correlator, &input, &[3, 10, 19]);
        let peak_index = match_start + unit.len() - 1;
        assert!(
            (output[peak_index] - 1.0).abs() < 1e-4,
            "scale {scale}: score {}",
            output[peak_index]
        );
    }

    // A constant baseline cancels from the zero-mean template numerator but
    // raises window energy, so the normalized score drops.
    let baseline = 2.0f32;
    let window: Vec<f32> = unit.iter().map(|value| value + baseline).collect();
    let match_start = 4usize;
    let mut input = vec![0.0f32; 24];
    input[match_start..match_start + window.len()].copy_from_slice(&window);
    let mut correlator =
        CrossCorrelator::with_energy_normalization(&device, &template, true).unwrap();
    let output = run_chunked(&device, &queue, &mut correlator, &input, &[24]);
    let peak_index = match_start + unit.len() - 1;
    let expected = 1.0 / (1.0 + baseline * baseline * unit.len() as f32).sqrt();
    assert!(
        (output[peak_index] - expected).abs() < 1e-2,
        "baseline score {} vs expected {expected}",
        output[peak_index]
    );
    assert!(output[peak_index] < 0.25);

    // An all-zero window produces zero rather than NaN.
    let mut correlator =
        CrossCorrelator::with_energy_normalization(&device, &template, true).unwrap();
    let output = run_chunked(&device, &queue, &mut correlator, &vec![0.0f32; 16], &[16]);
    assert!(output.iter().all(|&value| value == 0.0));
}

#[test]
fn energy_normalization_options_compose_with_decimation() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, 0.0, -1.0, 0.5]).unwrap();
    let unit = unit_energy_signal(&template);
    let mut input = Vec::new();
    for scale in [2.0f32, -3.0, 5.0] {
        input.extend(unit.iter().map(|value| value * scale));
    }
    let mut correlator =
        CrossCorrelator::with_options(&device, &template, true, true, 0.0).unwrap();
    let output = run_chunked(&device, &queue, &mut correlator, &input, &[3, 5, 4]);
    assert_eq!(output.len(), 3);
    assert!((output[0] - 1.0).abs() < 1e-4);
    assert!((output[1] + 1.0).abs() < 1e-4);
    assert!((output[2] - 1.0).abs() < 1e-4);

    let mut raw = CrossCorrelator::with_options(&device, &template, true, false, 0.0).unwrap();
    let raw_output = run_chunked(&device, &queue, &mut raw, &input, &[12]);
    let expected = reference_decimated(&input, &template);
    for (index, (&actual, &expected)) in raw_output.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-4,
            "raw block {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn unit_energy_test_signal_scores_unity_without_energy_normalization() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap();
    let unit = unit_energy_signal(&template);
    let match_start = 4usize;
    let mut input = vec![0.0f32; 20];
    input[match_start..match_start + unit.len()].copy_from_slice(&unit);
    let mut correlator = CrossCorrelator::new(&device, &template).unwrap();
    let output = run_chunked(&device, &queue, &mut correlator, &input, &[20]);
    let peak = output[match_start + unit.len() - 1];
    assert!((peak - 1.0).abs() < 1e-4, "peak {peak}");
}

#[test]
fn min_window_energy_gates_low_energy_windows() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let template = normalized_signal(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap();
    let unit = unit_energy_signal(&template);
    let low_start = 3usize;
    let high_start = 20usize;
    let mut input = vec![0.0f32; 40];
    for (index, &value) in unit.iter().enumerate() {
        input[low_start + index] = value * 0.1;
        input[high_start + index] = value * 2.0;
    }
    let low_peak_index = low_start + unit.len() - 1;
    let high_peak_index = high_start + unit.len() - 1;

    let mut normalized =
        CrossCorrelator::with_options(&device, &template, false, true, 1.0).unwrap();
    let output = run_chunked(&device, &queue, &mut normalized, &input, &[11, 17, 12]);
    assert_eq!(output[low_peak_index], 0.0);
    assert!((output[high_peak_index] - 1.0).abs() < 1e-4);

    let mut raw = CrossCorrelator::with_options(&device, &template, false, false, 1.0).unwrap();
    let output = run_chunked(&device, &queue, &mut raw, &input, &[40]);
    assert_eq!(output[low_peak_index], 0.0);
    assert!((output[high_peak_index] - 2.0).abs() < 1e-4);
}
