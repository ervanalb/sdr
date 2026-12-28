//! End-to-end tests for the real gain stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{Error, RealGain, TypedBufferSlice};

/// Reference DC removal and automatic gain control state.
struct GainReference {
    dc: f64,
    peak: f64,
    gain: f64,
    alpha_up: f64,
    alpha_down: f64,
    alpha_dc: f64,
    target: f64,
}

impl GainReference {
    fn new(up: f64, down: f64, dc: f64, target: f64) -> Self {
        let alpha = |tau: f64| 1.0 - (-1.0 / tau).exp();
        Self {
            dc: 0.0,
            peak: target,
            gain: 1.0,
            alpha_up: alpha(up),
            alpha_down: alpha(down),
            alpha_dc: alpha(dc),
            target,
        }
    }

    fn process(&mut self, samples: &[f32]) -> Vec<f64> {
        samples
            .iter()
            .map(|&sample| {
                let x = sample as f64;
                self.dc += self.alpha_dc * (x - self.dc);
                let ac = x - self.dc;
                let magnitude = ac.abs();
                let released = self.peak + self.alpha_up * (magnitude - self.peak);
                self.peak = magnitude.max(released).max(1e-12);
                let desired = self.target / self.peak;
                let alpha = if desired < self.gain {
                    self.alpha_down
                } else {
                    self.alpha_up
                };
                self.gain += alpha * (desired - self.gain);
                ac * self.gain
            })
            .collect()
    }
}

fn run_gain(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gain_stage: &mut RealGain,
    shape: [u64; 3],
    samples: &[f32],
) -> Vec<f32> {
    let elements = (shape[0] * shape[1] * shape[2]) as usize;
    assert_eq!(samples.len(), elements);
    let input = storage_buffer(device, (elements * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, gain_stage.output_size(elements as u64), "output");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gain"),
    });
    gain_stage
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), shape).expect("input shape"),
            TypedBufferSlice::new(output.slice(..), shape).expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

fn assert_gain_close(actual: &[f32], reference: &[f64], what: &str) {
    assert_eq!(actual.len(), reference.len(), "{what}: output length");
    let worst = actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| (a as f64 - r).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < 2e-4, "{what}: max error {worst:e}");
}

#[test]
fn gain_matches_reference_for_any_shape() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (up, down, dc, target) = (2048.0f32, 256.0f32, 1024.0f32, 0.8f32);
    let elements = 120usize;
    let samples: Vec<f32> = (0..elements)
        .map(|index| {
            let phase = std::f64::consts::TAU * 3_000.0 * index as f64 / 48_000.0;
            0.25 + 0.3 * phase.sin() as f32
        })
        .collect();
    let reference =
        GainReference::new(up as f64, down as f64, dc as f64, target as f64).process(&samples);
    for shape in [[120u64, 1, 1], [24, 5, 1], [3, 5, 8], [2, 3, 20]] {
        let mut stage = RealGain::new(&device, up, down, dc, target).unwrap();
        let actual = run_gain(&device, &queue, &mut stage, shape, &samples);
        assert_gain_close(&actual, &reference, &format!("shape {shape:?}"));
    }
}

#[test]
fn gain_streaming_continues_state_and_reset_restores_initial_state() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (up, down, dc, target) = (1024.0f32, 128.0f32, 512.0f32, 0.8f32);
    // 128 real samples split after 64 samples: 256-byte aligned offsets.
    let total = 128usize;
    let split = 64usize;
    let samples: Vec<f32> = (0..total)
        .map(|index| {
            let phase = std::f64::consts::TAU * 2_000.0 * index as f64 / 48_000.0;
            0.1 + 0.4 * phase.sin() as f32
        })
        .collect();
    let reference =
        GainReference::new(up as f64, down as f64, dc as f64, target as f64).process(&samples);

    let mut stage = RealGain::new(&device, up, down, dc, target).unwrap();
    let input = storage_buffer(&device, (total * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output1 = storage_buffer(&device, (split * 4) as u64, "output1");
    let output2 = storage_buffer(&device, ((total - split) * 4) as u64, "output2");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gain part 1"),
    });
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(0..(split * 4) as u64), [split as u64, 1, 1])
                .unwrap(),
            TypedBufferSlice::new(output1.slice(..), [split as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gain part 2"),
    });
    stage
        .encode(
            &device,
            TypedBufferSlice::new(
                input.slice((split * 4) as u64..),
                [(total - split) as u64, 1, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(output2.slice(..), [(total - split) as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&read(
        &device, &queue, &output2,
    )));
    assert_gain_close(&actual, &reference, "two-call stream");

    // Reset and run the same samples on the still-warm stage.
    let output3 = storage_buffer(&device, (total * 4) as u64, "output3");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gain reset"),
    });
    stage.reset_state(&mut encoder);
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [total as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(output3.slice(..), [total as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);
    let reset_actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output3)).to_vec();
    assert_gain_close(&reset_actual, &reference, "after reset");
}

#[test]
fn gain_dc_removal_and_target_amplitude_converge() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // A steady sinusoid with a DC offset should lose its mean and rise toward
    // the target peak amplitude.
    let elements = 9600usize;
    let samples: Vec<f32> = (0..elements)
        .map(|index| {
            let phase = std::f64::consts::TAU * 1_000.0 * index as f64 / 48_000.0;
            0.45 + 0.05 * phase.sin() as f32
        })
        .collect();
    let target = 0.8f32;
    let mut stage = RealGain::new(&device, 1200.0, 240.0, 480.0, target).unwrap();
    let output = run_gain(
        &device,
        &queue,
        &mut stage,
        [elements as u64, 1, 1],
        &samples,
    );
    let tail = &output[output.len() - 960..];
    let mean = tail.iter().map(|&v| v as f64).sum::<f64>() / tail.len() as f64;
    let peak = tail
        .iter()
        .map(|&v| (v as f64).abs())
        .fold(0.0f64, f64::max);
    assert!(mean.abs() < 2e-3, "residual DC mean {mean:e}");
    assert!(
        (peak - f64::from(target)).abs() < 0.02,
        "steady-state peak {peak} should approach target {target}"
    );
    assert!(tail.iter().all(|value| value.is_finite()));
}

#[test]
fn gain_rejects_invalid_parameters() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let bad = [
        ("gain_up_time_constant", 0.0f32, 1.0, 1.0, 0.8),
        ("gain_up_time_constant", -1.0, 1.0, 1.0, 0.8),
        ("gain_up_time_constant", f32::NAN, 1.0, 1.0, 0.8),
        ("gain_down_time_constant", 1.0, 0.0, 1.0, 0.8),
        ("gain_down_time_constant", 1.0, f32::INFINITY, 1.0, 0.8),
        ("dc_time_constant", 1.0, 1.0, 0.0, 0.8),
        ("dc_time_constant", 1.0, 1.0, f32::NAN, 0.8),
        ("target_max_amplitude", 1.0, 1.0, 1.0, 0.0),
        ("target_max_amplitude", 1.0, 1.0, 1.0, -0.5),
        ("target_max_amplitude", 1.0, 1.0, 1.0, f32::INFINITY),
    ];
    for (name, up, down, dc, target) in bad {
        let err = RealGain::new(&device, up, down, dc, target).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { name: actual, .. } if actual == name),
            "{name} = ({up}, {down}, {dc}, {target}): unexpected error {err}"
        );
    }
}

#[test]
fn gain_requires_matching_output_shape() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut stage = RealGain::new(&device, 4800.0, 480.0, 24000.0, 0.8).unwrap();
    let input = storage_buffer(&device, 8 * 4, "input");
    let output = storage_buffer(&device, 8 * 4, "output");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gain shape validation"),
    });
    let err = stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [2, 4, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [1, 8, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );
}

#[test]
fn gain_zero_input_stays_finite_and_zero() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut stage = RealGain::new(&device, 480.0, 48.0, 4800.0, 0.8).unwrap();
    let samples = vec![0.0f32; 512];
    let output = run_gain(&device, &queue, &mut stage, [512, 1, 1], &samples);
    assert!(
        output
            .iter()
            .all(|value| *value == 0.0 && value.is_finite())
    );
}
