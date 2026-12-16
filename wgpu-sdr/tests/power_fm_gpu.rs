//! End-to-end tests for the row power-sum, FM / AM demodulator, and real gain
//! processors.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{
    AmDemodulator, Complex, Error, FmDemodulator, RealGain, RowPowerSum, TypedBufferSlice,
};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn reference_row_power(stream: &[(f64, f64)], width: usize) -> Vec<f64> {
    stream
        .chunks(width)
        .map(|row| row.iter().map(|&(re, im)| re * re + im * im).sum::<f64>())
        .collect()
}

fn run_row_power(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: usize,
    width: usize,
    samples: &[f32],
) -> Vec<f32> {
    assert_eq!(samples.len(), rows * width * 2);
    let mut power = RowPowerSum::new(device).expect("RowPowerSum::new");

    let input = storage_buffer(device, (rows * width * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, power.output_size(rows as u64), "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("row power"),
    });
    power
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, width as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(output.slice(..), [rows as u64, 1, 1]).expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

#[test]
fn row_power_matches_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for (rows, width) in [(1usize, 1usize), (3, 7), (5, 64), (2, 100), (8, 33)] {
        let samples = f32_samples(rows * width * 2);
        let stream = stream_f32(&samples);
        let actual = run_row_power(&device, &queue, rows, width, &samples);
        let reference = reference_row_power(&stream, width);
        assert_eq!(actual.len(), reference.len());
        let worst = actual
            .iter()
            .zip(&reference)
            .map(|(&a, &r)| (a as f64 - r).abs())
            .fold(0.0f64, f64::max);
        assert!(
            worst < 1e-5,
            "rows {rows}, width {width}: max row-power error {worst:e}"
        );
    }
}

#[test]
fn row_power_validates_shapes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut power = RowPowerSum::new(&device).unwrap();
    let input = storage_buffer(&device, 4 * 8 * 8, "input");
    // Large enough for every shape used below, including the mismatched one.
    let output = storage_buffer(&device, 4 * 8 * 4, "output");

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, f32>| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("row power validation"),
        });
        power.encode(&device, input, output, &mut encoder)
    };

    // Output must hold exactly one value per row.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [4, 8, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [4, 2, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    // A zero-width row is rejected rather than producing an empty reduction.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [4, 0, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    // Channels other than one are not a two-dimensional block.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [4, 4, 2]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );
}

fn wrap_phase(angle: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    angle - tau * (angle / tau).round()
}

/// Reference FM demodulation over raveled data starting from `prev_arg`.
fn reference_fm(stream: &[(f64, f64)], omega_e: f64, omega_max: f64) -> Vec<f64> {
    let mut prev_arg = 0.0f64;
    stream
        .iter()
        .map(|&(re, im)| {
            let arg = im.atan2(re);
            let delta = arg - prev_arg - omega_e;
            prev_arg = arg;
            wrap_phase(delta) / omega_max
        })
        .collect()
}

fn run_fm(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    demod: &mut FmDemodulator,
    shape: [u64; 3],
    samples: &[f32],
) -> Vec<f32> {
    let elements = (shape[0] * shape[1] * shape[2]) as usize;
    assert_eq!(samples.len(), elements * 2);
    let input = storage_buffer(device, (elements * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, demod.output_size(elements as u64), "output");

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fm") });
    demod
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

fn assert_fm_close(actual: &[f32], reference: &[f64], what: &str) {
    assert_eq!(actual.len(), reference.len(), "{what}: output length");
    let worst = actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| (a as f64 - r).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < 2e-5, "{what}: max error {worst:e}");
}

#[test]
fn fm_matches_reference_for_any_shape() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let omega_e = 0.1f64;
    let omega_max = std::f64::consts::PI;

    // Raveled data of 60 samples viewed with several different shapes.
    for shape in [[60u64, 1, 1], [12, 5, 1], [3, 5, 4], [2, 3, 10]] {
        let elements = (shape[0] * shape[1] * shape[2]) as usize;
        let samples = f32_samples(elements * 2);
        let stream = stream_f32(&samples);
        let mut demod = FmDemodulator::new(&device, omega_e as f32, omega_max as f32).unwrap();
        let actual = run_fm(&device, &queue, &mut demod, shape, &samples);
        let reference = reference_fm(&stream, omega_e, omega_max);
        assert_fm_close(&actual, &reference, &format!("shape {shape:?}"));
    }
}

#[test]
fn fm_streaming_continues_the_previous_phase() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let omega_e = -0.05f64;
    let omega_max = 0.75f64;

    // Two calls over one raveled stream. The split is a multiple of 32 complex
    // samples so the second slice starts 256-byte aligned.
    let total = 256usize;
    let split = 128usize;
    let samples = f32_samples(total * 2);
    let stream = stream_f32(&samples);

    let mut demod = FmDemodulator::new(&device, omega_e as f32, omega_max as f32).unwrap();

    let input = storage_buffer(&device, (total * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output1 = storage_buffer(&device, demod.output_size(split as u64), "output1");
    let output2 = storage_buffer(
        &device,
        demod.output_size((total - split) as u64),
        "output2",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fm part 1"),
    });
    demod
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(0..(split as u64) * 8), [split as u64, 1, 1])
                .unwrap(),
            TypedBufferSlice::new(output1.slice(..), [split as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fm part 2"),
    });
    demod
        .encode(
            &device,
            TypedBufferSlice::new(
                input.slice((split as u64) * 8..),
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

    let reference = reference_fm(&stream, omega_e, omega_max);
    assert_fm_close(&actual, &reference, "two-call stream");
}

#[test]
fn fm_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let omega_e = 0.2f64;
    let omega_max = std::f64::consts::PI;
    let elements = 96usize;
    let samples = f32_samples(elements * 2);
    let stream = stream_f32(&samples);

    let mut demod = FmDemodulator::new(&device, omega_e as f32, omega_max as f32).unwrap();
    let input = storage_buffer(&device, (elements * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, demod.output_size(elements as u64), "output");

    // Warm the state, then reset and run again.
    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fm reset"),
        });
        if reset {
            demod.reset_state(&mut encoder);
        }
        demod
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [elements as u64, 1, 1]).unwrap(),
                TypedBufferSlice::new(output.slice(..), [elements as u64, 1, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    let reference = reference_fm(&stream, omega_e, omega_max);
    assert_fm_close(&actual, &reference, "after reset");
}

#[test]
fn fm_rejects_invalid_parameters() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for (omega_e, omega_max) in [
        (0.0f32, 0.0f32),
        (0.0, -1.0),
        (0.0, f32::INFINITY),
        (f32::NAN, 1.0),
    ] {
        let err = FmDemodulator::new(&device, omega_e, omega_max).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { .. }),
            "omega_e {omega_e}, omega_max {omega_max}: unexpected error {err}"
        );
    }
}

#[test]
fn fm_requires_matching_output_shape() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut demod = FmDemodulator::new(&device, 0.0, std::f32::consts::PI).unwrap();
    let input = storage_buffer(&device, 8 * 8, "input");
    let output = storage_buffer(&device, 8 * 4, "output");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fm shape validation"),
    });
    let err = demod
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

/// Reference AM demodulation over raveled data.
fn reference_am(stream: &[(f64, f64)]) -> Vec<f64> {
    stream
        .iter()
        .map(|&(re, im)| (re * re + im * im).sqrt())
        .collect()
}

fn run_am(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    demod: &mut AmDemodulator,
    shape: [u64; 3],
    samples: &[f32],
) -> Vec<f32> {
    let elements = (shape[0] * shape[1] * shape[2]) as usize;
    assert_eq!(samples.len(), elements * 2);
    let input = storage_buffer(device, (elements * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, demod.output_size(elements as u64), "output");

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("am") });
    demod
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

fn assert_am_close(actual: &[f32], reference: &[f64], what: &str) {
    assert_eq!(actual.len(), reference.len(), "{what}: output length");
    let worst = actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| (a as f64 - r).abs())
        .fold(0.0f64, f64::max);
    assert!(worst < 2e-5, "{what}: max error {worst:e}");
}

#[test]
fn am_matches_reference_for_any_shape() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // Raveled data of 60 samples viewed with several different shapes.
    for shape in [[60u64, 1, 1], [12, 5, 1], [3, 5, 4], [2, 3, 10]] {
        let elements = (shape[0] * shape[1] * shape[2]) as usize;
        let samples = f32_samples(elements * 2);
        let stream = stream_f32(&samples);
        let mut demod = AmDemodulator::new(&device).unwrap();
        let actual = run_am(&device, &queue, &mut demod, shape, &samples);
        let reference = reference_am(&stream);
        assert_am_close(&actual, &reference, &format!("shape {shape:?}"));
    }
}

#[test]
fn am_calls_are_independent() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let elements = 64usize;
    let samples = f32_samples(elements * 2);
    let shape = [elements as u64, 1, 1];

    let mut demod = AmDemodulator::new(&device).unwrap();
    let first = run_am(&device, &queue, &mut demod, shape, &samples);
    let second = run_am(&device, &queue, &mut demod, shape, &samples);
    assert_eq!(first, second);
}

#[test]
fn am_requires_matching_output_shape() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut demod = AmDemodulator::new(&device).unwrap();
    let input = storage_buffer(&device, 8 * 8, "input");
    let output = storage_buffer(&device, 8 * 4, "output");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("am shape validation"),
    });
    let err = demod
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
