//! End-to-end tests for the AM demodulator stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{AmDemodulator, Error, TypedBufferSlice};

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
