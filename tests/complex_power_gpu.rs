//! End-to-end tests for the complex power stage.

mod common;

use common::*;
use sdr::{Complex, ComplexPower, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("GPU tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

#[test]
fn complex_power_matches_host_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut stage = ComplexPower::new(&device).expect("stage");

    let input: Vec<f32> = f32_samples(4096 * 2);
    let samples: Vec<Complex<f32>> = input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect();
    let expected: Vec<f32> = samples.iter().map(|value| value.norm_sqr()).collect();

    let input_buffer = storage_buffer(&device, (samples.len() * 8) as u64, "input");
    queue.write_buffer(&input_buffer, 0, bytemuck::cast_slice(&samples));
    let output_buffer = storage_buffer(&device, stage.output_size(samples.len() as u64), "output");

    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input_buffer.slice(..), [4096, 1, 1]).unwrap(),
            TypedBufferSlice::new(output_buffer.slice(..), [4096, 1, 1]).unwrap(),
            &mut encoder,
        )
        .expect("encode");
    submit(&device, &queue, encoder);

    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output_buffer)).to_vec();
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5 * expected.abs().max(1.0),
            "sample {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn complex_power_rejects_shape_mismatch() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut stage = ComplexPower::new(&device).expect("stage");
    let input = storage_buffer(&device, 8 * 8, "input");
    let output = storage_buffer(&device, 8 * 4, "output");
    let mut encoder = device.create_command_encoder(&Default::default());
    let error = stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [8, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [7, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(error, sdr::Error::InvalidShape { .. }));
}
