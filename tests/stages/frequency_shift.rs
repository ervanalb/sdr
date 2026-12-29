//! Frequency-shift stage tests against a host complex-exponential reference.

use crate::common::*;
use sdr::{Complex, FrequencyShift, TypedBufferSlice};

fn reference_shift(samples: &[Complex<f32>], omega: f64, start_index: usize) -> Vec<Complex<f32>> {
    samples
        .iter()
        .enumerate()
        .map(|(offset, sample)| {
            let n = (start_index + offset) as f64;
            let phase = omega * n;
            let osc = Complex::new(phase.cos() as f32, phase.sin() as f32);
            *sample * osc
        })
        .collect()
}

#[test]
fn frequency_shift_matches_reference_and_streams_phase() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let omega = 0.037_f64;
    let total = 300usize;
    let samples: Vec<Complex<f32>> = (0..total)
        .map(|i| Complex::new((i as f32 * 0.11).sin(), (i as f32 * 0.07).cos()))
        .collect();
    let input = upload(&device, &queue, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, (total * 8) as u64, "shifted");
    let mut shift = FrequencyShift::new(&device, omega).unwrap();
    let parts = [128usize, 64, 108];
    let mut offset = 0usize;
    for part in parts {
        let mut encoder = device.create_command_encoder(&Default::default());
        shift
            .encode(
                &device,
                TypedBufferSlice::new(
                    input.slice((offset * 8) as u64..((offset + part) * 8) as u64),
                    [part as u64, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    output.slice((offset * 8) as u64..((offset + part) * 8) as u64),
                    [part as u64, 1, 1],
                )
                .unwrap(),
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);
        offset += part;
    }
    let raw = read(&device, &queue, &output);
    let actual: Vec<Complex<f32>> = bytemuck::cast_slice(&raw).to_vec();
    let expected = reference_shift(&samples, omega, 0);
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f32, f32::max);
    assert!(worst < 2e-4, "max error {worst:e}");
}
