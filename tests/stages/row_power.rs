//! End-to-end tests for the row power sum stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{Complex, Error, RowPowerSum, TypedBufferSlice};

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
