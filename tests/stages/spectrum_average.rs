//! End-to-end tests for the spectrum averaging stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{Error, SpectrumAverager, TypedBufferSlice};

fn run_averager(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    group_size: usize,
    rows: usize,
    width: usize,
    input_data: &[f32],
) -> Vec<f32> {
    assert_eq!(input_data.len(), rows * width);
    let mut averager = SpectrumAverager::new(device, group_size).expect("SpectrumAverager::new");
    let input = storage_buffer(device, (rows * width * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(input_data));
    let groups = rows / group_size;
    let output = storage_buffer(device, (groups * width * 4) as u64, "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("spectrum average"),
    });
    averager
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, width as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(output.slice(..), [groups as u64, width as u64, 1])
                .expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

#[test]
fn spectrum_averager_matches_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for (group_size, rows, width) in [(1usize, 4usize, 1usize), (2, 8, 7), (3, 9, 64), (7, 14, 33)]
    {
        let data = f32_samples(rows * width);
        let actual = run_averager(&device, &queue, group_size, rows, width, &data);
        let groups = rows / group_size;
        assert_eq!(actual.len(), groups * width);
        for group in 0..groups {
            for column in 0..width {
                let mut sum = 0.0f64;
                for offset in 0..group_size {
                    let row = group * group_size + offset;
                    sum += data[row * width + column] as f64;
                }
                let reference = sum / group_size as f64;
                let got = actual[group * width + column] as f64;
                assert!(
                    (got - reference).abs() < 1e-5,
                    "group {group}, column {column}: {got} != {reference}"
                );
            }
        }
    }
}

#[test]
fn spectrum_averager_validates_shapes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut averager = SpectrumAverager::new(&device, 4).unwrap();
    let input = storage_buffer(&device, 8 * 8 * 4, "input");
    let output = storage_buffer(&device, 8 * 8 * 4, "output");

    let mut encode = |input: TypedBufferSlice<'_, f32>, output: TypedBufferSlice<'_, f32>| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spectrum averager validation"),
        });
        averager.encode(&device, input, output, &mut encoder)
    };

    // Rows must divide evenly into groups.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [6, 8, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [1, 8, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    // Output must hold exactly one row per group.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [8, 8, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [3, 8, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    // A zero-width block is rejected.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [8, 0, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [2, 0, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );
}
