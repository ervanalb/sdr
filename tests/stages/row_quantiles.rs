//! End-to-end tests for the row quantile stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{Error, RowQuantiles, TypedBufferSlice};

fn run_quantiles(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: usize,
    width: usize,
    low: f32,
    high: f32,
    db_floor: f32,
    db_ceiling: f32,
    input_data: &[f32],
) -> Vec<[f32; 2]> {
    assert_eq!(input_data.len(), rows * width);
    let mut quantiles =
        RowQuantiles::new(device, low, high, db_floor, db_ceiling).expect("RowQuantiles::new");
    let input = storage_buffer(device, (rows * width * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(input_data));
    let output = storage_buffer(device, (rows * 2 * 4) as u64, "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("row quantiles"),
    });
    quantiles
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, width as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(output.slice(..), [rows as u64, 2, 1]).expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);
    let bytes = read(device, queue, &output);
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            [
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            ]
        })
        .collect()
}

fn reference_quantiles(row: &[f32], low: f64, high: f64, db_floor: f64) -> (f64, f64) {
    let mut db: Vec<f64> = row
        .iter()
        .map(|&power| 10.0 * (power.max(1e-30) as f64).log10().max(db_floor))
        .collect();
    db.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let index = |quantile: f64| {
        ((quantile * db.len() as f64).ceil() as usize)
            .saturating_sub(1)
            .min(db.len() - 1)
    };
    (db[index(low)], db[index(high)])
}

#[test]
fn row_quantiles_track_reference_levels() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let db_floor = -140.0f32;
    let db_ceiling = 0.0f32;
    let bin_width = (db_ceiling - db_floor) / 64.0;
    for (rows, width) in [(1usize, 1usize), (3, 63), (4, 64), (2, 65), (5, 1000)] {
        // Powers spanning -120..0 dBFS with a deterministic ramp.
        let data: Vec<f32> = (0..rows * width)
            .map(|index| {
                let t = (index % width) as f32 / width.max(1) as f32;
                10f32.powf(-12.0 + 12.0 * t)
            })
            .collect();
        let actual = run_quantiles(
            &device, &queue, rows, width, 0.1, 0.999, db_floor, db_ceiling, &data,
        );
        assert_eq!(actual.len(), rows);
        for row in 0..rows {
            let reference = reference_quantiles(
                &data[row * width..(row + 1) * width],
                0.1,
                0.999,
                db_floor as f64,
            );
            let (low, high) = (actual[row][0] as f64, actual[row][1] as f64);
            assert!(
                (low - reference.0).abs() <= 2.0 * bin_width as f64,
                "row {row}: low {low} vs {}",
                reference.0
            );
            assert!(
                (high - reference.1).abs() <= 2.0 * bin_width as f64,
                "row {row}: high {high} vs {}",
                reference.1
            );
            assert!(low <= high, "row {row}: low {low} > high {high}");
        }
    }
}

#[test]
fn row_quantiles_validate_shapes_and_parameters() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    assert!(RowQuantiles::new(&device, -0.1, 0.9, -140.0, 0.0).is_err());
    assert!(RowQuantiles::new(&device, 0.9, 0.1, -140.0, 0.0).is_err());
    assert!(RowQuantiles::new(&device, 0.1, 0.9, 0.0, -140.0).is_err());

    let mut quantiles = RowQuantiles::new(&device, 0.1, 0.999, -140.0, 0.0).unwrap();
    let input = storage_buffer(&device, 8 * 8 * 4, "input");
    let output = storage_buffer(&device, 8 * 2 * 4, "output");

    let mut encode = |input: TypedBufferSlice<'_, f32>, output: TypedBufferSlice<'_, f32>| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("row quantiles validation"),
        });
        quantiles.encode(&device, input, output, &mut encoder)
    };

    let err = encode(
        TypedBufferSlice::new(input.slice(..), [4, 8, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), [4, 0, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [4, 2, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );
}
