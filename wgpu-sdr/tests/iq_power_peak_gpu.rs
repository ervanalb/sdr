//! End-to-end tests for the complex-sample power peak processor.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, IqPowerPeak, TypedBufferSlice, TypedElement};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn reference_peak(stream: &[(f64, f64)], row: usize, set_size: usize, rank: usize) -> f64 {
    let mut power: Vec<f64> = stream[row * set_size..(row + 1) * set_size]
        .iter()
        .map(|&(re, im)| re * re + im * im)
        .collect();
    power.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let selected = power[rank - 1].max(1e-30);
    10.0 * selected.log10()
}

fn run<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut IqPowerPeak<T>,
    rows: usize,
    set_size: usize,
    samples: &[u8],
) -> Vec<f32>
where
    Complex<T>: TypedElement,
{
    let input = storage_buffer(device, samples.len() as u64, "input");
    queue.write_buffer(&input, 0, samples);
    let output = storage_buffer(device, processor.output_size(rows as u64), "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iq power peak"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, set_size as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(output.slice(..), [rows as u64, 1, 1]).expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

fn run_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: usize,
    set_size: usize,
    rank: usize,
    samples: &[f32],
) -> Vec<f32> {
    assert_eq!(samples.len(), rows * set_size * 2);
    let mut processor = IqPowerPeak::<f32>::new(device, set_size, rank).expect("processor");
    run(
        device,
        queue,
        &mut processor,
        rows,
        set_size,
        bytemuck::cast_slice(samples),
    )
}

#[test]
fn iq_power_peak_matches_reference_for_f32() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for (rows, set_size, rank) in [
        (1usize, 1024usize, 2usize),
        (2, 64, 1),
        (3, 7, 5),
        (2, 33, 3),
        (1, 1024, 8),
    ] {
        let samples = f32_samples(rows * set_size * 2);
        let stream = stream_f32(&samples);
        let actual = run_f32(&device, &queue, rows, set_size, rank, &samples);
        assert_eq!(actual.len(), rows);
        for row in 0..rows {
            let expected = reference_peak(&stream, row, set_size, rank);
            let got = f64::from(actual[row]);
            assert!(
                (got - expected).abs() < 1e-4,
                "rows {rows}, set_size {set_size}, rank {rank}, row {row}: {got} != {expected}"
            );
        }
    }
}

#[test]
fn iq_power_peak_matches_reference_for_i8() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let rows = 2usize;
    let set_size = 512usize;
    let rank = 2usize;
    let samples = i8_samples(rows * set_size * 2);
    let stream = stream_i8(&samples);
    let mut processor = IqPowerPeak::<i8>::new(&device, set_size, rank).expect("processor");
    let input = storage_buffer(&device, (rows * set_size * 2) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, processor.output_size(rows as u64), "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iq power peak i8"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, set_size as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(output.slice(..), [rows as u64, 1, 1]).expect("output shape"),
            &mut encoder,
        )
        .expect("encode");
    submit(&device, &queue, encoder);
    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    for row in 0..rows {
        let expected = reference_peak(&stream, row, set_size, rank);
        let got = f64::from(actual[row]);
        assert!(
            (got - expected).abs() < 1e-4,
            "row {row}: {got} != {expected}"
        );
    }
}

#[test]
fn iq_power_peak_matches_f32_for_i16_full_scale() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for full_scale in [32768.0f32, 2048.0] {
        for (rows, set_size, rank) in [
            (1usize, 1024usize, 2usize),
            (2, 64, 1),
            (3, 7, 5),
            (2, 33, 3),
        ] {
            let samples = i16_samples(rows * set_size * 2);
            let normalized = normalized_f32(&samples, full_scale);

            let mut i16_processor =
                IqPowerPeak::<i16>::new(&device, set_size, rank, full_scale).expect("processor");
            let actual = run(
                &device,
                &queue,
                &mut i16_processor,
                rows,
                set_size,
                bytemuck::cast_slice(&samples),
            );

            let mut f32_processor =
                IqPowerPeak::<f32>::new(&device, set_size, rank).expect("processor");
            let expected = run(
                &device,
                &queue,
                &mut f32_processor,
                rows,
                set_size,
                bytemuck::cast_slice(&normalized),
            );

            assert_eq!(actual.len(), rows);
            assert_eq!(expected.len(), rows);
            let stream = stream_i16(&samples, full_scale);
            for row in 0..rows {
                assert!(
                    (actual[row] - expected[row]).abs() <= 1e-4,
                    "full_scale {full_scale}, rows {rows}, set_size {set_size}, rank {rank}, \
                     row {row}: {} vs f32 {}",
                    actual[row],
                    expected[row]
                );
                let reference = reference_peak(&stream, row, set_size, rank);
                let got = f64::from(actual[row]);
                assert!(
                    (got - reference).abs() < 1e-4,
                    "full_scale {full_scale}, row {row}: {got} != {reference}"
                );
            }
        }
    }
}

#[test]
fn iq_power_peak_validates_parameters_and_shapes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    assert!(IqPowerPeak::<f32>::new(&device, 0, 1).is_err());
    assert!(IqPowerPeak::<f32>::new(&device, 1024, 0).is_err());
    assert!(IqPowerPeak::<f32>::new(&device, 1024, 9).is_err());
    assert!(IqPowerPeak::<f32>::new(&device, 3, 4).is_err());
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let error = IqPowerPeak::<i16>::new(&device, 1024, 2, bad).unwrap_err();
        assert!(
            matches!(
                error,
                Error::InvalidParameter {
                    name: "full_scale",
                    ..
                }
            ),
            "unexpected error for full_scale {bad}: {error}"
        );
    }
    assert!(IqPowerPeak::<i16>::new(&device, 1024, 2, 32768.0).is_ok());

    let mut processor = IqPowerPeak::<f32>::new(&device, 16, 2).unwrap();
    assert_eq!(processor.set_size(), 16);
    assert_eq!(processor.rank(), 2);
    assert_eq!(processor.output_size(3), 3 * 4);
    let input = storage_buffer(&device, 16 * 8, "input");
    let output = storage_buffer(&device, 4 * 4, "output");

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, f32>| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iq power peak validation"),
        });
        processor.encode(&device, input, output, &mut encoder)
    };

    // Input width must equal the configured set size.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [1, 8, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [1, 1, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    // Output holds exactly one value per row.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [1, 16, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [1, 2, 1]).unwrap(),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    // The i8 processor needs a whole number of 32-bit words.
    let mut i8_processor = IqPowerPeak::<i8>::new(&device, 3, 1).unwrap();
    let i8_input = storage_buffer(&device, 8, "i8 input");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iq power peak i8 validation"),
    });
    let err = i8_processor
        .encode(
            &device,
            TypedBufferSlice::new(i8_input.slice(..), [1, 3, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [1, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );
}
