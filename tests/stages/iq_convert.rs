//! End-to-end tests for the IQ conversion stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common;
use crate::common::*;
use sdr::{Complex, IqConvert, TypedBufferSlice};

fn round_away(value: f32) -> f32 {
    if value >= 0.0 {
        (value + 0.5).floor()
    } else {
        (value - 0.5).ceil()
    }
}

fn i8_component(value: f32) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    (round_away(value * 128.0).clamp(-128.0, 127.0) as i8) as u8
}

fn i16_component(value: f32, scale: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    (round_away(value * scale).clamp(-32768.0, 32767.0) as i16) as u16
}

#[test]
fn iq_convert_matches_cpu_rounding_and_packing() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let samples = [
        Complex::new(0.0f32, 0.5),
        Complex::new(-1.0, 1.5),
        Complex::new(0.00390625, -0.50390625),
        Complex::new(f32::NAN, f32::INFINITY),
        Complex::new(-0.25, 0.75),
        Complex::new(0.999, -0.999),
    ];
    let mut input_bytes = Vec::new();
    for sample in samples {
        input_bytes.extend_from_slice(&sample.re.to_le_bytes());
        input_bytes.extend_from_slice(&sample.im.to_le_bytes());
    }
    let input = upload(&device, &queue, &input_bytes);
    let samples_count = samples.len() as u64;

    let mut convert_i8 = IqConvert::<i8>::new(&device).unwrap();
    let out = common::storage_buffer(&device, convert_i8.output_size(samples_count), "i8 out");
    let mut encoder = device.create_command_encoder(&Default::default());
    convert_i8
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [samples_count, 1, 1]).unwrap(),
            TypedBufferSlice::new(out.slice(..), [samples_count, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    queue.submit([encoder.finish()]);
    let actual = common::read(&device, &queue, &out);
    let mut expected = [0u8; 12];
    for (index, sample) in samples.iter().enumerate() {
        expected[index * 2] = i8_component(sample.re);
        expected[index * 2 + 1] = i8_component(sample.im);
    }
    assert_eq!(&actual, &expected[..]);

    for scale in [2048.0f32, 512.0] {
        let mut convert_i16 = IqConvert::<i16>::new(&device, scale).unwrap();
        let out =
            common::storage_buffer(&device, convert_i16.output_size(samples_count), "i16 out");
        let mut encoder = device.create_command_encoder(&Default::default());
        convert_i16
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [samples_count, 1, 1]).unwrap(),
                TypedBufferSlice::new(out.slice(..), [samples_count, 1, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        queue.submit([encoder.finish()]);
        let actual = common::read(&device, &queue, &out);
        let mut expected = Vec::new();
        for sample in samples {
            expected.extend_from_slice(&i16_component(sample.re, scale).to_le_bytes());
            expected.extend_from_slice(&i16_component(sample.im, scale).to_le_bytes());
        }
        assert_eq!(&actual, &expected[..], "scale {scale}");
    }
}
