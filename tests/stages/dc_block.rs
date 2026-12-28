//! GPU integration tests for the receive DC blocker stage. Skip silently when
//! no wgpu adapter is available.

use crate::common;
use sdr::{Complex, DcBlocker, TypedBufferSlice};

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let padded = bytes.len().max(4).next_multiple_of(4);
    let buffer = common::storage_buffer(device, padded as u64, "dc block input");
    let mut content = vec![0u8; padded];
    content[..bytes.len()].copy_from_slice(bytes);
    queue.write_buffer(&buffer, 0, &content);
    buffer
}

fn f32_bytes(input: &[Complex<f32>]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(input.len() * 8);
    for sample in input {
        bytes.extend_from_slice(&sample.re.to_le_bytes());
        bytes.extend_from_slice(&sample.im.to_le_bytes());
    }
    bytes
}

fn decode_f32(bytes: &[u8]) -> Vec<Complex<f32>> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            Complex::new(
                f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
            )
        })
        .collect()
}

fn reference_f32(input: &[Complex<f32>], time_constant_samples: f32) -> Vec<Complex<f32>> {
    let alpha = (1.0 - (-1.0 / f64::from(time_constant_samples)).exp()) as f32;
    let mut dc = [0.0f32; 2];
    let mut comp = [0.0f32; 2];
    input
        .iter()
        .map(|sample| {
            for (component, value) in [sample.re, sample.im].into_iter().enumerate() {
                let delta = alpha * (value - dc[component]) - comp[component];
                let sum = dc[component] + delta;
                comp[component] = (sum - dc[component]) - delta;
                dc[component] = sum;
            }
            Complex::new(sample.re - dc[0], sample.im - dc[1])
        })
        .collect()
}

fn encode_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stage: &mut DcBlocker<f32>,
    input: &[Complex<f32>],
    output: &wgpu::Buffer,
) {
    let input = upload(device, queue, &f32_bytes(input));
    let len = output_len(output);
    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [len, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(device, queue, encoder);
}

fn output_len(buffer: &wgpu::Buffer) -> u64 {
    buffer.size() / 8
}

#[test]
fn dc_block_f32_matches_reference_and_continues_across_calls() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let time_constant = 40.0f32;
    let input: Vec<Complex<f32>> = (0..512)
        .map(|index| {
            let phase = index as f32 * 0.05;
            Complex::new(0.3 + 0.1 * phase.cos(), -0.2 + 0.1 * phase.sin())
        })
        .collect();
    let input_bytes = f32_bytes(&input);

    let input_buffer = upload(&device, &queue, &input_bytes);
    let mut single = DcBlocker::<f32>::new(&device, time_constant).unwrap();
    let full_out = common::storage_buffer(&device, single.output_size(512), "full output");
    let mut encoder = device.create_command_encoder(&Default::default());
    single
        .encode(
            &device,
            TypedBufferSlice::new(input_buffer.slice(..), [512, 1, 1]).unwrap(),
            TypedBufferSlice::new(full_out.slice(..), [512, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);

    let actual = decode_f32(&common::read(&device, &queue, &full_out));
    let expected = reference_f32(&input, time_constant);
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(got, want)| (got.re - want.re).abs().max((got.im - want.im).abs()))
        .fold(0.0f32, f32::max);
    assert!(
        worst < 1e-5,
        "f32 DC blocker diverged from reference: {worst:e}"
    );
    assert_eq!(
        common::read(&device, &queue, &input_buffer),
        input_bytes,
        "input must not be mutated"
    );

    // Splitting the stream across two calls continues the leaky state and the
    // dither sequence identically to one call.
    let mut split = DcBlocker::<f32>::new(&device, time_constant).unwrap();
    let first_out = common::storage_buffer(&device, split.output_size(256), "first output");
    let second_out = common::storage_buffer(&device, split.output_size(256), "second output");
    encode_f32(&device, &queue, &mut split, &input[..256], &first_out);
    encode_f32(&device, &queue, &mut split, &input[256..], &second_out);
    let mut joined = decode_f32(&common::read(&device, &queue, &first_out));
    joined.extend(decode_f32(&common::read(&device, &queue, &second_out)));
    assert_eq!(joined, actual, "split calls must match a single call");

    // Resetting restores the initial zero DC estimate.
    let reset_out = common::storage_buffer(&device, split.output_size(512), "reset output");
    let mut encoder = device.create_command_encoder(&Default::default());
    split.reset_state(&mut encoder);
    let reset_input = upload(&device, &queue, &input_bytes);
    split
        .encode(
            &device,
            TypedBufferSlice::new(reset_input.slice(..), [512, 1, 1]).unwrap(),
            TypedBufferSlice::new(reset_out.slice(..), [512, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    assert_eq!(
        decode_f32(&common::read(&device, &queue, &reset_out)),
        actual,
        "reset_state must replay the initial response"
    );
}

fn expected_integer_stream_mean() -> f64 {
    let time_constant = 100_000.0f64;
    let alpha = 1.0 - (-1.0 / time_constant).exp();
    (1..=200)
        .map(|n| 100.0 * (1.0 - alpha).powi(n))
        .sum::<f64>()
        / 200.0
}

fn check_integer_output(single: &[i32], split: &[i32]) {
    assert_eq!(single.len(), 200);
    assert_eq!(single, split, "split calls must match a single call");
    assert!(
        single.iter().all(|value| *value == 99 || *value == 100),
        "unexpected dithered values: {single:?}"
    );
    assert!(
        single.contains(&99) && single.contains(&100),
        "dither must randomize fractional rounding: {single:?}"
    );
    let mean = single.iter().sum::<i32>() as f64 / single.len() as f64;
    let expected = expected_integer_stream_mean();
    assert!(
        (mean - expected).abs() < 0.08,
        "dithered mean {mean} is not near {expected}"
    );
}

#[test]
fn dc_block_i16_dithers_fractional_rounding() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let time_constant = 100_000.0f32;
    let len = 200usize;
    let mut input_bytes = Vec::with_capacity(len * 4);
    for _ in 0..len {
        input_bytes.extend_from_slice(&100i16.to_le_bytes());
        input_bytes.extend_from_slice(&100i16.to_le_bytes());
    }
    for full_scale in [32768.0f32, 2048.0] {
        let input = upload(&device, &queue, &input_bytes);
        let mut stage = DcBlocker::<i16>::new(&device, time_constant, full_scale).unwrap();
        let single_out =
            common::storage_buffer(&device, stage.output_size(len as u64), "i16 single");
        let mut encoder = device.create_command_encoder(&Default::default());
        stage
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [len as u64, 1, 1]).unwrap(),
                TypedBufferSlice::new(single_out.slice(..), [len as u64, 1, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        common::submit(&device, &queue, encoder);
        let single: Vec<i32> = common::read(&device, &queue, &single_out)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i16::from_le_bytes(chunk[0..2].try_into().unwrap()) as i32)
            .collect();
        assert_eq!(
            common::read(&device, &queue, &input),
            input_bytes,
            "input must not be mutated"
        );

        let mut split = DcBlocker::<i16>::new(&device, time_constant, full_scale).unwrap();
        let first_in = upload(&device, &queue, &input_bytes[..100 * 4]);
        let second_in = upload(&device, &queue, &input_bytes[100 * 4..]);
        let first_out = common::storage_buffer(&device, split.output_size(100), "i16 first");
        let second_out = common::storage_buffer(&device, split.output_size(100), "i16 second");
        for (input, output) in [(&first_in, &first_out), (&second_in, &second_out)] {
            let mut encoder = device.create_command_encoder(&Default::default());
            split
                .encode(
                    &device,
                    TypedBufferSlice::new(input.slice(..), [100, 1, 1]).unwrap(),
                    TypedBufferSlice::new(output.slice(..), [100, 1, 1]).unwrap(),
                    &mut encoder,
                )
                .unwrap();
            common::submit(&device, &queue, encoder);
        }
        let mut joined: Vec<i32> = common::read(&device, &queue, &first_out)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i16::from_le_bytes(chunk[0..2].try_into().unwrap()) as i32)
            .collect();
        joined.extend(
            common::read(&device, &queue, &second_out)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| i16::from_le_bytes(chunk[0..2].try_into().unwrap()) as i32),
        );
        check_integer_output(&single, &joined);
    }
}

#[test]
fn dc_block_i8_dithers_fractional_rounding() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let time_constant = 100_000.0f32;
    let len = 200usize;
    let input_bytes: Vec<u8> = vec![100u8; len * 2];
    let input = upload(&device, &queue, &input_bytes);
    let mut stage = DcBlocker::<i8>::new(&device, time_constant).unwrap();
    let single_out = common::storage_buffer(&device, stage.output_size(len as u64), "i8 single");
    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [len as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(single_out.slice(..), [len as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    let single: Vec<i32> = common::read(&device, &queue, &single_out)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| chunk[0] as i8 as i32)
        .collect();
    assert_eq!(
        common::read(&device, &queue, &input),
        input_bytes,
        "input must not be mutated"
    );

    let mut split = DcBlocker::<i8>::new(&device, time_constant).unwrap();
    let first_in = upload(&device, &queue, &input_bytes[..100 * 2]);
    let second_in = upload(&device, &queue, &input_bytes[100 * 2..]);
    let first_out = common::storage_buffer(&device, split.output_size(100), "i8 first");
    let second_out = common::storage_buffer(&device, split.output_size(100), "i8 second");
    for (input, output) in [(&first_in, &first_out), (&second_in, &second_out)] {
        let mut encoder = device.create_command_encoder(&Default::default());
        split
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [100, 1, 1]).unwrap(),
                TypedBufferSlice::new(output.slice(..), [100, 1, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        common::submit(&device, &queue, encoder);
    }
    let mut joined: Vec<i32> = common::read(&device, &queue, &first_out)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| chunk[0] as i8 as i32)
        .collect();
    joined.extend(
        common::read(&device, &queue, &second_out)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| chunk[0] as i8 as i32),
    );
    check_integer_output(&single, &joined);
}

#[test]
fn dc_block_i8_handles_odd_sample_count_and_zeroes_padding() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let len = 3usize;
    let input_bytes = vec![100u8; len * 2];
    let input = upload(&device, &queue, &input_bytes);
    let mut stage = DcBlocker::<i8>::new(&device, 100_000.0).unwrap();
    assert_eq!(stage.output_size(len as u64), 8);
    let output = common::storage_buffer(&device, 8, "i8 odd");
    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [len as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [len as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    let bytes = common::read(&device, &queue, &output);
    assert_eq!(&bytes[6..8], &[0, 0], "trailing padding bytes must be zero");
    let samples: Vec<i32> = bytes[..6]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| chunk[0] as i8 as i32)
        .collect();
    assert!(
        samples.iter().all(|value| *value == 99 || *value == 100),
        "unexpected dithered values: {samples:?}"
    );
}

#[test]
fn dc_block_removes_constant_complex_offset_for_all_formats() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let time_constant = 20.0f32;
    let len = 400usize;

    // f32: normalized offset (0.3, -0.2).
    let f32_input = vec![Complex::new(0.3f32, -0.2f32); len];
    let f32_in = upload(&device, &queue, &f32_bytes(&f32_input));
    let mut f32_stage = DcBlocker::<f32>::new(&device, time_constant).unwrap();
    let f32_out = common::storage_buffer(&device, f32_stage.output_size(len as u64), "f32 dc");
    let mut encoder = device.create_command_encoder(&Default::default());
    f32_stage
        .encode(
            &device,
            TypedBufferSlice::new(f32_in.slice(..), [len as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(f32_out.slice(..), [len as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    let blocked = decode_f32(&common::read(&device, &queue, &f32_out));
    let worst = blocked[len - 50..]
        .iter()
        .map(|sample| sample.re.abs().max(sample.im.abs()))
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "f32 residual DC: {worst:e}");

    // i16: raw offset (-1000, 2000), normalized by full_scale.
    let mut i16_bytes = Vec::with_capacity(len * 4);
    for _ in 0..len {
        i16_bytes.extend_from_slice(&(-1000i16).to_le_bytes());
        i16_bytes.extend_from_slice(&2000i16.to_le_bytes());
    }
    let i16_in = upload(&device, &queue, &i16_bytes);
    let mut i16_stage = DcBlocker::<i16>::new(&device, time_constant, 32768.0).unwrap();
    let i16_out = common::storage_buffer(&device, i16_stage.output_size(len as u64), "i16 dc");
    let mut encoder = device.create_command_encoder(&Default::default());
    i16_stage
        .encode(
            &device,
            TypedBufferSlice::new(i16_in.slice(..), [len as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(i16_out.slice(..), [len as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    let i16_values = common::read(&device, &queue, &i16_out);
    let mut i16_worst = 0i32;
    for chunk in i16_values.as_chunks::<4>().0.iter().skip(len - 50) {
        let re = i16::from_le_bytes(chunk[0..2].try_into().unwrap()) as i32;
        let im = i16::from_le_bytes(chunk[2..4].try_into().unwrap()) as i32;
        i16_worst = i16_worst.max(re.abs().max(im.abs()));
    }
    assert!(i16_worst <= 1, "i16 residual DC: {i16_worst}");

    // i8: raw offset (-50, 40).
    let mut i8_bytes = Vec::with_capacity(len * 2);
    for _ in 0..len {
        i8_bytes.push(-50i8 as u8);
        i8_bytes.push(40i8 as u8);
    }
    let i8_in = upload(&device, &queue, &i8_bytes);
    let mut i8_stage = DcBlocker::<i8>::new(&device, time_constant).unwrap();
    let i8_out = common::storage_buffer(&device, i8_stage.output_size(len as u64), "i8 dc");
    let mut encoder = device.create_command_encoder(&Default::default());
    i8_stage
        .encode(
            &device,
            TypedBufferSlice::new(i8_in.slice(..), [len as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(i8_out.slice(..), [len as u64, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    common::submit(&device, &queue, encoder);
    let i8_values = common::read(&device, &queue, &i8_out);
    let mut i8_worst = 0i32;
    for chunk in i8_values.as_chunks::<2>().0.iter().skip(len - 50) {
        let re = chunk[0] as i8 as i32;
        let im = chunk[1] as i8 as i32;
        i8_worst = i8_worst.max(re.abs().max(im.abs()));
    }
    assert!(i8_worst <= 1, "i8 residual DC: {i8_worst}");
}
