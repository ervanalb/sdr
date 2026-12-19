//! GPU integration tests for the byte copy, IQ conversion, and spectrum edit
//! stages. Skip silently when no wgpu adapter is available.

mod common;

use sdr::{
    ByteCopy, Complex, IqConvert, SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit,
    TypedBufferSlice,
};

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
    let padded = bytes.len().max(4).next_multiple_of(4);
    let buffer = common::storage_buffer(device, padded as u64, "test input");
    let mut content = vec![0u8; padded];
    content[..bytes.len()].copy_from_slice(bytes);
    queue.write_buffer(&buffer, 0, &content);
    buffer
}

#[test]
fn byte_copy_handles_unaligned_slices_and_preserves_neighbors() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let mut copy = ByteCopy::new(&device).unwrap();
    let src_bytes: Vec<u8> = (0..64u8)
        .map(|index| index.wrapping_mul(7).wrapping_add(3))
        .collect();
    let src = upload(&device, &queue, &src_bytes);
    for (src_offset, dst_offset, len) in
        [(2usize, 3usize, 7usize), (0, 2, 2), (6, 0, 11), (0, 0, 12)]
    {
        let dst_bytes = [0xAAu8; 64];
        let dst = upload(&device, &queue, &dst_bytes);
        let mut encoder = device.create_command_encoder(&Default::default());
        copy.encode(
            &device,
            TypedBufferSlice::<u8>::new(
                src.slice(src_offset as u64..(src_offset + len) as u64),
                [len as u64, 1, 1],
            )
            .unwrap(),
            TypedBufferSlice::<u8>::new(
                dst.slice(dst_offset as u64..(dst_offset + len) as u64),
                [len as u64, 1, 1],
            )
            .unwrap(),
            &mut encoder,
        )
        .unwrap();
        queue.submit([encoder.finish()]);
        let actual = common::read(&device, &queue, &dst);
        let mut expected = dst_bytes;
        expected[dst_offset..dst_offset + len]
            .copy_from_slice(&src_bytes[src_offset..src_offset + len]);
        assert_eq!(
            &actual[..64],
            &expected[..],
            "src {src_offset} dst {dst_offset} len {len}"
        );
    }
}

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

fn dense_spectrum(rows: u64, fft_size: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    for row in 0..rows {
        for bin in 0..fft_size {
            let re = (row * fft_size + bin) as f32 + 1.0;
            let im = -((row * fft_size + bin) as f32) - 2.0;
            bytes.extend_from_slice(&re.to_le_bytes());
            bytes.extend_from_slice(&im.to_le_bytes());
        }
    }
    bytes
}

fn decode_spectrum(bytes: &[u8]) -> Vec<Complex<f32>> {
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

#[test]
fn spectrum_region_edit_copies_unselected_cells_and_edits_selected_region() {
    let Some((device, queue)) = common::gpu() else {
        return;
    };
    let fft_size = 8usize;
    let rows = 4u64;
    let input_bytes = dense_spectrum(rows, fft_size as u64);
    let input = upload(&device, &queue, &input_bytes);
    let bytes = input_bytes.len() as u64;

    let config = SpectrumEditConfig {
        fft_size,
        row_start: 1,
        row_end: 3,
        first_bin: 2,
        last_bin: 5,
        kind: SpectrumEditKind::Zero,
        noise_amplitude: 0.0,
        seed: 7,
    };
    let mut edit = SpectrumRegionEdit::new(&device, config).unwrap();
    let out = common::storage_buffer(&device, bytes, "edited");
    let mut encoder = device.create_command_encoder(&Default::default());
    edit.encode(
        &device,
        TypedBufferSlice::new(input.slice(..), [rows, fft_size as u64, 1]).unwrap(),
        TypedBufferSlice::new(out.slice(..), [rows, fft_size as u64, 1]).unwrap(),
        &mut encoder,
    )
    .unwrap();
    queue.submit([encoder.finish()]);

    let original = decode_spectrum(&common::read(&device, &queue, &input));
    let edited = decode_spectrum(&common::read(&device, &queue, &out));
    for row in 0..rows {
        for bin in 0..fft_size as u64 {
            let index = (row * fft_size as u64 + bin) as usize;
            let selected = (1..3).contains(&row) && (2..=5).contains(&bin);
            if selected {
                assert_eq!(edited[index], Complex::new(0.0, 0.0));
            } else {
                assert_eq!(edited[index], original[index], "row {row} bin {bin}");
            }
        }
    }
    assert_eq!(
        common::read(&device, &queue, &input),
        input_bytes,
        "input must not be mutated"
    );

    // Noise keyed by the global row cursor: a fresh stage reproduces the
    // same values, and advancing the cursor changes the noise stream.
    let noise_config = SpectrumEditConfig {
        kind: SpectrumEditKind::Noise,
        noise_amplitude: 0.25,
        seed: 99,
        ..config
    };
    let mut noise = SpectrumRegionEdit::new(&device, noise_config).unwrap();
    let out_a = common::storage_buffer(&device, bytes, "noise a");
    let out_b = common::storage_buffer(&device, bytes, "noise b");
    let out_c = common::storage_buffer(&device, bytes, "noise c");
    for target in [&out_a, &out_c] {
        let mut encoder = device.create_command_encoder(&Default::default());
        noise
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [rows, fft_size as u64, 1]).unwrap(),
                TypedBufferSlice::new(target.slice(..), [rows, fft_size as u64, 1]).unwrap(),
                &mut encoder,
            )
            .unwrap();
        queue.submit([encoder.finish()]);
    }
    let mut fresh = SpectrumRegionEdit::new(&device, noise_config).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    fresh
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [rows, fft_size as u64, 1]).unwrap(),
            TypedBufferSlice::new(out_b.slice(..), [rows, fft_size as u64, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    queue.submit([encoder.finish()]);
    let noise_a = decode_spectrum(&common::read(&device, &queue, &out_a));
    let noise_b = decode_spectrum(&common::read(&device, &queue, &out_b));
    let noise_c = decode_spectrum(&common::read(&device, &queue, &out_c));
    assert_eq!(noise_a, noise_b, "same row base is deterministic");
    let mut any_difference = false;
    for row in 0..rows {
        for bin in 0..fft_size as u64 {
            let index = (row * fft_size as u64 + bin) as usize;
            let selected = (1..3).contains(&row) && (2..=5).contains(&bin);
            if selected {
                assert!(noise_a[index].re.abs() <= 0.25);
                assert!(noise_a[index].im.abs() <= 0.25);
                assert!(noise_a[index] != Complex::new(0.0, 0.0));
                if noise_a[index] != noise_c[index] {
                    any_difference = true;
                }
            } else {
                assert_eq!(noise_a[index], original[index]);
            }
        }
    }
    assert!(any_difference, "row_base must change the noise stream");
}
