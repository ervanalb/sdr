//! End-to-end tests for the spectrum region edit stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common;
use crate::common::*;
use sdr::{Complex, SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit, TypedBufferSlice};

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

fn hash_u32(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    value
}

fn unit_signed(key: u32) -> f32 {
    ((hash_u32(key) >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
}

/// CPU reference for the stage's deterministic region noise.
fn reference_noise(global_row: u64, bin: u64, seed: u32, amplitude: f32) -> Complex<f32> {
    let key = seed
        ^ (global_row as u32).wrapping_mul(0x9e37_79b9)
        ^ (bin as u32).wrapping_mul(0x85eb_ca77);
    Complex::new(
        unit_signed(key) * amplitude,
        unit_signed(key ^ 0x68e3_1da4) * amplitude,
    )
}

fn assert_noise_close(actual: Complex<f32>, expected: Complex<f32>, what: &str) {
    assert!(
        (actual.re - expected.re).abs() <= 1e-6 && (actual.im - expected.im).abs() <= 1e-6,
        "{what}: {actual:?} != {expected:?}"
    );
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
    let reference_at = |row_base: u64, row: u64, bin: u64, original: Complex<f32>| {
        let global_row = row_base + row;
        let selected = (1..3).contains(&global_row) && (2..=5).contains(&bin);
        if selected {
            reference_noise(
                global_row,
                bin,
                noise_config.seed,
                noise_config.noise_amplitude,
            )
        } else {
            original
        }
    };
    let mut any_difference = false;
    for row in 0..rows {
        for bin in 0..fft_size as u64 {
            let index = (row * fft_size as u64 + bin) as usize;
            let expected_a = reference_at(0, row, bin, original[index]);
            let expected_c = reference_at(rows, row, bin, original[index]);
            assert_noise_close(noise_a[index], expected_a, &format!("row {row} bin {bin}"));
            assert_noise_close(
                noise_b[index],
                expected_a,
                &format!("fresh row {row} bin {bin}"),
            );
            assert_noise_close(
                noise_c[index],
                expected_c,
                &format!("advanced row {} bin {bin}", row + rows),
            );
            if (1..3).contains(&row) && (2..=5).contains(&bin) {
                assert!(noise_a[index].re.abs() <= 0.25);
                assert!(noise_a[index].im.abs() <= 0.25);
                assert!(noise_a[index] != Complex::new(0.0, 0.0));
                if noise_a[index] != noise_c[index] {
                    any_difference = true;
                }
            }
        }
    }
    assert!(any_difference, "row_base must change the noise stream");
}
