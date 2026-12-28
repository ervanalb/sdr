//! End-to-end tests for the real STFT stage against a CPU reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::{RealStft, TypedBufferSlice};

pub(super) fn run_real_stft(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: usize,
    chunks: usize,
    samples: &[f32],
) -> Vec<f32> {
    assert_eq!(samples.len(), chunks * chunk);
    let mut stft = RealStft::new(device, chunk).expect("RealStft::new");
    let input = storage_buffer(device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft"),
    });
    stft.encode(
        device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
            .expect("input shape"),
        TypedBufferSlice::new(
            output.slice(..),
            [2 * chunks as u64, (chunk / 2 + 1) as u64, 1],
        )
        .expect("output shape"),
        scratch.slice(..),
        &mut encoder,
    )
    .expect("encode");
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

/// Compare the natural-order one-sided output with the DC-centered full
/// reference produced by [`reference_stft`].
fn assert_matches_stft(actual: &[f32], reference: &[(f64, f64)], chunk: usize, chunks: usize) {
    let half = chunk / 2;
    let bins = half + 1;
    let frames = chunks * 2;
    assert_eq!(actual.len(), frames * bins * 2);
    assert_eq!(reference.len(), frames * chunk);

    let mut worst = 0.0f64;
    let mut worst_at = (0, 0);
    for frame in 0..frames {
        for k in 0..bins {
            // The reference is DC-centered: natural bin k lives at (k + half)
            // modulo chunk.
            let natural = (k + half) % chunk;
            let expected = reference[frame * chunk + natural];
            let index = (frame * bins + k) * 2;
            let error = (actual[index] as f64 - expected.0)
                .abs()
                .max((actual[index + 1] as f64 - expected.1).abs());
            if error > worst {
                worst = error;
                worst_at = (frame, k);
            }
        }
    }
    assert!(
        worst < 1e-4,
        "chunk {chunk}, {chunks} chunks: max error {worst:e} at frame {}, bin {}",
        worst_at.0,
        worst_at.1
    );
}

fn real_stream(samples: &[f32]) -> Vec<(f64, f64)> {
    samples.iter().map(|&x| (x as f64, 0.0)).collect()
}

#[test]
fn real_stft_matches_complex_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [4usize, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            let samples = f32_samples(chunks * chunk);
            let actual = run_real_stft(&device, &queue, chunk, chunks, &samples);
            let reference = reference_stft(&real_stream(&samples), chunk);
            assert_matches_stft(&actual, &reference, chunk, chunks);
        }
    }
}

#[test]
fn real_stft_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize;
    let samples = f32_samples(chunks * chunk);
    let stream = real_stream(&samples);

    let mut stft = RealStft::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let bins = (chunk / 2 + 1) as u64;
    let output1 = storage_buffer(&device, stft.output_size(split as u64), "output1");
    let output2 = storage_buffer(
        &device,
        stft.output_size((chunks - split) as u64),
        "output2",
    );
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft part 1"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(
            input.slice(0..split as u64 * chunk as u64 * 4),
            [split as u64, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output1.slice(..), [2 * split as u64, bins, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let remaining = (chunks - split) as u64;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft part 2"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(
            input.slice(split as u64 * chunk as u64 * 4..),
            [remaining, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output2.slice(..), [2 * remaining, bins, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&read(
        &device, &queue, &output2,
    )));
    let reference = reference_stft(&stream, chunk);
    assert_matches_stft(&actual, &reference, chunk, chunks);
}

#[test]
fn real_stft_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk);
    let stream = real_stream(&samples);
    let bins = (chunk / 2 + 1) as u64;

    let mut stft = RealStft::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64), "scratch");

    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("real stft reset"),
        });
        if reset {
            stft.reset_state(&mut encoder);
        }
        stft.encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, bins, 1]).unwrap(),
            scratch.slice(..),
            &mut encoder,
        )
        .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    let reference = reference_stft(&stream, chunk);
    assert_matches_stft(&actual, &reference, chunk, chunks);
}
