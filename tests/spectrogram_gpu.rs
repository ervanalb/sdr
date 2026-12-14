//! End-to-end fixed-point spectrogram tests on a real (or software) wgpu
//! adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, Spectrogram, TypedBufferSlice, TypedElement};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn f32_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize) {
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);
    let mut processor = Spectrogram::<f32>::new(device, chunk).expect("new");
    check_spectrogram(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

fn i8_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize) {
    let samples = i8_samples(chunks * chunk * 2);
    let stream = stream_i8(&samples);
    let mut processor = Spectrogram::<i8>::new(device, chunk).expect("new");
    check_spectrogram(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

#[test]
fn spectrogram_complex_f32_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            f32_case(&device, &queue, chunk, chunks);
        }
    }
}

#[test]
fn spectrogram_complex_i8_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            i8_case(&device, &queue, chunk, chunks);
        }
    }
}

fn read_levels(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u16> {
    read(device, queue, buffer)
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

#[test]
fn spectrogram_uses_and_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize; // keeps the second slice 256-byte aligned

    let f32_samples = f32_samples(chunks * chunk * 2);
    let f32_stream = stream_f32(&f32_samples);
    let mut f32_processor = Spectrogram::<f32>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut f32_processor,
        bytemuck::cast_slice(&f32_samples).to_vec(),
        &f32_stream,
        (chunk, chunks, split),
    );

    let i8_samples = i8_samples(chunks * chunk * 2);
    let i8_stream = stream_i8(&i8_samples);
    let mut i8_processor = Spectrogram::<i8>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut i8_processor,
        bytemuck::cast_slice(&i8_samples).to_vec(),
        &i8_stream,
        (chunk, chunks, split),
    );
}

fn state_continuation<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut Spectrogram<T>,
    all_bytes: Vec<u8>,
    stream: &[(f64, f64)],
    dims: (usize, usize, usize),
) where
    Complex<T>: TypedElement,
{
    let (chunk, chunks, split) = dims;
    let chunk_bytes = processor.chunk_bytes();
    let input = storage_buffer(device, all_bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &all_bytes);

    let mut part = |start: usize, count: usize| {
        let output = storage_buffer(device, processor.output_size(count as u64), "part output");
        let scratch =
            spectrogram_scratch(device, processor.scratch_size(count as u64), "part scratch");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spectrogram part"),
        });
        processor
            .encode(
                device,
                TypedBufferSlice::new(
                    input.slice(start as u64 * chunk_bytes..),
                    [count as u64, chunk as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::<u16>::new(output.slice(..), [2 * count as u64, chunk as u64, 1])
                    .unwrap(),
                [scratch[0].slice(..), scratch[1].slice(..)],
                &mut encoder,
            )
            .unwrap();
        submit(device, queue, encoder);
        read_levels(device, queue, &output)
    };

    let mut actual = part(0, split);
    actual.extend(part(split, chunks - split));

    let reference = reference_spectrogram(stream, chunk);
    assert_eq!(actual.len(), reference.len());
    for (index, (&a, &r)) in actual.iter().zip(&reference).enumerate() {
        assert!(
            (i32::from(a) - i32::from(r)).abs() <= 3,
            "frame {}, bin {}: level {a} vs {r}",
            index / chunk,
            index % chunk
        );
    }
}

#[test]
fn spectrogram_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let mut processor = Spectrogram::<f32>::new(&device, chunk).unwrap();
    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = spectrogram_scratch(&device, processor.scratch_size(chunks as u64), "scratch");

    // Warm the overlap state with one run, then clear it and run again.
    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spectrogram reset state"),
        });
        if reset {
            processor.reset_state(&mut encoder);
        }
        processor
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
                TypedBufferSlice::<u16>::new(
                    output.slice(..),
                    [2 * chunks as u64, chunk as u64, 1],
                )
                .unwrap(),
                [scratch[0].slice(..), scratch[1].slice(..)],
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual = read_levels(&device, &queue, &output);
    let reference = reference_spectrogram(&stream, chunk);
    for (index, (&a, &r)) in actual.iter().zip(&reference).enumerate() {
        assert!(
            (i32::from(a) - i32::from(r)).abs() <= 3,
            "frame {}, bin {}: level {a} vs {r}",
            index / chunk,
            index % chunk
        );
    }
}

#[test]
fn spectrogram_does_not_mutate_the_input() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 3usize;
    let samples = i8_samples(chunks * chunk * 2);
    let bytes = bytemuck::cast_slice(&samples).to_vec();

    let mut processor = Spectrogram::<i8>::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &bytes);
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = spectrogram_scratch(&device, processor.scratch_size(chunks as u64), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("spectrogram input immutability"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<u16>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1])
                .unwrap(),
            [scratch[0].slice(..), scratch[1].slice(..)],
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    assert_eq!(
        read(&device, &queue, &input),
        bytes,
        "input buffer was modified"
    );
}

#[test]
fn spectrogram_validates_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut processor = Spectrogram::<f32>::new(&device, 64).unwrap();
    let chunk_bytes = processor.chunk_bytes();
    let output_size = processor.output_size(1);
    let scratch_size = processor.scratch_size(1);

    let input = storage_buffer(&device, chunk_bytes, "input");
    // Two extra bytes let the misalignment check use the same buffer.
    let output = storage_buffer(&device, output_size + 2, "output");
    let scratch = spectrogram_scratch(&device, scratch_size, "scratch");

    let input_shape = [1, 64, 1];
    let output_shape = [2, 64, 1];

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, u16>,
                      scratch: [wgpu::BufferSlice<'_>; 2]| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("validation"),
        });
        processor.encode(&device, input, output, scratch, &mut encoder)
    };

    let shape_mismatch =
        TypedBufferSlice::<Complex<f32>>::new(input.slice(0..chunk_bytes - 4), [1, 64, 1])
            .unwrap_err();
    assert!(
        matches!(shape_mismatch, Error::ShapeMismatch { .. }),
        "unexpected error: {shape_mismatch}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), [chunk_bytes / 8, 1, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [scratch[0].slice(..), scratch[1].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), [1, 64, 1]).unwrap(),
        [scratch[0].slice(..), scratch[1].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [scratch[0].slice(0..scratch_size - 4), scratch[1].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::BufferSliceTooSmall {
                name: "scratch[0]",
                ..
            }
        ),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(2..2 + output_size), output_shape).unwrap(),
        [scratch[0].slice(..), scratch[1].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MisalignedBufferSlice { name: "output", .. }),
        "unexpected error: {err}"
    );

    let unstorable = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("input without STORAGE"),
        size: chunk_bytes,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let err = encode(
        TypedBufferSlice::new(unstorable.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [scratch[0].slice(..), scratch[1].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "input", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [scratch[0].slice(..), scratch[0].slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::ScratchBuffersAlias),
        "unexpected error: {err}"
    );
}

/// A full-scale complex tone at an integer bin should land near 0 dBFS minus
/// the Hann window's coherent gain (about -6 dB).
#[test]
fn spectrogram_tone_level_is_in_the_expected_range() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 256usize;
    let chunks = 4usize;
    let f0 = 32.0;

    let mut samples = Vec::with_capacity(chunks * chunk * 2);
    for i in 0..chunks * chunk {
        let phase = std::f64::consts::TAU * f0 * i as f64 / chunk as f64;
        samples.push(phase.cos() as f32);
        samples.push(phase.sin() as f32);
    }
    let stream = stream_f32(&samples);
    let mut processor = Spectrogram::<f32>::new(&device, chunk).unwrap();
    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = spectrogram_scratch(&device, processor.scratch_size(chunks as u64), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("spectrogram tone"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<u16>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1])
                .unwrap(),
            [scratch[0].slice(..), scratch[1].slice(..)],
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let levels = read_levels(&device, &queue, &output);
    let expected = reference_spectrogram(&stream, chunk);
    assert_eq!(levels.len(), expected.len());
    // Frame 0 is half silence by construction, so its peak is 6 dB lower.
    for (frame, window) in levels.chunks(chunk).enumerate().skip(1) {
        let peak = *window.iter().max().unwrap();
        let db = level_db(peak);
        assert!(
            (-9.0..=-4.0).contains(&db),
            "frame {frame}: peak level {db} dBFS is outside the expected window"
        );
    }
}
