//! End-to-end reassigned spectrogram tests on a real (or software) wgpu
//! adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, ReassignedSpectrogram, Stft, TypedBufferSlice, TypedElement};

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
    let mut processor = ReassignedSpectrogram::<f32>::new(device, chunk).expect("new");
    check_reassigned(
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
    let mut processor = ReassignedSpectrogram::<i8>::new(device, chunk).expect("new");
    check_reassigned(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

fn i16_case(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: usize,
    chunks: usize,
    full_scale: f32,
) {
    let samples = i16_samples(chunks * chunk * 2);
    let stream = stream_i16(&samples, full_scale);
    let mut processor = ReassignedSpectrogram::<i16>::new(device, chunk, full_scale).expect("new");
    check_reassigned(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

/// Run one call and return the decoded point list.
fn run<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut ReassignedSpectrogram<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
) -> Vec<[f32; 4]>
where
    Complex<T>: TypedElement,
{
    let input_size = chunks as u64 * processor.chunk_bytes();
    assert_eq!(samples.len() as u64, input_size);
    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(
        device,
        processor.output_size(chunks as u64),
        "reassigned output",
    );
    let scratch = reassigned_scratch(
        device,
        processor.scratch_size(chunks as u64),
        processor.cell_scratch_size(chunks as u64),
        "reassigned scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::<f32>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 4])
                .expect("output shape"),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);
    read_points(&read(device, queue, &output))
}

#[test]
fn reassigned_complex_f32_all_chunk_sizes() {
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
fn reassigned_complex_i8_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            i8_case(&device, &queue, chunk, chunks);
        }
    }
}

#[test]
fn reassigned_complex_i16_matches_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for full_scale in [32768.0f32, 2048.0] {
        for chunk in [2usize, 4, 16, 64, 256] {
            for chunks in [1usize, 3] {
                i16_case(&device, &queue, chunk, chunks, full_scale);
            }
        }
    }
}

/// A steady complex tone at a fractional bin must reassign back to its true
/// frequency, with no time adjustment.
fn tone_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize, f0: f64) {
    let mut samples = Vec::with_capacity(chunks * chunk * 2);
    for i in 0..chunks * chunk {
        let phase = std::f64::consts::TAU * f0 * i as f64 / chunk as f64;
        samples.push(phase.cos() as f32);
        samples.push(phase.sin() as f32);
    }

    let mut processor = ReassignedSpectrogram::<f32>::new(device, chunk).unwrap();
    let points = run(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
    );

    let frames = 2 * chunks;
    let half = chunk / 2;
    let expected = (f0 + half as f64).rem_euclid(chunk as f64);
    // Frame 0 is half silence by construction.
    for frame in 1..frames {
        let base = frame * chunk;
        let point = (0..chunk)
            .map(|bin| points[base + bin])
            .max_by(|a, b| a[2].total_cmp(&b[2]))
            .unwrap();
        let [x, y, _power, _confidence] = point;

        let distance = (f64::from(x) - expected).rem_euclid(chunk as f64);
        let distance = distance.min(chunk as f64 - distance);
        assert!(
            distance < 0.02,
            "chunk {chunk}, frame {frame}: tone at {f0} reassigned to {x}, \
             expected {expected}"
        );

        let time = (f64::from(y) - frame as f64) * half as f64;
        assert!(
            time.abs() < 0.05,
            "chunk {chunk}, frame {frame}: steady tone has time adjustment {time}"
        );
    }
}

#[test]
fn reassigned_recovers_fractional_tones() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [64usize, 256] {
        for f0 in [7.3, -3.6, 0.25] {
            tone_case(&device, &queue, chunk, 4, f0);
        }
    }
}

#[test]
fn reassigned_uses_and_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize; // keeps the second slice 256-byte aligned

    let f32_samples = f32_samples(chunks * chunk * 2);
    let f32_stream = stream_f32(&f32_samples);
    let mut f32_processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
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
    let mut i8_processor = ReassignedSpectrogram::<i8>::new(&device, chunk).unwrap();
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
    processor: &mut ReassignedSpectrogram<T>,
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
        let scratch = reassigned_scratch(
            device,
            processor.scratch_size(count as u64),
            processor.cell_scratch_size(count as u64),
            "part scratch",
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("reassigned part"),
        });
        processor
            .encode(
                device,
                TypedBufferSlice::new(
                    input.slice(start as u64 * chunk_bytes..),
                    [count as u64, chunk as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::<f32>::new(output.slice(..), [2 * count as u64, chunk as u64, 4])
                    .unwrap(),
                scratch_slices(&scratch),
                &mut encoder,
            )
            .unwrap();
        submit(device, queue, encoder);
        read_points(&read(device, queue, &output))
    };

    let first = part(0, split);
    let second = part(split, chunks - split);

    let reference = reference_reassigned_points(stream, chunk);
    let frames_first = 2 * split;
    assert_eq!(first.len(), frames_first * chunk);
    assert_eq!(second.len(), 2 * (chunks - split) * chunk);

    let frame_peak = |frame: usize| {
        reference[frame * chunk..(frame + 1) * chunk]
            .iter()
            .map(|point| point[2])
            .fold(0.0f32, f32::max)
    };
    for (index, point) in first.iter().enumerate() {
        let frame = index / chunk;
        // Confidence reads the next row, which this call does not produce.
        let check_confidence = frame + 1 < frames_first;
        assert_time_power_close(
            point,
            &reference[index],
            index,
            chunk,
            frame_peak(frame),
            check_confidence,
        );
    }
    for (index, point) in second.iter().enumerate() {
        let global = index + frames_first * chunk;
        let frame = frames_first + index / chunk;
        // `y` is an absolute frame position, so shift the second call's rows.
        let mut adjusted = *point;
        adjusted[1] += frames_first as f32;
        // Confidence reads the previous row, which this call does not produce.
        let check_confidence = index / chunk > 0;
        assert_time_power_close(
            &adjusted,
            &reference[global],
            global,
            chunk,
            frame_peak(frame),
            check_confidence,
        );
    }
}

fn assert_time_power_close(
    actual: &[f32; 4],
    reference: &[f32; 4],
    index: usize,
    chunk: usize,
    frame_peak: f32,
    check_confidence: bool,
) {
    let [ax, ay, ap, ac] = *actual;
    let [rx, ry, rp, rc] = *reference;
    let reliable = rp > 0.0 && rp > frame_peak * 1.0e-4;
    if reliable {
        assert!(
            (f64::from(ax) - f64::from(rx)).abs() <= 1.0e-2 + 5.0e-3 * f64::from(rx).abs(),
            "cell {index} (frame {}, bin {}): x {ax} vs {rx}",
            index / chunk,
            index % chunk
        );
        assert!(
            (f64::from(ay) - f64::from(ry)).abs() <= 1.0e-2 + 5.0e-3 * f64::from(ry).abs(),
            "cell {index} (frame {}, bin {}): y {ay} vs {ry}",
            index / chunk,
            index % chunk
        );
    }
    assert!(
        (f64::from(ap) - f64::from(rp)).abs() <= 1.0e-5 + 1.0e-2 * f64::from(rp).abs(),
        "cell {index}: power {ap:e} vs {rp:e}"
    );
    if check_confidence {
        let saturated = |value: f32| value <= 0.01 || value >= 0.99;
        assert!(
            (ac - rc).abs() <= 0.01 || (saturated(ac) && saturated(rc)),
            "cell {index}: confidence {ac} vs {rc}"
        );
    }
}

#[test]
fn reassigned_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = reassigned_scratch(
        &device,
        processor.scratch_size(chunks as u64),
        processor.cell_scratch_size(chunks as u64),
        "scratch",
    );

    // Warm the overlap state with one run, then clear it and run again.
    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("reassigned reset state"),
        });
        if reset {
            processor.reset_state(&mut encoder);
        }
        processor
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
                TypedBufferSlice::<f32>::new(
                    output.slice(..),
                    [2 * chunks as u64, chunk as u64, 4],
                )
                .unwrap(),
                scratch_slices(&scratch),
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual = read_points(&read(&device, &queue, &output));
    let reference = reference_reassigned_points(&stream, chunk);
    assert_points_close(&actual, &reference, chunk, chunks);
}

#[test]
fn reassigned_does_not_mutate_the_input() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 3usize;
    let samples = i8_samples(chunks * chunk * 2);
    let bytes = bytemuck::cast_slice(&samples).to_vec();

    let mut processor = ReassignedSpectrogram::<i8>::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &bytes);
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = reassigned_scratch(
        &device,
        processor.scratch_size(chunks as u64),
        processor.cell_scratch_size(chunks as u64),
        "scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned input immutability"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<f32>::new(output.slice(..), [2 * chunks as u64, chunk as u64, 4])
                .unwrap(),
            scratch_slices(&scratch),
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
fn reassigned_validates_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let error = ReassignedSpectrogram::<i16>::new(&device, 64, bad).unwrap_err();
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
    let mut processor = ReassignedSpectrogram::<f32>::new(&device, 64).unwrap();
    let chunk_bytes = processor.chunk_bytes();
    let output_size = processor.output_size(1);
    let spectrum_size = processor.scratch_size(1);
    let cell_size = processor.cell_scratch_size(1);

    let input = storage_buffer(&device, chunk_bytes, "input");
    // Two extra bytes let the misalignment check use the same buffer.
    let output = storage_buffer(&device, output_size + 2, "output");
    let scratch = reassigned_scratch(&device, spectrum_size, cell_size, "scratch");

    let input_shape = [1, 64, 1];
    let output_shape = [2, 64, 4];

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, f32>,
                      scratch: [wgpu::BufferSlice<'_>; 5]| {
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

    // A one-dimensional view has the wrong shape for the processor.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [chunk_bytes / 8, 1, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), [2, 64, 1]).unwrap(),
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [
            scratch[0].slice(0..spectrum_size - 4),
            scratch[1].slice(..),
            scratch[2].slice(..),
            scratch[3].slice(..),
            scratch[4].slice(..),
        ],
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
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [
            scratch[0].slice(..),
            scratch[1].slice(..),
            scratch[2].slice(..),
            scratch[3].slice(..),
            scratch[4].slice(0..cell_size - 4),
        ],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::BufferSliceTooSmall {
                name: "scratch[4]",
                ..
            }
        ),
        "unexpected error: {err}"
    );

    // Same byte length, but a misaligned start.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(2..2 + output_size), output_shape).unwrap(),
        scratch_slices(&scratch),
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
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "input", .. }),
        "unexpected error: {err}"
    );

    // Scratch buffers must be distinct.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [
            scratch[0].slice(..),
            scratch[0].slice(..),
            scratch[2].slice(..),
            scratch[3].slice(..),
            scratch[4].slice(..),
        ],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::ScratchBuffersAlias),
        "unexpected error: {err}"
    );
}

/// For an impulse at global sample `position`, every windowed frame that sees
/// it has the same group-delay adjustment, so the reassigned time must land
/// exactly on the impulse.
#[test]
fn reassigned_impulse_time_lands_on_the_impulse() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 4usize;

    for position in [5usize, 17, 67, 130, 200] {
        let mut samples = vec![0.0f32; chunks * chunk * 2];
        samples[position * 2] = 1.0;

        let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
        let points = run(
            &device,
            &queue,
            &mut processor,
            chunk,
            chunks,
            bytemuck::cast_slice(&samples),
        );

        for (cell, point) in points.iter().enumerate() {
            if point[2] == 0.0 {
                continue;
            }
            let reassigned_time = f64::from(point[1]) * chunk as f64 / 2.0;
            assert!(
                (reassigned_time - position as f64).abs() < 1e-2,
                "impulse at {position}, frame {}, bin {}: reassigned to {reassigned_time}",
                cell / chunk,
                cell % chunk
            );
        }
    }
}

/// The power entry is defined to be the squared magnitude of the STFT output,
/// so the two processors must agree on it.
#[test]
fn reassigned_power_matches_stft() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);

    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));

    let mut stft = Stft::<f32>::new(&device, chunk).unwrap();
    let stft_output = storage_buffer(&device, stft.output_size(chunks as u64), "stft output");
    let stft_scratch = storage_buffer(
        &device,
        stft.scratch_size(chunks as u64).max(4),
        "stft scratch",
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft reference"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
        TypedBufferSlice::new(stft_output.slice(..), [2 * chunks as u64, chunk as u64, 1]).unwrap(),
        stft_scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let spectra: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &stft_output)).to_vec();

    let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    let points = run(
        &device,
        &queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
    );
    assert_eq!(points.len(), 2 * chunks * chunk);

    for (cell, point) in points.iter().enumerate() {
        let power = f64::from(spectra[2 * cell]).powi(2) + f64::from(spectra[2 * cell + 1]).powi(2);
        assert!(
            (f64::from(point[2]) - power).abs() <= 1e-6 + 1e-4 * power.abs(),
            "cell {cell}: power {:e} vs STFT magnitude squared {power:e}",
            point[2]
        );
    }
}

/// A clean tone's peak cells agree with their neighborhoods, so their
/// confidence starts above the base rate.
#[test]
fn reassigned_confidence_exceeds_base_rate_on_a_tone() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 4usize;
    let frames = 2 * chunks;
    let f0 = 5.3;

    let mut samples = Vec::with_capacity(chunks * chunk * 2);
    for i in 0..chunks * chunk {
        let phase = std::f64::consts::TAU * f0 * i as f64 / chunk as f64;
        samples.push(phase.cos() as f32);
        samples.push(phase.sin() as f32);
    }

    let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    let points = run(
        &device,
        &queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
    );

    for frame in 1..frames {
        let base = frame * chunk;
        let peak = (0..chunk)
            .map(|bin| points[base + bin])
            .max_by(|a, b| a[2].total_cmp(&b[2]))
            .unwrap();
        assert!(
            peak[3] >= 0.5,
            "frame {frame}: peak confidence {} is below the base rate",
            peak[3]
        );
    }
}
