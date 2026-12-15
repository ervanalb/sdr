//! CPU baseline for ticket 0003, run against the pre-rewrite tree.
//!
//! This file is not part of the current crate (it is under `tools/`, not
//! `src/bin/`). Reproduce the comparison with:
//!
//! 1. Dump 1 s (200 chunks) of clean CS8 IQ with the current loader, so the
//!    CPU and GPU benchmarks see exactly the same bytes:
//!    ```text
//!    cargo run --bin fm_bench -- \
//!      --input /path/to/test_broadcast_fm.sdr --chunks 200 --dump-cs8 clip.cs8
//!    ```
//!    (The fixture's document encoding is newer than `2b3ee62^` accepts, so do
//!    not try to load it in the pre-rewrite tree.)
//! 2. Check out the pre-rewrite tree: `git worktree add --detach <path> 2b3ee62^`.
//! 3. Copy this file to `<path>/src/bin/fm_cpu_bench.rs`.
//! 4. Build and run there:
//!    `<path>` cargo build --offline --bin fm_cpu_bench
//!    `<path>` cargo run --offline --bin fm_cpu_bench -- \
//!      --input clip.cs8 --seconds 1 --processors 1,3,5,6,8
//!
//! This mirrors the old analysis loop: one `StreamPreprocessor` per clip shares
//! a single front-end STFT across every `FmProcessor`, and processors consume
//! the shared spectra in parallel. There are no GPU readbacks.

use std::{
    future::Future,
    path::PathBuf,
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

use num_complex::Complex;
use rayon::prelude::*;
use sdr::{
    document::ClipDescriptor,
    hardware::RawIqSamples,
    preprocessor::StreamPreprocessor,
    processor::{Processor, ProcessorHistory, fm::FmProcessorParameters},
};

fn read_cs8(path: &PathBuf, chunk_size: usize) -> Vec<RawIqSamples> {
    let bytes = std::fs::read(path).expect("read raw input");
    bytes
        .chunks_exact(chunk_size * 2)
        .map(|chunk| {
            RawIqSamples::CS8(
                chunk
                    .chunks_exact(2)
                    .map(|sample| Complex::new(sample[0] as i8, sample[1] as i8))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        })
        .collect()
}

struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}

fn station_frequency(center: f64, index: usize) -> f64 {
    let offsets = [0.0, 0.9e6, -1.4e6, 2.1e6, -2.8e6, 3.6e6, -4.5e6, 5.3e6];
    center + offsets[index % offsets.len()]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut sample_rate = 20e6;
    let mut center_frequency = 97.75879773304106e6;
    let mut chunk_size = 100_000usize;
    let mut seconds = 1.0;
    let mut counts = vec![1usize, 3, 5, 6, 8];
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => input = Some(PathBuf::from(args.next().unwrap())),
            "--sample-rate" => sample_rate = args.next().unwrap().parse().unwrap(),
            "--center-freq" => center_frequency = args.next().unwrap().parse().unwrap(),
            "--chunk-size" => chunk_size = args.next().unwrap().parse().unwrap(),
            "--seconds" => seconds = args.next().unwrap().parse().unwrap(),
            "--processors" => {
                counts = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|value| value.parse().unwrap())
                    .collect()
            }
            other => panic!("unknown argument {other:?}"),
        }
    }

    let Some(input) = input else {
        eprintln!("fm_cpu_bench: pass --input <dump-cs8 file>");
        std::process::exit(2);
    };

    // The old `create_processor` signature still takes a device and queue even
    // though the CPU path never touches them. Any adapter works, including GL
    // or a software fallback; do not require Vulkan.
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .or_else(|_| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..Default::default()
            }))
        })
        .unwrap_or_else(|error| {
            eprintln!("fm_cpu_bench: no usable wgpu adapter (GL/software is fine): {error}");
            std::process::exit(1);
        });
    println!("adapter: {:?}", adapter.get_info());
    let limits = adapter.limits();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cpu baseline"),
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap_or_else(|error| {
        eprintln!("fm_cpu_bench: request_device failed: {error}");
        std::process::exit(1);
    });

    let chunks = read_cs8(&input, chunk_size);
    let descriptor = ClipDescriptor {
        name: "raw".into(),
        frequency: center_frequency,
        sample_rate,
        reference_time: 0.0,
        chunk_size,
        fft_size: ((sample_rate / 500.0).ceil() as usize).next_power_of_two().max(4),
        averaging_count: 8,
    };
    let clip_id = 0usize;
    let chunk_seconds = descriptor.chunk_size as f64 / descriptor.sample_rate;
    let total_chunks = ((seconds * descriptor.sample_rate / descriptor.chunk_size as f64).ceil()
        as usize)
        .min(chunks.len())
        .max(2);

    println!(
        "input={:?} sample_rate={:.0} chunk_size={} chunks={} cpu_baseline=2b3ee62^",
        input, descriptor.sample_rate, descriptor.chunk_size, total_chunks
    );

    for count in counts {
        let (mut preprocessor, pre_descriptor) = StreamPreprocessor::new(&descriptor);
        let mut processors: Vec<Box<dyn Processor>> = Vec::with_capacity(count);
        let mut histories: Vec<Box<dyn ProcessorHistory>> = Vec::with_capacity(count);
        for index in 0..count {
            let parameters = FmProcessorParameters {
                frequency: station_frequency(descriptor.frequency, index),
                bandwidth: 200e3,
                squelch_db: -100.0,
                squelch_hysteresis_db: 0.0,
            };
            let (processor, history) =
                parameters.create_processor(&device, &queue, None);
            processors.push(processor);
            histories.push(history);
        }
        for processor in &mut processors {
            processor.start_clip(clip_id, &pre_descriptor);
        }

        let mut preprocess_time = Duration::ZERO;
        let mut process_times = Vec::with_capacity(total_chunks);
        let wall_start = Instant::now();
        for index in 0..total_chunks {
            let chunk = &chunks[index];
            let start = Instant::now();
            let preprocessed = preprocessor.process(chunk);
            preprocess_time += start.elapsed();

            let start = Instant::now();
            processors.par_iter_mut().for_each(|processor| {
                processor.process_chunk(clip_id, index as isize, &preprocessed);
            });
            process_times.push(start.elapsed());

            if index % 100 == 99 {
                for history in &mut histories {
                    history.update();
                    history.expire(0.0);
                }
            }
        }
        let wall = wall_start.elapsed();
        let audio_seconds = total_chunks as f64 * chunk_seconds;
        process_times.sort_unstable();
        let p50 = process_times[process_times.len() / 2].as_secs_f64() * 1e3;
        let p99 = process_times[(process_times.len() * 99) / 100].as_secs_f64() * 1e3;
        println!(
            "processors={}: wall={:.3}s input={:.3}s RTF={:.3} ({:.2}x realtime) preprocess={:.1}ms total ({:.3}ms/chunk) processors={:.1}ms total p50={:.3}ms p99={:.3}ms",
            count,
            wall.as_secs_f64(),
            audio_seconds,
            wall.as_secs_f64() / audio_seconds,
            audio_seconds / wall.as_secs_f64(),
            preprocess_time.as_secs_f64() * 1e3,
            preprocess_time.as_secs_f64() * 1e3 / total_chunks as f64,
            process_times.iter().map(|t| t.as_secs_f64()).sum::<f64>() * 1e3,
            p50,
            p99
        );
    }
}
