//! End-to-end tests for the threshold peak detector stage.

mod common;

use common::*;
use sdr::{PeakDetector, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("GPU tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

#[derive(Clone, Debug, PartialEq)]
struct CallOutput {
    peaks: Vec<i32>,
    count: u32,
}

struct HostPeakDetector {
    threshold: f32,
    window: usize,
    holdoff: usize,
    history: Vec<f32>,
    skip: u32,
}

impl HostPeakDetector {
    fn new(threshold: f32, window: usize, holdoff: usize) -> Self {
        Self {
            threshold,
            window,
            holdoff,
            history: vec![0.0; window - 1],
            skip: 0,
        }
    }

    fn step(&mut self, input: &[f32], capacity: usize) -> CallOutput {
        let history_len = self.window - 1;
        let mut combined = self.history.clone();
        combined.extend_from_slice(input);
        let n = input.len();

        let mut peaks = Vec::new();
        let mut total = 0u32;
        let mut next_scan = self.skip;
        let mut j = 0usize;
        while j < n {
            if (j as u32) < next_scan {
                j = next_scan as usize;
                continue;
            }
            if combined[j] > self.threshold {
                let mut best = combined[j];
                let mut offset = 0usize;
                for k in 1..self.window {
                    let value = combined[j + k];
                    if value > best {
                        best = value;
                        offset = k;
                    }
                }
                let peak_combined = j + offset;
                total += 1;
                if peaks.len() < capacity {
                    peaks.push(peak_combined as i32 - history_len as i32);
                }
                next_scan = (peak_combined + self.holdoff).min(u32::MAX as usize) as u32;
                j = next_scan as usize;
            } else {
                j += 1;
            }
        }

        self.skip = next_scan.saturating_sub(n as u32);
        let total_len = combined.len();
        self.history = combined[total_len - history_len..].to_vec();
        CallOutput {
            peaks,
            count: total,
        }
    }
}

fn run_stage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    detector: &mut PeakDetector,
    input: &[f32],
    capacity: usize,
) -> CallOutput {
    let input_buffer = storage_buffer(device, (input.len() * 4) as u64, "input");
    queue.write_buffer(&input_buffer, 0, bytemuck::cast_slice(input));
    let peaks = storage_buffer(
        device,
        detector.output_size(capacity as u64).max(4),
        "peaks",
    );
    let count = storage_buffer(device, 4, "count");
    let [trigger_bytes, offset_bytes] = detector.scratch_sizes(input.len() as u64);
    let trigger_scratch = storage_buffer(device, trigger_bytes, "trigger scratch");
    let offset_scratch = storage_buffer(device, offset_bytes, "offset scratch");
    let mut encoder = device.create_command_encoder(&Default::default());
    detector
        .encode(
            device,
            TypedBufferSlice::new(input_buffer.slice(..), [input.len() as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(peaks.slice(..), [capacity as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(count.slice(..), [1, 1, 1]).unwrap(),
            [trigger_scratch.slice(..), offset_scratch.slice(..)],
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let raw_peaks = read(device, queue, &peaks);
    let peak_values: Vec<i32> = bytemuck::cast_slice::<u8, i32>(&raw_peaks).to_vec();
    let raw_count = read(device, queue, &count);
    let total = bytemuck::cast_slice::<u8, u32>(&raw_count)[0];
    CallOutput {
        peaks: peak_values[..capacity.min(total as usize)].to_vec(),
        count: total,
    }
}

fn test_signal() -> Vec<f32> {
    let mut signal = vec![0.0f32; 180];
    for (index, value) in signal.iter_mut().enumerate() {
        *value = ((index * 37) % 11) as f32 / 20.0;
    }
    for start in [12usize, 33, 70, 111, 150] {
        signal[start] = 0.9;
        signal[start + 1] = 1.3;
        signal[start + 2] = 0.7;
    }
    signal
}

#[test]
fn peak_detector_matches_host_reference_across_chunkings() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let signal = test_signal();
    let (threshold, window, holdoff, capacity) = (0.6f32, 4usize, 7usize, 32usize);

    let chunkings: &[Vec<usize>] = &[
        vec![180],
        vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 9,
        ],
        vec![50, 50, 50, 30],
        vec![3; 60],
    ];
    for sizes in chunkings {
        assert_eq!(sizes.iter().sum::<usize>(), signal.len());
        let mut host = HostPeakDetector::new(threshold, window, holdoff);
        let mut detector = PeakDetector::new(&device, threshold, window, holdoff).unwrap();
        let mut offset = 0usize;
        for &size in sizes {
            let chunk = &signal[offset..offset + size];
            offset += size;
            let expected = host.step(chunk, capacity);
            let actual = run_stage(&device, &queue, &mut detector, chunk, capacity);
            assert_eq!(actual, expected, "chunk sizes {sizes:?}, chunk of {size}");
        }
        assert_eq!(offset, signal.len());
    }
}

#[test]
fn peak_detector_reports_negative_history_peak_indices() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (threshold, window, holdoff) = (0.5f32, 4usize, 10usize);
    let first = vec![0.0, 0.0, 0.0, 0.9, 0.4, 0.2];
    let second = vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut host = HostPeakDetector::new(threshold, window, holdoff);
    let expected_first = host.step(&first, 8);
    assert!(expected_first.peaks.is_empty());
    let expected_second = host.step(&second, 8);
    assert_eq!(expected_second.peaks, vec![-3]);

    let mut detector = PeakDetector::new(&device, threshold, window, holdoff).unwrap();
    let actual_first = run_stage(&device, &queue, &mut detector, &first, 8);
    assert_eq!(actual_first, expected_first);
    let actual_second = run_stage(&device, &queue, &mut detector, &second, 8);
    assert_eq!(actual_second, expected_second);
}

#[test]
fn peak_detector_counts_overrun_and_discards_extra_peaks() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let signal: Vec<f32> = (0..100)
        .map(|index| if index % 10 == 0 { 2.0 } else { 0.0 })
        .collect();
    let mut host = HostPeakDetector::new(0.5, 1, 3);
    let expected = host.step(&signal, 2);
    assert!(expected.count > 2);
    assert_eq!(expected.peaks.len(), 2);

    let mut detector = PeakDetector::new(&device, 0.5, 1, 3).unwrap();
    let actual = run_stage(&device, &queue, &mut detector, &signal, 2);
    assert_eq!(actual, expected);
}

#[test]
fn peak_detector_reset_state_restarts_the_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let signal = test_signal();
    let mut detector = PeakDetector::new(&device, 0.6, 4, 7).unwrap();
    let _ = run_stage(&device, &queue, &mut detector, &signal[..60], 32);
    let mut encoder = device.create_command_encoder(&Default::default());
    detector.reset_state(&mut encoder);
    submit(&device, &queue, encoder);

    let mut host = HostPeakDetector::new(0.6, 4, 7);
    let expected = host.step(&signal, 32);
    let actual = run_stage(&device, &queue, &mut detector, &signal, 32);
    assert_eq!(actual, expected);
}

#[test]
fn peak_detector_validates_parameters() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    assert!(PeakDetector::new(&device, f32::NAN, 4, 8).is_err());
    assert!(PeakDetector::new(&device, 0.5, 0, 8).is_err());
    assert!(PeakDetector::new(&device, 0.5, 4, 0).is_err());
}

#[test]
fn peak_detector_pads_unused_output_slots_with_sentinel() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let signal = vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0];
    let capacity = 6usize;
    let mut detector = PeakDetector::new(&device, 0.5, 1, 8).unwrap();
    let input_buffer = storage_buffer(&device, (signal.len() * 4) as u64, "input");
    queue.write_buffer(&input_buffer, 0, bytemuck::cast_slice(&signal));
    let peaks = storage_buffer(&device, detector.output_size(capacity as u64), "peaks");
    let count = storage_buffer(&device, 4, "count");
    let [trigger_bytes, offset_bytes] = detector.scratch_sizes(signal.len() as u64);
    let trigger_scratch = storage_buffer(&device, trigger_bytes, "trigger scratch");
    let offset_scratch = storage_buffer(&device, offset_bytes, "offset scratch");
    let mut encoder = device.create_command_encoder(&Default::default());
    detector
        .encode(
            &device,
            TypedBufferSlice::new(input_buffer.slice(..), [signal.len() as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(peaks.slice(..), [capacity as u64, 1, 1]).unwrap(),
            TypedBufferSlice::new(count.slice(..), [1, 1, 1]).unwrap(),
            [trigger_scratch.slice(..), offset_scratch.slice(..)],
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);
    let raw_peaks = read(&device, &queue, &peaks);
    let values: Vec<i32> = bytemuck::cast_slice::<u8, i32>(&raw_peaks).to_vec();
    assert_eq!(values[0], 1);
    assert!(values[1..].iter().all(|&value| value == i32::MIN));
    let raw_count = read(&device, &queue, &count);
    assert_eq!(bytemuck::cast_slice::<u8, u32>(&raw_count)[0], 1);
}
