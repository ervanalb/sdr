//! End-to-end tests for the streaming offset slicer stage.

mod common;

use common::*;
use sdr::{Slicer, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("GPU tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

struct HostSlicer {
    offset_range: std::ops::Range<i32>,
    slice_range: std::ops::Range<i32>,
    history: Vec<f32>,
    pending: Vec<i32>,
}

impl HostSlicer {
    fn new(offset_range: std::ops::Range<i32>, slice_range: std::ops::Range<i32>) -> Self {
        let slice_len = (slice_range.end - slice_range.start) as usize;
        let lowest = (offset_range.start as i64) + (slice_range.start as i64);
        let history_len = ((-lowest).max(0) as usize).max(slice_len);
        Self {
            offset_range,
            slice_range,
            history: vec![0.0; history_len],
            pending: Vec::new(),
        }
    }

    fn step(&mut self, data: &[f32], offsets: &[i32], capacity: usize) -> (Vec<Vec<f32>>, u32) {
        let n = data.len() as i64;
        let mut output = Vec::new();
        let mut next_pending = Vec::new();
        let mut process = |offset: i32| {
            let end = i64::from(offset) + i64::from(self.slice_range.end);
            if end <= n {
                if output.len() < capacity {
                    let start = i64::from(offset) + i64::from(self.slice_range.start);
                    let history_len = self.history.len() as i64;
                    let row = (start..end)
                        .map(|position| {
                            if position < 0 {
                                self.history[(history_len + position) as usize]
                            } else {
                                data[position as usize]
                            }
                        })
                        .collect();
                    output.push(row);
                }
            } else {
                next_pending.push((i64::from(offset) - n) as i32);
            }
        };
        for offset in self.pending.drain(..) {
            process(offset);
        }
        for &offset in offsets {
            if offset == i32::MIN {
                break;
            }
            if offset < self.offset_range.start || offset >= self.offset_range.end {
                continue;
            }
            process(offset);
        }
        self.pending = next_pending;
        let history_len = self.history.len();
        let mut combined = self.history.clone();
        combined.extend_from_slice(data);
        self.history = combined[combined.len() - history_len..].to_vec();
        let written = output.len() as u32;
        (output, written)
    }
}

fn run_stage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slicer: &mut Slicer,
    data: &[f32],
    offsets: &[i32],
    capacity: usize,
) -> (Vec<Vec<f32>>, u32) {
    let data_buffer = storage_buffer(device, (data.len() * 4).max(4) as u64, "data");
    queue.write_buffer(&data_buffer, 0, bytemuck::cast_slice(data));
    let offsets_buffer = storage_buffer(device, (offsets.len() * 4).max(4) as u64, "offsets");
    if !offsets.is_empty() {
        queue.write_buffer(&offsets_buffer, 0, bytemuck::cast_slice(offsets));
    }
    let slice_len = slicer.slice_len() as usize;
    let output_buffer =
        storage_buffer(device, slicer.output_size(capacity as u64).max(4), "output");
    let count_buffer = storage_buffer(device, 4, "count");
    let mut encoder = device.create_command_encoder(&Default::default());
    slicer
        .encode(
            device,
            TypedBufferSlice::new(
                data_buffer.slice(0..data.len() as u64 * 4),
                [data.len() as u64, 1, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                offsets_buffer.slice(0..offsets.len() as u64 * 4),
                [offsets.len() as u64, 1, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                output_buffer.slice(0..capacity as u64 * slice_len as u64 * 4),
                [capacity as u64, slice_len as u64, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(count_buffer.slice(..), [1, 1, 1]).unwrap(),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let raw_count = read(device, queue, &count_buffer);
    let count = bytemuck::cast_slice::<u8, u32>(&raw_count)[0];
    let raw_output = read(device, queue, &output_buffer);
    let values: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&raw_output).to_vec();
    let mut rows = Vec::new();
    for row in 0..count as usize {
        rows.push(values[row * slice_len..(row + 1) * slice_len].to_vec());
    }
    (rows, count)
}

fn ramp(start: f32, len: usize) -> Vec<f32> {
    (0..len).map(|index| start + index as f32).collect()
}

#[test]
fn slicer_handles_in_chunk_and_negative_offsets() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut host = HostSlicer::new(-8..64, 0..5);
    let mut slicer = Slicer::new(&device, -8..64, 0..5).unwrap();

    let first = ramp(0.0, 20);
    let first_offsets = [2i32, 10];
    let expected = host.step(&first, &first_offsets, 8);
    let actual = run_stage(&device, &queue, &mut slicer, &first, &first_offsets, 8);
    assert_eq!(actual, expected);

    let second = ramp(100.0, 10);
    let second_offsets = [-3i32, 0, 4];
    let expected = host.step(&second, &second_offsets, 8);
    let actual = run_stage(&device, &queue, &mut slicer, &second, &second_offsets, 8);
    assert_eq!(actual, expected);
    assert_eq!(actual.0[0], vec![17.0, 18.0, 19.0, 100.0, 101.0]);
}

#[test]
fn slicer_defers_slices_spanning_multiple_future_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut host = HostSlicer::new(-8..64, 0..10);
    let mut slicer = Slicer::new(&device, -8..64, 0..10).unwrap();

    let chunks: [(Vec<f32>, Vec<i32>); 5] = [
        (ramp(0.0, 7), vec![2, 5]),
        (ramp(10.0, 4), vec![]),
        (ramp(20.0, 6), vec![0]),
        (ramp(30.0, 3), vec![1]),
        (ramp(40.0, 16), vec![0, 5]),
    ];
    for (data, offsets) in &chunks {
        let expected = host.step(data, offsets, 8);
        let actual = run_stage(&device, &queue, &mut slicer, data, offsets, 8);
        assert_eq!(actual, expected);
    }
    // The first two deferred slices complete on the third and fourth calls.
    assert_eq!(host.pending.len(), 0);
}

#[test]
fn slicer_stops_at_sentinel_and_supports_multiple_pending_rows() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut host = HostSlicer::new(0..64, 0..4);
    let mut slicer = Slicer::new(&device, 0..64, 0..4).unwrap();

    // Two slices defer, then both complete on the next call in request order.
    let first = ramp(0.0, 3);
    let offsets = [1i32, 2, i32::MIN, 0];
    let expected = host.step(&first, &offsets, 8);
    let actual = run_stage(&device, &queue, &mut slicer, &first, &offsets, 8);
    assert_eq!(actual, expected);
    assert_eq!(host.pending, vec![-2, -1]);

    let second = ramp(10.0, 5);
    let expected = host.step(&second, &[], 8);
    let actual = run_stage(&device, &queue, &mut slicer, &second, &[], 8);
    assert_eq!(actual, expected);
    assert_eq!(actual.0.len(), 2);
}

#[test]
fn slicer_reset_discards_history_and_pending_slices() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut slicer = Slicer::new(&device, -8..64, 0..6).unwrap();
    let _ = run_stage(&device, &queue, &mut slicer, &ramp(0.0, 5), &[3], 4);

    let mut encoder = device.create_command_encoder(&Default::default());
    slicer.reset_state(&mut encoder);
    submit(&device, &queue, encoder);

    let data = ramp(50.0, 8);
    let offsets = [-2i32, 0];
    let mut host = HostSlicer::new(-8..64, 0..6);
    let expected = host.step(&data, &offsets, 4);
    let actual = run_stage(&device, &queue, &mut slicer, &data, &offsets, 4);
    assert_eq!(actual, expected);
    assert_eq!(actual.0[0], vec![0.0, 0.0, 50.0, 51.0, 52.0, 53.0]);
}

#[test]
fn slicer_validates_ranges_and_shapes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    assert!(Slicer::new(&device, 4..4, 0..4).is_err());
    assert!(Slicer::new(&device, 0..8, 4..4).is_err());
    assert!(Slicer::new(&device, -8..8, 0..4).is_ok());

    let mut slicer = Slicer::new(&device, 0..8, 0..4).unwrap();
    let data = storage_buffer(&device, 4 * 4, "data");
    let offsets = storage_buffer(&device, 4, "offsets");
    let output = storage_buffer(&device, 4 * 3 * 4, "output");
    let count = storage_buffer(&device, 4, "count");
    let mut encoder = device.create_command_encoder(&Default::default());
    let error = slicer
        .encode(
            &device,
            TypedBufferSlice::new(data.slice(..), [4, 1, 1]).unwrap(),
            TypedBufferSlice::new(offsets.slice(..), [1, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [1, 3, 1]).unwrap(),
            TypedBufferSlice::new(count.slice(..), [1, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(error, sdr::Error::InvalidShape { .. }));
}

#[test]
fn slicer_grows_pending_storage_for_large_offset_batches() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut host = HostSlicer::new(0..256, 0..3);
    let mut slicer = Slicer::new(&device, 0..256, 0..3).unwrap();
    let data = ramp(0.0, 200);
    let offsets: Vec<i32> = (0..100).map(|index| index * 2).collect();
    let expected = host.step(&data, &offsets, 128);
    let actual = run_stage(&device, &queue, &mut slicer, &data, &offsets, 128);
    assert_eq!(actual, expected);
    assert_eq!(actual.1, 99);
}
