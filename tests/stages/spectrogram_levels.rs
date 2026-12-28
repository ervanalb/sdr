//! End-to-end tests for the adaptive spectrogram levels stage against a CPU
//! reference.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

use crate::common::*;
use sdr::stages::spectrogram_levels::{DEFAULT_MAX_DB, DEFAULT_MIN_DB};
use sdr::{Error, SpectrogramLevels, SpectrogramLevelsPipelines, TypedBufferSlice};

const QUANTILE_BINS: usize = 64;

fn clamp_db(value: f32, db_floor: f32, db_ceiling: f32) -> f32 {
    if value.is_nan() {
        value
    } else {
        value.clamp(db_floor, db_ceiling)
    }
}

/// Sequential CPU reference for the adaptive display-level EMA.
struct LevelReference {
    alpha: f32,
    db_floor: f32,
    db_ceiling: f32,
    state: Option<(f32, f32)>,
}

impl LevelReference {
    fn new(alpha: f32, db_floor: f32, db_ceiling: f32) -> Self {
        Self {
            alpha,
            db_floor,
            db_ceiling,
            state: None,
        }
    }

    fn step(&mut self, rows: &[[f32; 2]]) -> [f32; 4] {
        let empty_ceiling =
            self.db_floor + (self.db_ceiling - self.db_floor) / QUANTILE_BINS as f32;
        for pair in rows {
            let new_min = clamp_db(pair[0], self.db_floor, self.db_ceiling);
            let new_max = clamp_db(pair[1], self.db_floor, self.db_ceiling);
            if new_max <= empty_ceiling {
                continue;
            }
            let next = match self.state {
                Some((min_db, max_db))
                    if !min_db.is_nan() && !max_db.is_nan() && min_db <= max_db =>
                {
                    (
                        min_db + self.alpha * (new_min - min_db),
                        max_db + self.alpha * (new_max - max_db),
                    )
                }
                _ => (new_min, new_max),
            };
            let (min_db, max_db) = next;
            self.state = Some(if max_db - min_db < 1.0 {
                (min_db, min_db + 1.0)
            } else {
                (min_db, max_db)
            });
        }
        let (min_db, max_db) = self.state.unwrap_or((f32::NAN, f32::NAN));
        let display_min = if !min_db.is_nan() {
            min_db
        } else {
            DEFAULT_MIN_DB
        };
        let display_max = if !max_db.is_nan() && max_db > display_min {
            max_db
        } else {
            DEFAULT_MAX_DB
        };
        [min_db, max_db, display_min, display_max]
    }
}

fn representative_rows(count: usize, seed: u32) -> Vec<[f32; 2]> {
    let mut state = seed.wrapping_mul(2_654_435_761);
    let mut next_unit = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    (0..count)
        .map(|index| {
            if index % 11 == 0 {
                // Empty row in the lowest histogram bin: leaves state alone.
                [-139.0, -139.0]
            } else if index % 23 == 0 {
                // Boundary and sub-1-dB gap rows.
                let low = -140.0 + 140.0 * next_unit();
                [low, low + 0.25]
            } else {
                let low = -140.0 + 135.0 * next_unit();
                let span = 1.0 + 25.0 * next_unit();
                [low, (low + span).min(5.0)]
            }
        })
        .collect()
}

fn encode_rows(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stage: &mut SpectrogramLevels,
    rows: &[[f32; 2]],
    output: &wgpu::Buffer,
) {
    let data: Vec<f32> = rows.iter().flat_map(|pair| *pair).collect();
    let input = storage_buffer(device, (rows.len() * 2 * 4).max(4) as u64, "levels input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&data));
    let mut encoder = device.create_command_encoder(&Default::default());
    stage
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows.len() as u64, 2, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);
}

fn read_levels(device: &wgpu::Device, queue: &wgpu::Queue, output: &wgpu::Buffer) -> [f32; 4] {
    let bytes = read(device, queue, output);
    std::array::from_fn(|index| {
        f32::from_le_bytes(bytes[index * 4..(index + 1) * 4].try_into().unwrap())
    })
}

fn assert_levels_close(actual: [f32; 4], expected: [f32; 4], what: &str) {
    for index in 0..4 {
        let (a, e) = (actual[index], expected[index]);
        if e.is_nan() {
            assert!(a.is_nan(), "{what}: index {index} expected NaN, got {a}");
        } else {
            assert!(
                (a - e).abs() <= 2.0e-3,
                "{what}: index {index} got {a}, expected {e}"
            );
        }
    }
}

#[test]
fn spectrogram_levels_match_reference_and_continue_across_batches() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for alpha in [0.001f32, 0.125, 0.5, 1.0] {
        let db_floor = -140.0f32;
        let db_ceiling = 0.0f32;
        let mut stage = SpectrogramLevels::new(&device, alpha, db_floor, db_ceiling).unwrap();
        let output = storage_buffer(&device, stage.output_size(), "levels output");
        let mut reference = LevelReference::new(alpha, db_floor, db_ceiling);

        for (batch_index, rows_count) in [1usize, 3, 7, 64, 200].into_iter().enumerate() {
            let rows = representative_rows(rows_count, 31 + batch_index as u32);
            encode_rows(&device, &queue, &mut stage, &rows, &output);
            let actual = read_levels(&device, &queue, &output);
            let expected = reference.step(&rows);
            assert_levels_close(
                actual,
                expected,
                &format!("alpha {alpha} batch {batch_index}"),
            );
        }

        // Resetting starts a new stream that matches a fresh stage.
        let mut encoder = device.create_command_encoder(&Default::default());
        stage.reset_state(&mut encoder);
        submit(&device, &queue, encoder);
        let rows = representative_rows(5, 99);
        encode_rows(&device, &queue, &mut stage, &rows, &output);
        let reset_actual = read_levels(&device, &queue, &output);
        let fresh_expected = LevelReference::new(alpha, db_floor, db_ceiling).step(&rows);
        assert_levels_close(
            reset_actual,
            fresh_expected,
            &format!("alpha {alpha} after reset"),
        );
    }
}

#[test]
fn spectrogram_levels_segment_scan_matches_reference_across_row_counts() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let alpha = 0.25f32;
    let db_floor = -140.0f32;
    let db_ceiling = 0.0f32;
    for rows_count in [1usize, 2, 3, 63, 64, 65, 4095, 4096, 4097, 5000] {
        let mut stage = SpectrogramLevels::new(&device, alpha, db_floor, db_ceiling).unwrap();
        let output = storage_buffer(&device, stage.output_size(), "levels output");
        let rows = representative_rows(rows_count, rows_count as u32);
        encode_rows(&device, &queue, &mut stage, &rows, &output);
        let actual = read_levels(&device, &queue, &output);
        let expected = LevelReference::new(alpha, db_floor, db_ceiling).step(&rows);
        assert_levels_close(actual, expected, &format!("rows {rows_count}"));
    }
}

#[test]
fn empty_rows_leave_adaptive_levels_unchanged() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let alpha = 0.5f32;
    let db_floor = -140.0f32;
    let db_ceiling = 0.0f32;
    let mut stage = SpectrogramLevels::new(&device, alpha, db_floor, db_ceiling).unwrap();
    let output = storage_buffer(&device, stage.output_size(), "levels output");
    let mut reference = LevelReference::new(alpha, db_floor, db_ceiling);

    // Only empty rows: state stays uninitialized and display falls back.
    let empty_rows = [[-139.0, -139.0]; 2];
    encode_rows(&device, &queue, &mut stage, &empty_rows, &output);
    let initial = read_levels(&device, &queue, &output);
    assert_levels_close(initial, reference.step(&empty_rows), "all empty");
    assert!(initial[0].is_nan() && initial[1].is_nan());
    assert_eq!(initial[2], -100.0);
    assert_eq!(initial[3], -20.0);

    // Empty rows around an active row must not drag the state to the floor.
    let rows = [[-139.0, -138.5], [-130.0, -10.0], [-139.0, -139.0]];
    encode_rows(&device, &queue, &mut stage, &rows, &output);
    let actual = read_levels(&device, &queue, &output);
    assert_levels_close(actual, reference.step(&rows), "empty around active");
    assert!(
        (actual[0] - -130.0).abs() < 1.0e-3,
        "state min {}",
        actual[0]
    );
    assert!(
        (actual[1] - -10.0).abs() < 1.0e-3,
        "state max {}",
        actual[1]
    );

    // A later all-empty batch leaves the smoothed state and display unchanged.
    encode_rows(&device, &queue, &mut stage, &empty_rows, &output);
    let after = read_levels(&device, &queue, &output);
    assert_eq!(after, actual);
}

#[test]
fn spectrogram_levels_validate_shapes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let mut stage = SpectrogramLevels::new(&device, 0.25, -140.0, 0.0).unwrap();
    let input = storage_buffer(&device, 8 * 2 * 4, "levels input");
    let output = storage_buffer(&device, 16, "levels output");
    let mut encoder = device.create_command_encoder(&Default::default());

    // Wrong input width.
    let err = stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [8, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidShape { name: "input", .. }));

    // Wrong input channels.
    let err = stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [1, 2, 2]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidShape { name: "input", .. }));

    // Wrong output shape.
    let err = stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [8, 2, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..8), [2, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidShape { name: "output", .. }));

    // Aliasing output and input.
    let shared = storage_buffer(&device, 64, "levels shared");
    let err = stage
        .encode(
            &device,
            TypedBufferSlice::new(shared.slice(..), [4, 2, 1]).unwrap(),
            TypedBufferSlice::new(shared.slice(..16), [4, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidParameter { name: "output", .. }
    ));

    // Zero rows is a no-op and leaves the output untouched.
    queue.write_buffer(&output, 0, bytemuck::cast_slice(&[7.0f32, 8.0, 9.0, 10.0]));
    let mut noop = device.create_command_encoder(&Default::default());
    stage
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..0), [0, 2, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [4, 1, 1]).unwrap(),
            &mut noop,
        )
        .unwrap();
    submit(&device, &queue, noop);
    assert_eq!(read_levels(&device, &queue, &output), [7.0, 8.0, 9.0, 10.0]);
}

#[test]
fn shared_pipelines_keep_streams_independent() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let pipelines = SpectrogramLevelsPipelines::new(&device, 0.25, -140.0, 0.0).unwrap();
    let mut first = SpectrogramLevels::with_pipelines(&device, &pipelines).unwrap();
    let mut second = SpectrogramLevels::with_pipelines(&device, &pipelines).unwrap();
    let first_output = storage_buffer(&device, first.output_size(), "first levels");
    let second_output = storage_buffer(&device, second.output_size(), "second levels");
    let first_rows = representative_rows(20, 7);
    let second_rows = representative_rows(15, 19);

    encode_rows(&device, &queue, &mut first, &first_rows, &first_output);
    encode_rows(&device, &queue, &mut second, &second_rows, &second_output);

    assert_levels_close(
        read_levels(&device, &queue, &first_output),
        LevelReference::new(0.25, -140.0, 0.0).step(&first_rows),
        "first shared stream",
    );
    assert_levels_close(
        read_levels(&device, &queue, &second_output),
        LevelReference::new(0.25, -140.0, 0.0).step(&second_rows),
        "second shared stream",
    );
}
