//! Shared exponential-moving-average scan helpers.
//!
//! Two stages smooth a sequence with a first-order exponential moving average:
//! [`DcBlocker`](super::DcBlocker) tracks a stream's DC offset one sample at a
//! time, and [`SpectrogramLevels`](super::SpectrogramLevels) smooths display
//! levels one row at a time. Both use the same parallel segment-scan shape:
//! each segment encodes an affine summary of the recurrence over its inputs,
//! a compact prefix pass composes those summaries with the persistent stream
//! state, and the stage either applies the segment transforms in parallel or
//! writes the composed final state.
//!
//! This module holds the WGSL fragments and segment geometry shared by both
//! stages.

use super::shared::WORKGROUP_SIZE;

/// Maximum number of scan segments in one call.
pub(crate) const MAX_SEGMENTS: u64 = 4096;

/// Workgroup size for per-segment scan dispatches.
pub(crate) const SCAN_WORKGROUP_SIZE: u32 = WORKGROUP_SIZE;

/// WGSL helpers for one-pole EMA updates and affine segment transforms.
///
/// `ema_update` computes one Kahan-compensated EMA step and returns the new
/// state and compensation. `ema_apply` applies a composed segment transform.
/// `ema_segment_bounds` returns the half-open range processed by a segment.
pub(crate) const EMA_WGSL: &str = r#"
// One-pole exponential moving average update with Kahan compensation:
//   state' = state + alpha * (input - state)
// Returns (new state, new compensation).
fn ema_update(state: f32, comp: f32, input: f32, alpha: f32) -> vec2<f32> {
    let delta = alpha * (input - state) - comp;
    let sum = state + delta;
    let next_comp = (sum - state) - delta;
    return vec2<f32>(sum, next_comp);
}

// Apply an affine segment transform `state' = a * state + b`.
fn ema_apply(a: f32, b: f32, state: f32) -> f32 {
    return a * state + b;
}

// Half-open bounds of scan segment `seg`.
fn ema_segment_bounds(seg: u32, element_count: u32, segment_length: u32) -> vec2<u32> {
    let start = seg * segment_length;
    return vec2<u32>(start, min(start + segment_length, element_count));
}
"#;

/// Segment geometry for a non-empty call with `samples` elements.
///
/// Segment lengths are rounded up to a multiple of `alignment` (at least one
/// element) so callers such as the packed `i8` DC blocker keep storage words
/// inside one segment. The segment count never exceeds [`MAX_SEGMENTS`].
pub(crate) fn scan_geometry(samples: u64, alignment: u64) -> (u32, u32) {
    debug_assert!(samples > 0);
    let alignment = alignment.max(1);
    let mut segment_samples = samples.div_ceil(MAX_SEGMENTS).max(1);
    let remainder = segment_samples % alignment;
    if remainder != 0 {
        segment_samples += alignment - remainder;
    }
    let segment_count = samples.div_ceil(segment_samples);
    (segment_samples as u32, segment_count as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_geometry_respects_alignment_and_segment_limit() {
        assert_eq!(scan_geometry(1, 1), (1, 1));
        assert_eq!(scan_geometry(4096, 1), (1, 4096));
        assert_eq!(scan_geometry(4097, 1), (2, 2049));
        assert_eq!(scan_geometry(1, 2), (2, 1));
        assert_eq!(scan_geometry(3, 2), (2, 2));
        assert_eq!(scan_geometry(200, 2), (2, 100));
        assert_eq!(scan_geometry(262_144, 2), (64, 4096));
        for samples in [1u64, 3, 199, 200, 511, 512, 4097, 262_144, 4_194_304] {
            for alignment in [1u64, 2] {
                let (segment_samples, segment_count) = scan_geometry(samples, alignment);
                assert_eq!(u64::from(segment_samples) % alignment, 0);
                assert!(u64::from(segment_count) <= MAX_SEGMENTS);
                assert!(u64::from(segment_count - 1) * u64::from(segment_samples) < samples);
                assert!(u64::from(segment_count) * u64::from(segment_samples) >= samples);
            }
        }
    }
}
