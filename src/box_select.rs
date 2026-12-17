//! Document-space geometry for canvas box selection.
//!
//! The canvas converts pointer positions to document time/frequency corners
//! and calls these helpers so the GUI and the MCP verification path share one
//! definition of box-selection semantics:
//!
//! - a drag narrower than [`BOX_SELECT_AXIS_EPSILON_PX`] on one axis selects
//!   along the other axis only (a vertical drag ignores time; a horizontal
//!   drag ignores frequency);
//! - dragging down and right selects only clips fully inside the box;
//! - dragging up and left (or any other direction) selects clips that touch
//!   the box.
//!
//! Time increases to the right and frequency increases upward on screen, so a
//! frequency increase moves in the negative screen-y direction.

use crate::document::{ClipId, Document};
use std::collections::BTreeSet;

/// Screen-pixel width below which a box-select drag becomes axis-only.
pub const BOX_SELECT_AXIS_EPSILON_PX: f32 = 5.0;

/// Document-space interpretation of one box-select rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxSelection {
    /// `None` selects at any time (vertical-only drag).
    pub time_range: Option<(f64, f64)>,
    /// `None` selects at any frequency (horizontal-only drag).
    pub frequency_range: Option<(f64, f64)>,
    /// Down-and-right dragging selects only fully enclosed clips; other
    /// directions select clips that touch the box.
    pub fully_inside: bool,
}

/// Build a box selection from document-space drag corners. `pixels_per_time`
/// and `pixels_per_frequency` convert document deltas to screen pixels for the
/// axis-only threshold; both are positive viewport scales.
pub fn box_selection_from_document_corners(
    start_time: f64,
    start_frequency: f64,
    end_time: f64,
    end_frequency: f64,
    pixels_per_time: f64,
    pixels_per_frequency: f64,
) -> Option<BoxSelection> {
    if !start_time.is_finite()
        || !start_frequency.is_finite()
        || !end_time.is_finite()
        || !end_frequency.is_finite()
    {
        return None;
    }
    let dx = (end_time - start_time) * pixels_per_time;
    // Screen Y is inverted relative to frequency: moving down decreases
    // frequency.
    let dy = -(end_frequency - start_frequency) * pixels_per_frequency;
    let width = dx.abs() as f32;
    let height = dy.abs() as f32;
    if width < BOX_SELECT_AXIS_EPSILON_PX && height < BOX_SELECT_AXIS_EPSILON_PX {
        return None;
    }
    let height_only = width < BOX_SELECT_AXIS_EPSILON_PX;
    let width_only = height < BOX_SELECT_AXIS_EPSILON_PX;
    let fully_inside = if height_only {
        dy >= 0.0
    } else if width_only {
        dx >= 0.0
    } else {
        dx >= 0.0 && dy >= 0.0
    };
    let time_range = if height_only {
        None
    } else {
        Some((start_time.min(end_time), start_time.max(end_time)))
    };
    let frequency_range = if width_only {
        None
    } else {
        Some((
            start_frequency.min(end_frequency),
            start_frequency.max(end_frequency),
        ))
    };
    Some(BoxSelection {
        time_range,
        frequency_range,
        fully_inside,
    })
}

/// Whether a clip's document-space rectangle matches `selection`.
pub fn clip_matches_box(
    clip_time_start: f64,
    clip_time_end: f64,
    clip_freq_min: f64,
    clip_freq_max: f64,
    selection: BoxSelection,
) -> bool {
    let time_selected = match selection.time_range {
        None => true,
        Some((low, high)) => {
            if selection.fully_inside {
                clip_time_start >= low && clip_time_end <= high
            } else {
                clip_time_end >= low && clip_time_start <= high
            }
        }
    };
    let frequency_selected = match selection.frequency_range {
        None => true,
        Some((low, high)) => {
            if selection.fully_inside {
                clip_freq_min >= low && clip_freq_max <= high
            } else {
                clip_freq_max >= low && clip_freq_min <= high
            }
        }
    };
    time_selected && frequency_selected
}

/// Clip IDs in `document` matching `selection`.
pub fn clips_in_box_selection(document: &Document, selection: BoxSelection) -> BTreeSet<ClipId> {
    document
        .clips
        .iter()
        .filter_map(|(clip_id, clip)| {
            let descriptor = &clip.descriptor;
            let start = descriptor.time(clip.chunks.start_index() as f64);
            let end = descriptor.time(clip.chunks.end_index() as f64);
            clip_matches_box(
                start,
                end,
                descriptor.freq_min(),
                descriptor.freq_max(),
                selection,
            )
            .then_some(*clip_id)
        })
        .collect()
}

/// Time and frequency bounds produced by a within-clip box drag; either pair
/// is `None` when the drag was axis-only on the other axis.
pub type ClipBoxBounds = (Option<(f64, f64)>, Option<(f64, f64)>);

/// Conversion-dialog bounds from a within-clip box drag.
///
/// The corners are clamped to the clip rectangle `[clip_time_start,
/// clip_time_end] x [clip_freq_min, clip_freq_max]`. A vertical-only drag
/// returns no time bounds; a horizontal-only drag returns no frequency bounds.
#[allow(clippy::too_many_arguments)]
pub fn clip_box_bounds_from_document_corners(
    clip_time_start: f64,
    clip_time_end: f64,
    clip_freq_min: f64,
    clip_freq_max: f64,
    start_time: f64,
    start_frequency: f64,
    end_time: f64,
    end_frequency: f64,
    pixels_per_time: f64,
    pixels_per_frequency: f64,
) -> Option<ClipBoxBounds> {
    if !start_time.is_finite()
        || !start_frequency.is_finite()
        || !end_time.is_finite()
        || !end_frequency.is_finite()
    {
        return None;
    }
    let start_time = start_time.clamp(clip_time_start, clip_time_end);
    let end_time = end_time.clamp(clip_time_start, clip_time_end);
    let start_frequency = start_frequency.clamp(clip_freq_min, clip_freq_max);
    let end_frequency = end_frequency.clamp(clip_freq_min, clip_freq_max);
    let dx = ((end_time - start_time) * pixels_per_time).abs() as f32;
    let dy = ((end_frequency - start_frequency) * pixels_per_frequency).abs() as f32;
    if dx < BOX_SELECT_AXIS_EPSILON_PX && dy < BOX_SELECT_AXIS_EPSILON_PX {
        return None;
    }
    let height_only = dx < BOX_SELECT_AXIS_EPSILON_PX;
    let width_only = dy < BOX_SELECT_AXIS_EPSILON_PX;
    let time_range = if height_only {
        None
    } else {
        Some((start_time.min(end_time), start_time.max(end_time)))
    };
    let frequency_range = if width_only {
        None
    } else {
        Some((
            start_frequency.min(end_frequency),
            start_frequency.max(end_frequency),
        ))
    };
    Some((time_range, frequency_range))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_direction_controls_enclosure() {
        let down_right =
            box_selection_from_document_corners(0.0, 100.0, 1.0, 90.0, 100.0, 1.0).unwrap();
        assert!(down_right.fully_inside);
        assert_eq!(down_right.time_range, Some((0.0, 1.0)));
        assert_eq!(down_right.frequency_range, Some((90.0, 100.0)));

        let up_left =
            box_selection_from_document_corners(1.0, 90.0, 0.0, 100.0, 100.0, 1.0).unwrap();
        assert!(!up_left.fully_inside);
    }

    #[test]
    fn narrow_axis_ignores_the_other_axis() {
        // Vertical drag: time range is ignored, frequency is bounded.
        let vertical =
            box_selection_from_document_corners(1.0, 100.0, 1.001, 90.0, 100.0, 1.0).unwrap();
        assert_eq!(vertical.time_range, None);
        assert!(vertical.frequency_range.is_some());
        // Dragging down encloses; dragging up touches.
        assert!(vertical.fully_inside);
        let vertical_up =
            box_selection_from_document_corners(1.0, 90.0, 1.001, 100.0, 100.0, 1.0).unwrap();
        assert!(!vertical_up.fully_inside);

        // Horizontal drag: frequency range is ignored, time is bounded.
        let horizontal =
            box_selection_from_document_corners(0.0, 100.0, 1.0, 100.01, 100.0, 1.0).unwrap();
        assert_eq!(horizontal.frequency_range, None);
        assert!(horizontal.time_range.is_some());
        assert!(horizontal.fully_inside);
        let horizontal_left =
            box_selection_from_document_corners(1.0, 100.0, 0.0, 100.01, 100.0, 1.0).unwrap();
        assert!(!horizontal_left.fully_inside);
    }

    #[test]
    fn enclosure_requires_full_containment_and_touch_requires_overlap() {
        let box_sel = BoxSelection {
            time_range: Some((1.0, 2.0)),
            frequency_range: Some((100.0, 200.0)),
            fully_inside: true,
        };
        assert!(clip_matches_box(1.0, 2.0, 100.0, 200.0, box_sel));
        assert!(!clip_matches_box(0.5, 2.0, 100.0, 200.0, box_sel));

        let touch = BoxSelection {
            fully_inside: false,
            ..box_sel
        };
        assert!(clip_matches_box(0.5, 1.0, 150.0, 250.0, touch));
        assert!(!clip_matches_box(0.0, 0.5, 100.0, 200.0, touch));
    }
}
