use egui::epaint::MarginF32;
use egui::vec2;
use sdr::analysis::Analysis;
use sdr::band_info::BandsInfo;
use sdr::channel_plan::ChannelPlanCatalog;
use sdr::document::{ActiveDocument, ClipDescriptor};
use sdr::document_graphics::DocumentGraphics;
use sdr::format::{format_freq, format_freq_fixed, format_time};
use sdr::hardware::HardwareParams;
use sdr::processor_graphics::ProcessorGraphics;
use sdr::ui::{Viewport, paint_elided_text};
use std::sync::Arc;

use sdr::core::LOOP_LENGTH;

const SCROLL_SPEED: f32 = 1.0;
const WHEEL_ZOOM_SPEED: f32 = 1.0;
const DRAG_ZOOM_SPEED: f32 = 1.01;
const TARGET_GRIDLINE_SEPARATION: f32 = 40.;

const AVAILABLE_FREQUENCY_GRIDLINES: [f64; 15] = [
    1e2, 5e2, 1e3, 5e3, 1e4, 5e4, 1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9,
];
const AVAILABLE_TIME_GRIDLINES: [f64; 15] = [
    1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1., 5., 10., 30., 60., 300., 600., 1800., 3600.,
];

/// Width of the band/allocation bars in the left margin.
const BAR_WIDTH: f32 = 14.;
/// Width of an RX-stream bar. Wide enough to draw a response curve.
const RX_STREAM_BAR_WIDTH: f32 = 56.;
/// Distance from the figure's left edge to the RX-stream bar's left edge.
const RX_STREAM_BAR_OFFSET: f32 = 160.;
/// Distance from the figure's left edge to the band bars.
const BAND_BAR_OFFSET: f32 = 198.;
/// Distance from the figure's left edge to the allocation bars.
const ALLOCATION_BAR_OFFSET: f32 = 180.;
/// Left margin reserved for gridline labels, RX-stream bars, and band bars.
const LEFT_MARGIN: f32 = 210.;
/// Pointer distance from an edge, in pixels, that counts as grabbing it.
const RX_STREAM_HANDLE_TOLERANCE: f32 = 5.;

/// Side effects the canvas asks its host to apply after the frame. Keeping
/// them in one value lets the canvas add more without widening its argument
/// list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanvasOutput {
    /// The document changed and the core generation should be bumped.
    pub document_changed: bool,
    /// The user asked to open the clip spectrogram settings overlay.
    pub open_clip_settings: bool,
}

/// Which stream parameter an RX-stream drag edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxStreamDragKind {
    /// Interior drag: move the center frequency.
    Frequency,
    /// Outer bar edge: resize the sample rate symmetrically.
    SampleRate { top: bool },
    /// Filter-curve edge: resize the bandwidth symmetrically.
    Bandwidth { top: bool },
}

/// The edge or region of an RX-stream bar under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxStreamHit {
    SampleRateTop,
    SampleRateBottom,
    BandwidthTop,
    BandwidthBottom,
    Interior,
}

impl RxStreamHit {
    fn drag_kind(self) -> RxStreamDragKind {
        match self {
            Self::SampleRateTop => RxStreamDragKind::SampleRate { top: true },
            Self::SampleRateBottom => RxStreamDragKind::SampleRate { top: false },
            Self::BandwidthTop => RxStreamDragKind::Bandwidth { top: true },
            Self::BandwidthBottom => RxStreamDragKind::Bandwidth { top: false },
            Self::Interior => RxStreamDragKind::Frequency,
        }
    }
}

#[derive(Clone)]
struct RxStreamDragState {
    device_id: String,
    channel_idx: usize,
    kind: RxStreamDragKind,
    proposed_frequency: f64,
    proposed_sample_rate: f64,
    proposed_bandwidth: Option<f64>,
}

/// Screen Y of a frequency, relative to the figure's top edge.
fn rx_frequency_to_y(figure_top: f32, viewport: &Viewport, frequency: f64) -> f32 {
    figure_top + viewport.screen_space_y(frequency)
}

/// The bar spans the stream's sample-rate range, centered on its frequency.
fn rx_stream_bar_rect(
    figure_top: f32,
    viewport: &Viewport,
    center: f64,
    sample_rate: f64,
    left: f32,
    width: f32,
) -> egui::Rect {
    let half = 0.5 * sample_rate.abs();
    egui::Rect::from_min_max(
        egui::pos2(left, rx_frequency_to_y(figure_top, viewport, center + half)),
        egui::pos2(
            left + width,
            rx_frequency_to_y(figure_top, viewport, center - half),
        ),
    )
}

/// The filter passband spans the configured bandwidth, centered on frequency.
fn rx_stream_passband_edges(
    figure_top: f32,
    viewport: &Viewport,
    center: f64,
    bandwidth: f64,
) -> (f32, f32) {
    let half = 0.5 * bandwidth.abs();
    (
        rx_frequency_to_y(figure_top, viewport, center + half),
        rx_frequency_to_y(figure_top, viewport, center - half),
    )
}

/// Pick the drag target for a pointer at `y`. Outer sample-rate edges win
/// over bandwidth edges when both are within tolerance, and the top edge wins
/// over the bottom when the bar is shorter than the tolerance.
fn rx_stream_hit(
    y: f32,
    bar: egui::Rect,
    passband: Option<(f32, f32)>,
    tolerance: f32,
) -> RxStreamHit {
    if (y - bar.top()).abs() <= tolerance {
        RxStreamHit::SampleRateTop
    } else if (y - bar.bottom()).abs() <= tolerance {
        RxStreamHit::SampleRateBottom
    } else if let Some((top, bottom)) = passband {
        if (y - top).abs() <= tolerance {
            RxStreamHit::BandwidthTop
        } else if (y - bottom).abs() <= tolerance {
            RxStreamHit::BandwidthBottom
        } else {
            RxStreamHit::Interior
        }
    } else {
        RxStreamHit::Interior
    }
}

/// Clamp to `min..=max`, tolerating reversed or non-finite bounds.
fn clamp_to_range(value: f64, min: f64, max: f64) -> f64 {
    if !value.is_finite() {
        return min;
    }
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    value.clamp(lo, hi)
}

/// Resize a span symmetrically about the center. `delta_frequency` is the
/// pointer's frequency movement (positive upward); either edge moves half the
/// span, so the span changes by twice that.
fn resize_span_symmetrically(
    value: f64,
    delta_frequency: f64,
    top: bool,
    min: f64,
    max: f64,
) -> f64 {
    let signed = if top {
        delta_frequency
    } else {
        -delta_frequency
    };
    clamp_to_range(value + 2.0 * signed, min, max)
}

/// Bandwidth may never exceed the sample rate, even when the configured
/// maximum would allow it.
fn clamp_bandwidth(value: f64, min: f64, max: f64, sample_rate: f64) -> f64 {
    let upper = max.min(sample_rate.abs());
    let lower = min.min(upper);
    clamp_to_range(value, lower, upper)
}

/// Screen-pixel movement required before the drag axis is chosen.
const CLIP_DRAG_DEAD_ZONE_PX: f32 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragAxis {
    Time,
    Frequency,
}

impl DragAxis {
    fn label(self) -> &'static str {
        match self {
            DragAxis::Time => "Δ time (s):",
            DragAxis::Frequency => "Δ frequency (Hz):",
        }
    }

    fn cursor(self) -> egui::CursorIcon {
        match self {
            DragAxis::Time => egui::CursorIcon::ResizeHorizontal,
            DragAxis::Frequency => egui::CursorIcon::ResizeVertical,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragPhase {
    /// The primary button is still down; pointer movement drives the delta.
    Dragging,
    /// The pointer was released; the popup stays open and the numeric field
    /// drives the delta until the drag is accepted or rejected.
    Editing,
}

#[derive(Clone, Debug)]
struct ClipDragState {
    clip_id: usize,
    /// Document epoch the drag started in. A drag from a replaced document is
    /// discarded instead of applying its delta to whichever new clip reuses
    /// the old id.
    document_epoch: u64,
    /// Descriptor as it was when the drag started. The document is never
    /// mutated until commit.
    original: ClipDescriptor,
    /// Pointer position where the primary press started.
    press_pos: egui::Pos2,
    axis: Option<DragAxis>,
    /// Signed delta in document units on the locked axis.
    delta: f64,
    phase: DragPhase,
    /// Numeric editor contents.
    text: String,
    /// The numeric field currently holds text that is not a finite number.
    invalid: bool,
    /// Where the popup should be drawn (last pointer position while dragging).
    anchor: egui::Pos2,
    focus_requested: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragPopupOutcome {
    None,
    Accept,
    Reject,
    /// A press outside the popup was consumed and should commit.
    ClickAway,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragCommitDecision {
    NoOp,
    Apply,
}

/// Choose the drag axis from the total screen-space delta since the press.
/// The dead zone keeps a click from choosing an axis; once outside it, the
/// dominant screen axis wins. The caller keeps the first result for the rest
/// of the drag, so direction changes cannot switch axes.
fn axis_for_drag(total: egui::Vec2) -> Option<DragAxis> {
    if total.length() < CLIP_DRAG_DEAD_ZONE_PX {
        return None;
    }
    if total.x.abs() >= total.y.abs() {
        Some(DragAxis::Time)
    } else {
        Some(DragAxis::Frequency)
    }
}

/// Convert total pointer movement into document units for one axis.
fn drag_delta_for_axis(axis: DragAxis, total: egui::Vec2, scale_x: f64, scale_y: f64) -> f64 {
    match axis {
        DragAxis::Time => total.x as f64 / scale_x,
        // The frequency axis is drawn bottom-up, so upward movement is
        // positive frequency.
        DragAxis::Frequency => -(total.y as f64) / scale_y,
    }
}

/// Copy `original` with only the locked axis moved. The other field is left
/// bit-for-bit unchanged.
fn preview_descriptor(original: &ClipDescriptor, axis: DragAxis, delta: f64) -> ClipDescriptor {
    let mut preview = original.clone();
    match axis {
        DragAxis::Time => preview.reference_time += delta,
        DragAxis::Frequency => preview.frequency += delta,
    }
    preview
}

fn parse_drag_delta(text: &str) -> Option<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

/// A commit is a no-op when there is no locked axis, the input is invalid or
/// non-finite, or the delta is exactly zero (which must not touch the document
/// or restart analysis).
fn drag_commit_decision(state: &ClipDragState) -> DragCommitDecision {
    if state.invalid || state.axis.is_none() || !state.delta.is_finite() || state.delta == 0.0 {
        DragCommitDecision::NoOp
    } else {
        DragCommitDecision::Apply
    }
}

/// Whether a new clip drag may start. Drags are modal (one popup at a time)
/// and unavailable during playback/recording or for active clips.
fn can_start_clip_drag(
    drag_open: bool,
    playback_enabled: bool,
    clip_active: bool,
    owns_press: bool,
) -> bool {
    !drag_open && !playback_enabled && !clip_active && owns_press
}

fn format_drag_delta(delta: f64) -> String {
    let mut text = format!("{delta:.6}");
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    if text == "-0" {
        text = "0".to_string();
    }
    text
}

/// Draw the pointer-following delta editor. The popup is on the tooltip layer,
/// above the canvas backdrop, so its own widgets keep pointer priority.
fn clip_drag_popup(
    ui: &mut egui::Ui,
    canvas_rect: egui::Rect,
    state: &mut ClipDragState,
) -> DragPopupOutcome {
    let Some(axis) = state.axis else {
        return DragPopupOutcome::None;
    };

    let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));

    let popup_id = ui.scope_id().with(("clip_drag_popup", state.clip_id));
    let text_id = ui.scope_id().with(("clip_drag_popup_text", state.clip_id));
    let mut accept = false;
    let mut cancel = false;
    let mut lost_focus = false;

    let area_response = egui::Area::new(popup_id)
        .order(egui::Order::Tooltip)
        .fixed_pos(state.anchor + egui::vec2(16.0, 16.0))
        .constrain_to(canvas_rect)
        .show(ui.ctx(), |ui| {
            ui.horizontal(|ui| {
                ui.label(axis.label());
                let response = ui.add(
                    egui::TextEdit::singleline(&mut state.text)
                        .id(text_id)
                        .desired_width(110.0),
                );
                if !state.focus_requested {
                    response.request_focus();
                    state.focus_requested = true;
                }
                if response.changed() {
                    match parse_drag_delta(&state.text) {
                        Some(value) => {
                            state.delta = value;
                            state.invalid = false;
                        }
                        None => state.invalid = true,
                    }
                }
                lost_focus = response.lost_focus();
                accept = ui.button("Apply").clicked();
                cancel = ui.button("Cancel").clicked();
            });
            if state.invalid {
                ui.colored_label(ui.visuals().error_fg_color, "Enter a finite number.");
            }
        });

    // Defocus commits, but only when the pointer genuinely left the popup.
    // Clicking the popup's own label is not a click-away.
    let pointer_outside = ui
        .input(|i| i.pointer.interact_pos())
        .is_none_or(|pos| !area_response.response.rect.contains(pos));

    if escape || cancel {
        DragPopupOutcome::Reject
    } else if accept || enter || (lost_focus && pointer_outside) {
        DragPopupOutcome::Accept
    } else {
        DragPopupOutcome::None
    }
}

/// The descriptor a commit would write, or `None` when the drag is a no-op
/// (zero delta, invalid input, or no locked axis). This keeps the zero-delta
/// rule testable without a document or GPU analysis.
fn drag_commit_value(state: &ClipDragState) -> Option<ClipDescriptor> {
    if drag_commit_decision(state) != DragCommitDecision::Apply {
        return None;
    }
    let axis = state.axis?;
    let preview = preview_descriptor(&state.original, axis, state.delta);
    if !preview.reference_time.is_finite() || !preview.frequency.is_finite() {
        return None;
    }
    Some(preview)
}

/// Delete the selected clips that are not actively recording and report
/// whether anything was removed. `delete_selection` skips active clips and
/// keeps them selected, so it owns the decision of what may be removed.
fn delete_selected_clips(
    document: &mut ActiveDocument,
    document_graphics: &mut DocumentGraphics,
) -> bool {
    document.delete_selection(&mut document_graphics.selected)
}

/// Apply the drag's proposed descriptor exactly once. Returns whether the
/// document changed. A zero delta, invalid input, or a vanished clip is a
/// no-op and must not invalidate analysis.
fn commit_clip_drag(
    document: &mut ActiveDocument,
    analysis: &mut Analysis,
    state: &ClipDragState,
) -> bool {
    let Some(preview) = drag_commit_value(state) else {
        return false;
    };
    let Some(axis) = state.axis else {
        return false;
    };
    let Some(clip) = document.document.clips.get_mut(&state.clip_id) else {
        return false;
    };
    match axis {
        DragAxis::Time => Arc::make_mut(clip).descriptor.reference_time = preview.reference_time,
        DragAxis::Frequency => Arc::make_mut(clip).descriptor.frequency = preview.frequency,
    }
    // Stop stale processing now so the worker does not finish old work before
    // the next core tick forwards the changed document. This happens once, on
    // commit, never during the preview.
    analysis.invalidate("clip drag committed");
    true
}

/// Per-axis scale factors for right-drag zoom. The vertical factor is inverted
/// because the frequency axis is drawn bottom-up, so an upward drag zooms in
/// like matplotlib.
fn drag_zoom_factors(drag: egui::Vec2) -> (f64, f64) {
    (
        DRAG_ZOOM_SPEED.powf(drag.x) as f64,
        DRAG_ZOOM_SPEED.powf(-drag.y) as f64,
    )
}

/// Apply one zoom factor around `anchor`, in canvas coordinates.
///
/// Scaling moves `translation` so that the content under `anchor` stays put:
/// with `canvas = content * scale + translation`, the new translation is
/// `anchor - (anchor - translation) * (new_scale / old_scale)`.
fn zoom_around_anchor(
    viewport: &mut Viewport,
    zoom: f64,
    anchor: egui::Vec2,
    min_scale: egui::Vec2,
    max_zoom: f32,
) {
    let old_scale_x = viewport.scale_x;
    let old_scale_y = viewport.scale_y;
    viewport.scale_x =
        (viewport.scale_x * zoom).clamp(min_scale.x as f64, (min_scale.x * max_zoom) as f64);
    viewport.scale_y =
        (viewport.scale_y * zoom).clamp(min_scale.y as f64, (min_scale.y * max_zoom) as f64);
    viewport.translation_x = anchor.x as f64
        - (anchor.x as f64 - viewport.translation_x) * (viewport.scale_x / old_scale_x);
    viewport.translation_y = anchor.y as f64
        - (anchor.y as f64 - viewport.translation_y) * (viewport.scale_y / old_scale_y);
}

pub fn ui(
    ui: &mut egui::Ui,
    viewport: &mut Viewport,
    document: &mut ActiveDocument,
    document_graphics: &mut DocumentGraphics,
    analysis: &mut Analysis,
    playhead: &mut f64,
    dt: f64,
    hardware_params: &mut HardwareParams,
    bands_info: &BandsInfo,
    channels: &ChannelPlanCatalog,
    playback_enabled: bool,
    loop_active: bool,
    scroll_to_playhead: bool,
    processor_graphics: &mut ProcessorGraphics,
    document_epoch: u64,
) -> CanvasOutput {
    let mut document_changed = false;
    let mut open_clip_settings = false;
    let highest_freq = bands_info.highest_freq;

    let ui_size = ui.available_size();
    let (ui_rect, ui_response) = ui.allocate_exact_size(ui_size, egui::Sense::click_and_drag());

    let figure_rect = ui_rect
        + MarginF32 {
            left: -LEFT_MARGIN,
            right: 0.,
            top: -40.,
            bottom: -12.,
        };

    // Define timeline region (above figure)
    let timeline_rect = egui::Rect::from_min_max(
        egui::pos2(figure_rect.left(), ui_rect.top()),
        egui::pos2(figure_rect.right(), figure_rect.top()),
    );
    let timeline_response = ui
        .allocate_rect(timeline_rect, egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::Text);

    // Allocate the figure region
    let figure_response = ui.allocate_rect(figure_rect, egui::Sense::click());

    let figure_size = figure_rect.size();
    let min_scale_y = figure_size.y / highest_freq as f32;
    let min_scale_x = if loop_active {
        // When loop mode is active, set min_scale_x so the entire loop fits in the viewport
        figure_size.x / LOOP_LENGTH as f32
    } else {
        min_scale_y * 1e6 // Difference in dynamic range between default scales of X and Y axes
    };
    let min_scale = vec2(min_scale_x, min_scale_y);
    let max_zoom = 1e9;

    // Sticky viewport tracking for loop mode
    let sticky_viewport_id = ui.scope_id().with("sticky_viewport_translation");
    let prev_translation_x: Option<f64> = ui
        .ctx()
        .memory_mut(|m| *m.data.get_temp_mut_or_default(sticky_viewport_id));

    // Handle scroll and zoom
    if ui.rect_contains_pointer(ui_rect) {
        let (scroll_delta, zoom_delta, pointer_pos, multi_touch_active) = ui.input(|i| {
            (
                i.smooth_scroll_delta,
                i.zoom_delta(),
                i.pointer.latest_pos(),
                i.multi_touch().is_some(),
            )
        });

        // Ctrl + scroll wheel: zoom. `zoom_delta()` reports the pinch factor
        // during a multi-touch gesture, which the multi-touch block below
        // applies with a gesture-center anchor, so skip it here.
        if zoom_delta != 1.0 && !multi_touch_active {
            let old_scale_x = viewport.scale_x;
            let old_scale_y = viewport.scale_y;
            let zoom = zoom_delta.powf(WHEEL_ZOOM_SPEED) as f64;
            viewport.scale_x *= zoom;
            viewport.scale_y *= zoom;
            viewport.scale_x = viewport
                .scale_x
                .clamp(min_scale.x as f64, (min_scale.x * max_zoom) as f64);
            viewport.scale_y = viewport
                .scale_y
                .clamp(min_scale.y as f64, (min_scale.y * max_zoom) as f64);

            // Keep pointer position stationary
            if let Some(pointer_pos) = pointer_pos {
                let pointer_canvas = pointer_pos - figure_rect.min;
                // Don't adjust translation_x if we are in "sticky" mode--
                // this should keep us in sticky mode
                if prev_translation_x.is_none() {
                    viewport.translation_x = pointer_canvas.x as f64
                        - (pointer_canvas.x as f64 - viewport.translation_x)
                            * (viewport.scale_x / old_scale_x);
                }
                viewport.translation_y = pointer_canvas.y as f64
                    - (pointer_canvas.y as f64 - viewport.translation_y)
                        * (viewport.scale_y / old_scale_y);
            }
        }
        // Regular scroll: pan the canvas
        viewport.translation_x += (scroll_delta.x * SCROLL_SPEED) as f64;
        viewport.translation_y += (scroll_delta.y * SCROLL_SPEED) as f64;
    }

    // Handle middle mouse button drag for panning
    if ui_response.dragged_by(egui::PointerButton::Middle) {
        let drag = ui_response.drag_delta();
        viewport.translation_x += drag.x as f64;
        viewport.translation_y += drag.y as f64;
    }

    // Handle right mouse button drag for zooming
    if ui_response.dragged_by(egui::PointerButton::Secondary) {
        let pointer_pos = ui.input(|i| i.pointer.latest_pos());
        let drag = ui_response.drag_delta();
        let old_scale_x = viewport.scale_x;
        let old_scale_y = viewport.scale_y;
        let (zoom_x, zoom_y) = drag_zoom_factors(drag);
        viewport.scale_x *= zoom_x;
        viewport.scale_y *= zoom_y;
        viewport.scale_x = viewport
            .scale_x
            .clamp(min_scale.x as f64, (min_scale.x * max_zoom) as f64);
        viewport.scale_y = viewport
            .scale_y
            .clamp(min_scale.y as f64, (min_scale.y * max_zoom) as f64);
        // Keep pointer position stationary
        if let Some(pointer_pos) = pointer_pos {
            let pointer_canvas = pointer_pos - figure_rect.min;
            viewport.translation_x = pointer_canvas.x as f64
                - (pointer_canvas.x as f64 - viewport.translation_x)
                    * (viewport.scale_x / old_scale_x);
            viewport.translation_y = pointer_canvas.y as f64
                - (pointer_canvas.y as f64 - viewport.translation_y)
                    * (viewport.scale_y / old_scale_y);
        }
    }

    // Handle multi-touch gestures
    if let Some(multi_touch) = ui.input(|i| i.multi_touch()) {
        // Pinch to zoom, anchored on the centroid of the active touches.
        if multi_touch.zoom_delta != 1.0 {
            let gesture_center = multi_touch.center_pos - figure_rect.min;
            zoom_around_anchor(
                viewport,
                multi_touch.zoom_delta as f64,
                gesture_center,
                min_scale,
                max_zoom,
            );
        }

        // Two-finger pan
        viewport.translation_x += multi_touch.translation_delta.x as f64;
        viewport.translation_y += multi_touch.translation_delta.y as f64;
    }

    //let max_translation_x =
    //    (viewport.scale_x * overall_size.x as f64 - figure_size.x as f64).max(0.0);
    let max_translation_y = (viewport.scale_y * highest_freq - figure_size.y as f64).max(0.0);
    let offset_y = figure_size.y as f64;

    // Clamp translation_x in loop mode to keep viewport within loop window
    let new_translation_x = if loop_active {
        let loop_start_time = *playhead - LOOP_LENGTH;
        let loop_end_time = *playhead;

        let min_translation_x = -viewport.scale_x * loop_end_time + figure_size.x as f64;
        let max_translation_x = -viewport.scale_x * loop_start_time;
        let max_translation_x = max_translation_x.max(min_translation_x);

        // Check if we should stick to the right edge
        if let Some(prev_translation_x) = prev_translation_x {
            if viewport.translation_x <= prev_translation_x {
                // User hasn't moved (or has moved right) since last frame, stick to current min_translation_x
                viewport.translation_x = min_translation_x;
            }
        }

        let unclamped_translation_x = viewport.translation_x;
        viewport.translation_x = viewport
            .translation_x
            .clamp(min_translation_x, max_translation_x);

        // Store sticky state if we got clamped to min_translation_x
        if unclamped_translation_x <= min_translation_x {
            Some(viewport.translation_x)
        } else {
            None
        }
    } else {
        None
    };

    // Store sticky translation state in egui memory
    ui.ctx().memory_mut(|m| {
        m.data.insert_temp(sticky_viewport_id, new_translation_x);
    });

    // Scroll to playhead if requested
    if scroll_to_playhead {
        let playhead_x = viewport.scale_x * *playhead;
        let viewport_left = -viewport.translation_x;
        let viewport_right = viewport_left + figure_size.x as f64;

        // If playhead is offscreen to the left, left-align it
        if playhead_x < viewport_left {
            viewport.translation_x = -playhead_x;
        }
        // If playhead is offscreen to the right, right-align it
        else if playhead_x > viewport_right {
            viewport.translation_x = -(playhead_x - figure_size.x as f64);
        }
    }

    viewport.translation_y = viewport
        .translation_y
        .clamp(offset_y, max_translation_y + offset_y);

    let painter = ui.painter().with_clip_rect(ui_rect);
    let figure_painter = ui.painter().with_clip_rect(figure_rect.expand(2.));
    let gridline_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
    let gridline_text_color = ui.visuals().widgets.noninteractive.fg_stroke.color;

    // X-axis gridlines
    {
        let target_gridline_period = TARGET_GRIDLINE_SEPARATION as f64 / viewport.scale_x;
        let i = AVAILABLE_TIME_GRIDLINES
            .partition_point(|&period| period < target_gridline_period as f64);
        let i = i.min(AVAILABLE_TIME_GRIDLINES.len() - 1);
        let period = AVAILABLE_TIME_GRIDLINES[i];
        let precision = period.log10() as i32;
        let left = (viewport.canvas_x(0.) as f64 / period).ceil() as i32;
        let right = (viewport.canvas_x(figure_rect.width()) as f64 / period).floor() as i32;

        for i in left..=right {
            let val = i as f64 * period;
            let x = figure_rect.left() + viewport.screen_space_x(val);

            painter.text(
                egui::pos2(x, figure_rect.top() - 22.),
                egui::Align2::CENTER_BOTTOM,
                format_time(val, precision),
                egui::FontId::proportional(12.),
                gridline_text_color,
            );

            painter.vline(x, figure_rect.top()..=figure_rect.bottom(), gridline_stroke);
        }
    }
    // Y-axis gridlines
    {
        let target_gridline_period = TARGET_GRIDLINE_SEPARATION as f64 / viewport.scale_y;
        let i = AVAILABLE_FREQUENCY_GRIDLINES
            .partition_point(|&period| period < target_gridline_period as f64);
        let i = i.min(AVAILABLE_FREQUENCY_GRIDLINES.len() - 1);
        let period = AVAILABLE_FREQUENCY_GRIDLINES[i];
        let precision = period.log10() as i32;

        let max_freq = viewport.canvas_y(0.);
        let min_freq = viewport.canvas_y(figure_rect.height());

        let bottom = (min_freq / period).ceil() as i32;
        let top = (max_freq / period).floor() as i32;

        for i in bottom..=top {
            let val = i as f64 * period;
            let y = figure_rect.top() + viewport.screen_space_y(val);

            painter.text(
                egui::pos2(figure_rect.left() - 18., y),
                egui::Align2::RIGHT_CENTER,
                format_freq(val, precision),
                egui::FontId::proportional(12.),
                gridline_text_color,
            );

            painter.hline(figure_rect.left()..=figure_rect.right(), y, gridline_stroke);
        }
    }

    // RX Streams
    for (device_id, device_params) in &mut hardware_params.devices {
        for (channel_idx, rx_channel_params) in device_params.rx_streams.iter_mut().enumerate() {
            let (Some(current_freq), Some(sample_rate)) =
                (rx_channel_params.frequency, rx_channel_params.sample_rate)
            else {
                continue;
            };
            let min_sample_rate = rx_channel_params.sample_rate_min;
            let max_sample_rate = rx_channel_params.sample_rate_max;
            let min_bandwidth = rx_channel_params.bandwidth_min;
            let max_bandwidth = rx_channel_params.bandwidth_max;
            let bandwidth = rx_channel_params
                .bandwidth
                .map(|bw| clamp_bandwidth(bw, min_bandwidth, max_bandwidth, sample_rate));

            let rect_left = figure_rect.left() - RX_STREAM_BAR_OFFSET;
            let rect = rx_stream_bar_rect(
                figure_rect.top(),
                viewport,
                current_freq,
                sample_rate,
                rect_left,
                RX_STREAM_BAR_WIDTH,
            );
            let passband = bandwidth
                .map(|bw| rx_stream_passband_edges(figure_rect.top(), viewport, current_freq, bw));

            let response = ui
                .allocate_rect(rect, egui::Sense::click_and_drag())
                .on_hover_cursor(egui::CursorIcon::ResizeVertical);
            let visuals = ui.visuals().widgets.style(&response);

            // Draw the bar frame and label.
            painter.rect(
                rect,
                visuals.corner_radius,
                visuals.bg_fill,
                visuals.fg_stroke,
                egui::StrokeKind::Outside,
            );

            paint_elided_text(
                &painter,
                rect.intersect(ui_rect),
                format!("{} RX stream {}", device_id, channel_idx),
                egui::FontId::proportional(12.),
                visuals.fg_stroke.color,
                true,
                true,
            );

            response.clone().on_hover_text(format!(
                "{device_id} RX stream {channel_idx}\n\
                 Center: {}\n\
                 Sample rate: {}\n\
                 Bandwidth: {}",
                format_freq_fixed(current_freq, 3),
                format_freq_fixed(sample_rate, 3),
                bandwidth
                    .map(|bw| format_freq_fixed(bw, 3))
                    .unwrap_or_else(|| "n/a".to_string()),
            ));

            // Filter response: a flat passband with triangular skirts. This is
            // a visualization of the configured bandwidth, not the DSP
            // response. Clipped to the bar, which already spans the
            // sample-rate range.
            let bar_painter = painter.with_clip_rect(rect.intersect(ui_rect));
            let curve_fill = ui.visuals().selection.bg_fill;
            if let Some((pass_top, pass_bottom)) = passband
                && pass_bottom - pass_top >= 0.5
            {
                let curve_left = rect.left() + 1.0;
                let curve_right = rect.right() - 1.0;
                bar_painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::pos2(curve_left, pass_top),
                        egui::pos2(curve_right, pass_bottom),
                    ),
                    0.0,
                    curve_fill,
                );

                let skirt = ((pass_bottom - pass_top) * 0.35).clamp(1.0, 12.0);
                let top_end = (pass_top - skirt).max(rect.top());
                if pass_top > rect.top() + 0.5 {
                    bar_painter.add(egui::Shape::convex_polygon(
                        vec![
                            egui::pos2(curve_right, pass_top),
                            egui::pos2(curve_left, top_end),
                            egui::pos2(curve_left, pass_top),
                        ],
                        curve_fill,
                        egui::Stroke::NONE,
                    ));
                }
                let bottom_end = (pass_bottom + skirt).min(rect.bottom());
                if pass_bottom < rect.bottom() - 0.5 {
                    bar_painter.add(egui::Shape::convex_polygon(
                        vec![
                            egui::pos2(curve_right, pass_bottom),
                            egui::pos2(curve_left, bottom_end),
                            egui::pos2(curve_left, pass_bottom),
                        ],
                        curve_fill,
                        egui::Stroke::NONE,
                    ));
                }
            }

            // Get RX stream drag state from egui memory
            let drag_state_id = ui.scope_id().with("rx_stream_drag_state");
            let mut drag_state: Option<RxStreamDragState> = ui.ctx().memory_mut(|m| {
                m.data
                    .get_temp::<Option<RxStreamDragState>>(drag_state_id)
                    .flatten()
                    .clone()
            });

            let hover_hit = response
                .hover_pos()
                .map(|pos| rx_stream_hit(pos.y, rect, passband, RX_STREAM_HANDLE_TOLERANCE));
            let active_kind = drag_state
                .as_ref()
                .filter(|state| &state.device_id == device_id && state.channel_idx == channel_idx)
                .map(|state| state.kind);
            let highlight_kind = active_kind.or(hover_hit.map(RxStreamHit::drag_kind));

            // Outer edges resize the sample rate.
            let outer_width = if matches!(highlight_kind, Some(RxStreamDragKind::SampleRate { .. }))
            {
                3.0
            } else {
                2.0
            };
            let outer_stroke = egui::Stroke::new(outer_width, visuals.fg_stroke.color);
            bar_painter.hline(rect.x_range(), rect.top(), outer_stroke);
            bar_painter.hline(rect.x_range(), rect.bottom(), outer_stroke);

            // Filter edges resize the bandwidth.
            if let Some((pass_top, pass_bottom)) = passband {
                let filter_width =
                    if matches!(highlight_kind, Some(RxStreamDragKind::Bandwidth { .. })) {
                        3.0
                    } else {
                        2.0
                    };
                let filter_stroke =
                    egui::Stroke::new(filter_width, ui.visuals().selection.stroke.color);
                bar_painter.hline(rect.x_range(), pass_top, filter_stroke);
                bar_painter.hline(rect.x_range(), pass_bottom, filter_stroke);
            }

            // Recording and playback both disable stream edits; a drag in
            // progress is discarded without committing.
            if playback_enabled {
                drag_state = None;
            } else if response.drag_started() {
                let hit = response
                    .interact_pointer_pos()
                    .map(|pos| rx_stream_hit(pos.y, rect, passband, RX_STREAM_HANDLE_TOLERANCE))
                    .unwrap_or(RxStreamHit::Interior);
                drag_state = Some(RxStreamDragState {
                    device_id: device_id.clone(),
                    channel_idx,
                    kind: hit.drag_kind(),
                    proposed_frequency: current_freq,
                    proposed_sample_rate: sample_rate,
                    proposed_bandwidth: bandwidth,
                });

                // Store drag state back to egui memory
                ui.ctx().memory_mut(|m| {
                    m.data.insert_temp(drag_state_id, drag_state.clone());
                });
            }

            // Handle active drag
            if let Some(ref mut state) = drag_state
                && &state.device_id == device_id
                && state.channel_idx == channel_idx
            {
                if response.dragged() {
                    // Y axis is flipped, so an upward drag is positive.
                    let drag = response.drag_delta();
                    let freq_delta = -drag.y as f64 / viewport.scale_y;
                    match state.kind {
                        RxStreamDragKind::Frequency => {
                            state.proposed_frequency += freq_delta;
                        }
                        RxStreamDragKind::SampleRate { top } => {
                            let sample_rate = resize_span_symmetrically(
                                state.proposed_sample_rate,
                                freq_delta,
                                top,
                                min_sample_rate,
                                max_sample_rate,
                            );
                            state.proposed_sample_rate = sample_rate;
                            let bandwidth = state.proposed_bandwidth;
                            state.proposed_bandwidth = bandwidth.map(|bw| {
                                clamp_bandwidth(bw, min_bandwidth, max_bandwidth, sample_rate)
                            });
                        }
                        RxStreamDragKind::Bandwidth { top } => {
                            let bandwidth = state.proposed_bandwidth;
                            let sample_rate = state.proposed_sample_rate;
                            state.proposed_bandwidth = bandwidth.map(|bw| {
                                let resized = resize_span_symmetrically(
                                    bw,
                                    freq_delta,
                                    top,
                                    min_bandwidth,
                                    max_bandwidth,
                                );
                                clamp_bandwidth(resized, min_bandwidth, max_bandwidth, sample_rate)
                            });
                        }
                    }
                }

                // Draw a preview of the proposed geometry.
                let ghost_rect = rx_stream_bar_rect(
                    figure_rect.top(),
                    viewport,
                    state.proposed_frequency,
                    state.proposed_sample_rate,
                    rect_left,
                    RX_STREAM_BAR_WIDTH,
                );
                painter.rect_stroke(
                    ghost_rect,
                    visuals.corner_radius,
                    egui::Stroke::new(1.5, egui::Color32::WHITE),
                    egui::StrokeKind::Outside,
                );
                if let Some(proposed_bandwidth) = state.proposed_bandwidth {
                    let (ghost_top, ghost_bottom) = rx_stream_passband_edges(
                        figure_rect.top(),
                        viewport,
                        state.proposed_frequency,
                        proposed_bandwidth,
                    );
                    let ghost_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
                    painter.hline(ghost_rect.x_range(), ghost_top, ghost_stroke);
                    painter.hline(ghost_rect.x_range(), ghost_bottom, ghost_stroke);
                }

                if response.drag_stopped() {
                    // Apply the proposed values. A sample-rate drag also
                    // commits the clamped bandwidth so it can never exceed the
                    // new rate.
                    if let Some(ref state) = drag_state {
                        match state.kind {
                            RxStreamDragKind::Frequency => {
                                rx_channel_params.frequency = Some(state.proposed_frequency);
                            }
                            RxStreamDragKind::SampleRate { .. } => {
                                rx_channel_params.sample_rate = Some(state.proposed_sample_rate);
                                if let Some(bandwidth) = state.proposed_bandwidth {
                                    rx_channel_params.bandwidth = Some(bandwidth);
                                }
                            }
                            RxStreamDragKind::Bandwidth { .. } => {
                                if let Some(bandwidth) = state.proposed_bandwidth {
                                    rx_channel_params.bandwidth = Some(bandwidth);
                                }
                            }
                        }
                    }
                    drag_state = None;
                }

                // Store drag state back to egui memory
                ui.ctx().memory_mut(|m| {
                    m.data.insert_temp(drag_state_id, drag_state.clone());
                });
            }
        }
    }

    // Bands
    {
        let visuals = ui.visuals().widgets.noninteractive;
        for (bands_or_allocations, offset) in [
            (&bands_info.bands, BAND_BAR_OFFSET),
            (&bands_info.allocations, ALLOCATION_BAR_OFFSET),
        ] {
            for band in bands_or_allocations {
                let rect_left = figure_rect.left() - offset;
                let rect_right = figure_rect.left() - offset + BAR_WIDTH;
                // Y axis is flipped: max freq (larger value) has smaller Y pixel coordinate
                let rect_top = figure_rect.top() + viewport.screen_space_y(band.max);
                let rect_bottom = figure_rect.top() + viewport.screen_space_y(band.min);
                let rect = egui::Rect {
                    min: egui::pos2(rect_left, rect_top),
                    max: egui::pos2(rect_right, rect_bottom),
                };
                if rect.intersects(ui_rect) {
                    painter.rect(
                        rect,
                        visuals.corner_radius,
                        visuals.bg_fill,
                        visuals.fg_stroke,
                        egui::StrokeKind::Outside,
                    );
                    paint_elided_text(
                        &painter,
                        rect.intersect(ui_rect),
                        band.description.clone(),
                        egui::FontId::proportional(12.),
                        visuals.fg_stroke.color,
                        true,
                        true,
                    );
                }
            }
        }
    }

    // Get clip drag state from egui memory. A drag that started before the
    // document was replaced is discarded: clip ids restart per document, so it
    // would otherwise act on an unrelated new clip.
    let clip_drag_state_id = ui.scope_id().with("clip_drag_state");
    let mut clip_drag_state: Option<ClipDragState> = ui.ctx().memory_mut(|m| {
        let stored = m
            .data
            .get_temp::<Option<ClipDragState>>(clip_drag_state_id)
            .flatten()
            .clone();
        match stored {
            Some(state) if state.document_epoch == document_epoch => Some(state),
            Some(_) => {
                m.data
                    .insert_temp(clip_drag_state_id, None::<ClipDragState>);
                None
            }
            None => None,
        }
    });

    // A drag whose clip vanished or became active, or whose playback started,
    // is discarded without committing: the document was never modified.
    let drag_cancelled = clip_drag_state.as_ref().is_some_and(|state| {
        playback_enabled
            || !document.document.clips.contains_key(&state.clip_id)
            || document.active_clips.contains(&state.clip_id)
    });
    if drag_cancelled {
        clip_drag_state = None;
    }

    // Draw the drag popup before the clips. Its backdrop consumes presses
    // outside the popup, so clicking away cannot also select a clip or start
    // another drag. The popup itself is on the tooltip layer above it.
    let mut drag_popup_outcome = DragPopupOutcome::None;
    if let Some(state) = clip_drag_state.as_mut() {
        if state.axis.is_some() {
            let backdrop = egui::Area::new(ui.scope_id().with("clip_drag_backdrop"))
                .order(egui::Order::Foreground)
                .fixed_pos(ui_rect.min)
                .show(ui.ctx(), |ui| {
                    ui.allocate_exact_size(ui_rect.size(), egui::Sense::click_and_drag())
                });
            let clicked_away = backdrop.inner.1.clicked() || backdrop.inner.1.drag_stopped();
            drag_popup_outcome = clip_drag_popup(ui, ui_rect, state);
            if clicked_away {
                drag_popup_outcome = DragPopupOutcome::ClickAway;
            }
        }
    }
    match drag_popup_outcome {
        DragPopupOutcome::None => {}
        DragPopupOutcome::Reject => clip_drag_state = None,
        DragPopupOutcome::Accept | DragPopupOutcome::ClickAway => {
            // Invalid input blocks commit and keeps the popup open. The
            // click-away was still consumed by the backdrop.
            let can_commit = clip_drag_state.as_ref().is_some_and(|state| !state.invalid);
            if can_commit {
                let state = clip_drag_state.take().expect("checked above");
                if commit_clip_drag(document, analysis, &state) {
                    document_changed = true;
                }
            }
        }
    }
    let drag_popup_consumed_pointer = matches!(drag_popup_outcome, DragPopupOutcome::ClickAway);

    // Sort draw_order by hover state (non-hovered first, hovered last)
    let mut sorted_draw_order: Vec<_> = document_graphics
        .draw_order
        .iter()
        .map(|&clip_id| (clip_id, document_graphics.hovered.contains(&clip_id)))
        .collect();
    sorted_draw_order.sort_by_key(|&(_clip_id, is_hovered)| is_hovered);

    document_graphics.hovered.clear();

    for (clip_id, is_hovered) in sorted_draw_order.into_iter() {
        ui.push_id(ui.scope_id().with(("clip", clip_id)), |ui| {
            let clip = document_graphics.clips.get(&clip_id).unwrap();
            let is_selected = document_graphics.selected.contains(&clip_id);
            let is_being_dragged = clip_drag_state
                .as_ref()
                .is_some_and(|state| state.clip_id == clip_id);
            let (response, head_bar_response) = clip.draw(
                ui,
                &figure_painter,
                figure_rect,
                viewport,
                is_selected,
                is_hovered,
                is_being_dragged,
            );

            // Draw processor UI on top of clip. The band overlay is registered
            // before the clip's own drag starts below, so a press on a band
            // handle owns the drag instead of moving the clip.
            let mut focus_response = response.clone();
            let processor_changed = processor_graphics.draw_clip(
                ui,
                &figure_painter,
                figure_rect,
                viewport,
                dt,
                clip_id,
                &mut focus_response,
                &mut document.document,
                analysis,
                document_epoch,
            );
            document_changed |= processor_changed;

            // Handle hover. The head bar is its own widget above the body, so
            // while the pointer is on the bar the body no longer reports hover.
            // Feed the bar's hover (and an active drag) back in, otherwise the
            // hover set alternates frames and the bar blinks on and off.
            let head_bar_hovered = head_bar_response
                .as_ref()
                .is_some_and(|response| response.hovered());
            if sdr::document_graphics::clip_keeps_hover(
                focus_response.hovered(),
                head_bar_hovered,
                is_being_dragged,
            ) {
                document_graphics.hovered.insert(clip_id);
            }

            // Handle click interactions. Clicking the name bar counts as a
            // click on the clip, just like clicking the body.
            let head_bar_clicked = head_bar_response
                .as_ref()
                .is_some_and(|response| response.clicked());
            if !drag_popup_consumed_pointer && (focus_response.clicked() || head_bar_clicked) {
                // Clicking on a clip should focus the canvas
                ui_response.request_focus();

                let modifiers = ui.input(|i| i.modifiers);

                // Bring clicked clip to front
                document_graphics.bring_to_top(clip_id);

                if modifiers.shift {
                    // Shift-click: add to selection
                    document_graphics.selected.insert(clip_id);
                } else if modifiers.ctrl || modifiers.command {
                    // Ctrl-click (or Cmd on Mac): toggle in selection
                    if document_graphics.selected.contains(&clip_id) {
                        document_graphics.selected.remove(&clip_id);
                    } else {
                        document_graphics.selected.insert(clip_id);
                    }
                } else {
                    // Regular click: replace selection
                    document_graphics.selected.clear();
                    document_graphics.selected.insert(clip_id);
                }
            }

            // Right-clicking a clip selects it like a regular click, so the
            // context-menu actions apply to the clip under the pointer.
            if !drag_popup_consumed_pointer && response.secondary_clicked() {
                document_graphics.bring_to_top(clip_id);
                if !document_graphics.selected.contains(&clip_id) {
                    document_graphics.selected.clear();
                    document_graphics.selected.insert(clip_id);
                }
            }
            response.context_menu(|ui| {
                if ui.button("Spectrogram settings...").clicked() {
                    open_clip_settings = true;
                    ui.close();
                }
            });

            let (start_index, end_index) = {
                let clip = document_graphics.clips.get(&clip_id).unwrap();
                (clip.start_index, clip.end_index)
            };

            // Start a drag only when the clip's own body or head bar owns the
            // primary press. Processor overlays are registered later, so a
            // press on one leaves these responses un-dragged. A drag is also
            // blocked for active clips and while playback/recording runs, and
            // while another drag popup is open.
            let body_drag_started = response.drag_started();
            let head_bar_drag_started = head_bar_response
                .as_ref()
                .is_some_and(|response| response.drag_started());
            if can_start_clip_drag(
                clip_drag_state.is_some(),
                playback_enabled,
                document.active_clips.contains(&clip_id),
                body_drag_started || head_bar_drag_started,
            ) {
                if let Some(press_pos) = ui.input(|i| i.pointer.press_origin()) {
                    let original = document_graphics
                        .clips
                        .get(&clip_id)
                        .expect("clip was drawn")
                        .descriptor
                        .clone();

                    // A drag selects its clip and brings it to the front,
                    // matching a click.
                    document_graphics.bring_to_top(clip_id);
                    if !document_graphics.selected.contains(&clip_id) {
                        document_graphics.selected.clear();
                        document_graphics.selected.insert(clip_id);
                    }

                    clip_drag_state = Some(ClipDragState {
                        clip_id,
                        document_epoch,
                        original,
                        press_pos,
                        axis: None,
                        delta: 0.0,
                        phase: DragPhase::Dragging,
                        text: String::new(),
                        invalid: false,
                        anchor: press_pos,
                        focus_requested: false,
                    });
                }
            }

            // Move the preview while the button is down, then hand control to
            // the popup's numeric field after release. The document is not
            // touched here: analysis only restarts once, on commit.
            let primary_down = ui.input(|i| i.pointer.primary_down());
            if let Some(state) = clip_drag_state.as_mut()
                && state.clip_id == clip_id
            {
                if state.phase == DragPhase::Dragging {
                    if let Some(pointer) = ui.input(|i| i.pointer.latest_pos()) {
                        let total = pointer - state.press_pos;
                        if state.axis.is_none() {
                            state.axis = axis_for_drag(total);
                        }
                        if let Some(axis) = state.axis {
                            state.delta = drag_delta_for_axis(
                                axis,
                                total,
                                viewport.scale_x,
                                viewport.scale_y,
                            );
                            state.anchor = pointer;
                            state.text = format_drag_delta(state.delta);
                        }
                    }
                    if !primary_down {
                        state.phase = DragPhase::Editing;
                        state.text = format_drag_delta(state.delta);
                        state.invalid = false;
                    }
                }

                // Draw the original clip plus a ghost at the proposed position
                // once an axis is locked.
                if let Some(axis) = state.axis {
                    let preview = preview_descriptor(&state.original, axis, state.delta);
                    let y_top = viewport.screen_space_y(preview.freq_max());
                    let y_bottom = viewport.screen_space_y(preview.freq_min());
                    let x_left = viewport.screen_space_x(preview.time(start_index as f64));
                    let x_right = viewport.screen_space_x(preview.time(end_index as f64));

                    let ghost_clip_rect = egui::Rect::from_min_max(
                        figure_rect.min + egui::vec2(x_left, y_top),
                        figure_rect.min + egui::vec2(x_right, y_bottom),
                    );

                    figure_painter.rect_stroke(
                        ghost_clip_rect,
                        0.0,
                        egui::Stroke::new(1.5, egui::Color32::WHITE),
                        egui::StrokeKind::Outside,
                    );
                    if state.phase == DragPhase::Dragging {
                        ui.ctx().set_cursor_icon(axis.cursor());
                    }
                }
            }

            // A press that never left the dead zone is just a click.
            if clip_drag_state
                .as_ref()
                .is_some_and(|state| state.axis.is_none() && !primary_down)
            {
                clip_drag_state = None;
            }
        });
    }

    // Persist the drag state once per frame, after the loop may have started
    // or advanced it.
    ui.ctx().memory_mut(|m| {
        m.data
            .insert_temp(clip_drag_state_id, clip_drag_state.clone());
    });

    // Right-click on the canvas (without a right-drag zoom) offers channel
    // presets. Clip, transmission, and processor-band widgets are registered
    // later than the figure and keep their own context menus.
    let channel_menu_frequency_id = ui.scope_id().with("channel_menu_frequency");
    if !drag_popup_consumed_pointer
        && figure_response.clicked_by(egui::PointerButton::Secondary)
        && let Some(pos) = figure_response.interact_pointer_pos()
    {
        let frequency = viewport.canvas_y(pos.y - figure_rect.top());
        if frequency.is_finite() {
            ui.ctx()
                .memory_mut(|m| m.data.insert_temp(channel_menu_frequency_id, frequency));
        }
    }
    figure_response.context_menu(|ui| {
        let Some(frequency) = ui
            .ctx()
            .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id))
        else {
            ui.label("No channel presets available.");
            return;
        };
        let candidates = channels.candidates(frequency);
        if candidates.is_empty() {
            ui.label("No channel presets at this frequency.");
            return;
        }
        for candidate in candidates {
            if ui.button(candidate.menu_label()).clicked() {
                if let Some(parameters) = candidate.specific_parameters() {
                    let processor_id = document.add_processor(parameters);
                    processor_graphics.request_focus(processor_id);
                    document_changed = true;
                }
                ui.close();
            }
        }
    });

    // Draw hover line in X-axis label region (when not playing/recording)
    if !playback_enabled && timeline_response.hovered() {
        if let Some(pointer_pos) = timeline_response.hover_pos() {
            let hover_x = pointer_pos.x;
            if hover_x >= figure_rect.left() && hover_x <= figure_rect.right() {
                painter.vline(
                    hover_x,
                    figure_rect.top()..=figure_rect.bottom(),
                    egui::Stroke::new(1.0, egui::Color32::GRAY),
                );
            }
        }
    }

    // Draw playhead as a thick vertical line
    let playhead_x = figure_rect.left() + viewport.screen_space_x(*playhead);
    if playhead_x >= figure_rect.left() && playhead_x <= figure_rect.right() {
        let playhead_color = ui.visuals().widgets.noninteractive.fg_stroke.color;
        painter.vline(
            playhead_x,
            figure_rect.top()..=figure_rect.bottom(),
            egui::Stroke::new(2.0, playhead_color),
        );
    }

    // Handle primary button click in X-axis label region to set playhead and deselect clips (only when not playing/recording)
    if !drag_popup_consumed_pointer
        && !playback_enabled
        && timeline_response.clicked_by(egui::PointerButton::Primary)
    {
        if let Some(pointer_pos) = timeline_response.interact_pointer_pos() {
            let canvas_x = pointer_pos.x - figure_rect.left();
            let time = viewport.canvas_x(canvas_x);
            *playhead = time;
            document_graphics.selected.clear();
        }
    }

    // Clear selection if background is clicked
    if !drag_popup_consumed_pointer && figure_response.clicked_by(egui::PointerButton::Primary) {
        let modifiers = ui.input(|i| i.modifiers);
        if !modifiers.shift && !modifiers.ctrl && !modifiers.command {
            document_graphics.selected.clear();
        }
    }

    // Clicking on background should focus the canvas. Suppress while the
    // drag popup is open so its field keeps keyboard focus.
    if !drag_popup_consumed_pointer
        && clip_drag_state.is_none()
        && (ui_response.clicked() || figure_response.clicked())
    {
        ui_response.request_focus();
    }

    // Handle Delete/Backspace to delete selected clips (only when canvas has
    // focus and no drag popup is open, so typing a delta cannot delete clips).
    if clip_drag_state.is_none()
        && ui_response.has_focus()
        && !document_graphics.selected.is_empty()
    {
        let delete_consumed = ui.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
        });
        if delete_consumed {
            // Delete selected clips (skips active clips and keeps them selected)
            if delete_selected_clips(document, document_graphics) {
                document_changed = true;
            }
        }
    }

    CanvasOutput {
        document_changed,
        open_clip_settings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr canvas test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn insert_clip(document: &mut ActiveDocument, clip_id: usize) {
        document.document.clips.insert(
            clip_id,
            Arc::new(sdr::document::Clip {
                descriptor: drag_original(),
                chunks: sdr::chunked_deque::ChunkedDeque::new(),
            }),
        );
    }

    #[test]
    fn canvas_delete_removes_selected_inactive_clips_and_reports_a_change() {
        let mut document = ActiveDocument::new();
        insert_clip(&mut document, 1);
        insert_clip(&mut document, 2);
        let mut graphics = DocumentGraphics::new();
        graphics.selected = BTreeSet::from([1, 2]);

        // This is the call the canvas makes when Delete/Backspace is consumed.
        assert!(delete_selected_clips(&mut document, &mut graphics));
        assert!(document.document.clips.is_empty());
        assert!(graphics.selected.is_empty());

        // Nothing left to delete: no document change.
        assert!(!delete_selected_clips(&mut document, &mut graphics));
    }

    #[test]
    fn committing_a_clip_drag_mutates_the_real_document() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip drag commit test");
            return;
        };
        let mut analysis = Analysis::new(device, queue);
        let mut document = ActiveDocument::new();
        insert_clip(&mut document, 1);

        // This is the function the canvas calls on Accept/ClickAway; its `true`
        // return becomes `CanvasOutput::document_changed`.
        assert!(commit_clip_drag(
            &mut document,
            &mut analysis,
            &drag_state(Some(DragAxis::Time), 1.5, false),
        ));
        let clip = document.document.clips.get(&1).unwrap();
        assert_eq!(
            clip.descriptor.reference_time,
            drag_original().reference_time + 1.5
        );

        // A zero delta is a no-op and must not report a change.
        assert!(!commit_clip_drag(
            &mut document,
            &mut analysis,
            &drag_state(Some(DragAxis::Time), 0.0, false),
        ));
    }

    fn drag_original() -> ClipDescriptor {
        ClipDescriptor {
            name: "Clip".to_string(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 3.0,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn drag_state(axis: Option<DragAxis>, delta: f64, invalid: bool) -> ClipDragState {
        ClipDragState {
            clip_id: 1,
            document_epoch: 0,
            original: drag_original(),
            press_pos: egui::pos2(10.0, 10.0),
            axis,
            delta,
            phase: DragPhase::Editing,
            text: format_drag_delta(delta),
            invalid,
            anchor: egui::pos2(10.0, 10.0),
            focus_requested: true,
        }
    }

    #[test]
    fn axis_lock_uses_screen_dominance_after_a_dead_zone() {
        // Inside the dead zone no axis is chosen, even for diagonal movement.
        assert_eq!(axis_for_drag(egui::vec2(2.0, 2.0)), None);
        assert_eq!(axis_for_drag(egui::vec2(0.0, 0.0)), None);

        assert_eq!(axis_for_drag(egui::vec2(10.0, 3.0)), Some(DragAxis::Time));
        assert_eq!(
            axis_for_drag(egui::vec2(3.0, -10.0)),
            Some(DragAxis::Frequency)
        );

        // A perfect diagonal is ambiguous; horizontal is the stable tie-break.
        assert_eq!(axis_for_drag(egui::vec2(6.0, -6.0)), Some(DragAxis::Time));
    }

    #[test]
    fn drag_delta_conversion_uses_the_current_scale_and_inverts_frequency() {
        assert_eq!(
            drag_delta_for_axis(DragAxis::Time, egui::vec2(20.0, 5.0), 10.0, 2.0),
            2.0
        );
        // The frequency axis is drawn bottom-up: an upward drag is positive.
        assert_eq!(
            drag_delta_for_axis(DragAxis::Frequency, egui::vec2(5.0, -20.0), 10.0, 2.0),
            10.0
        );
        // The same pointer distance maps to a smaller delta when zoomed in.
        assert_eq!(
            drag_delta_for_axis(DragAxis::Time, egui::vec2(20.0, 0.0), 40.0, 2.0),
            0.5
        );
    }

    #[test]
    fn preview_moves_only_the_locked_field() {
        let original = drag_original();

        let time_preview = preview_descriptor(&original, DragAxis::Time, 1.5);
        assert_eq!(time_preview.reference_time, original.reference_time + 1.5);
        assert_eq!(time_preview.frequency, original.frequency);

        let frequency_preview = preview_descriptor(&original, DragAxis::Frequency, -250e3);
        assert_eq!(frequency_preview.frequency, original.frequency - 250e3);
        assert_eq!(frequency_preview.reference_time, original.reference_time);
    }

    #[test]
    fn zero_delta_and_invalid_input_are_commit_no_ops() {
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), 1.0, false)),
            DragCommitDecision::Apply
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), 0.0, false)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), -0.0, false)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Frequency), f64::NAN, false)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), 1.0, true)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(None, 1.0, false)),
            DragCommitDecision::NoOp
        );

        // A zero delta produces no value at all, so the document is untouched.
        assert!(drag_commit_value(&drag_state(Some(DragAxis::Time), 0.0, false)).is_none());
        let value = drag_commit_value(&drag_state(Some(DragAxis::Time), 1.0, false))
            .expect("nonzero delta commits");
        assert_eq!(value.reference_time, drag_original().reference_time + 1.0);
        assert_eq!(value.frequency, drag_original().frequency);
    }

    #[test]
    fn drag_start_is_modal_and_blocked_during_playback_and_for_active_clips() {
        assert!(can_start_clip_drag(false, false, false, true));
        assert!(!can_start_clip_drag(true, false, false, true));
        assert!(!can_start_clip_drag(false, true, false, true));
        assert!(!can_start_clip_drag(false, false, true, true));
        assert!(!can_start_clip_drag(false, false, false, false));
    }

    #[test]
    fn numeric_delta_parsing_rejects_non_finite_input() {
        assert_eq!(parse_drag_delta(" 1.5 "), Some(1.5));
        assert_eq!(parse_drag_delta("-250000"), Some(-250000.0));
        assert_eq!(parse_drag_delta("nan"), None);
        assert_eq!(parse_drag_delta("inf"), None);
        assert_eq!(parse_drag_delta(""), None);
        assert_eq!(parse_drag_delta("abc"), None);

        assert_eq!(format_drag_delta(1.5), "1.5");
        assert_eq!(format_drag_delta(-0.0), "0");
    }

    #[test]
    fn drag_zoom_inverts_only_the_vertical_direction() {
        let (right_x, right_y) = drag_zoom_factors(egui::vec2(20.0, 0.0));
        assert!(right_x > 1.0);
        assert!((right_y - 1.0).abs() < 1e-12);

        let (left_x, left_y) = drag_zoom_factors(egui::vec2(-20.0, 0.0));
        assert!(left_x < 1.0);
        assert!((left_y - 1.0).abs() < 1e-12);

        // An upward drag (negative y) must now zoom in vertically.
        let (_, up_y) = drag_zoom_factors(egui::vec2(0.0, -20.0));
        assert!(up_y > 1.0);

        // A downward drag must zoom out vertically.
        let (_, down_y) = drag_zoom_factors(egui::vec2(0.0, 20.0));
        assert!(down_y < 1.0);
    }

    #[test]
    fn pinch_zoom_applies_once_and_keeps_the_anchor_stationary() {
        let mut viewport = Viewport {
            translation_x: 30.0,
            translation_y: -10.0,
            scale_x: 2.0,
            scale_y: 4.0,
        };
        let min_scale = egui::vec2(0.5, 0.5);
        let anchor = egui::vec2(100.0, 50.0);
        let content_before = (
            (anchor.x as f64 - viewport.translation_x) / viewport.scale_x,
            (anchor.y as f64 - viewport.translation_y) / viewport.scale_y,
        );

        zoom_around_anchor(&mut viewport, 1.5, anchor, min_scale, 1e9);

        // The factor is applied exactly once, not squared.
        assert!((viewport.scale_x - 3.0).abs() < 1e-12);
        assert!((viewport.scale_y - 6.0).abs() < 1e-12);

        // The content under the gesture center does not move.
        let content_after = (
            (anchor.x as f64 - viewport.translation_x) / viewport.scale_x,
            (anchor.y as f64 - viewport.translation_y) / viewport.scale_y,
        );
        assert!((content_after.0 - content_before.0).abs() < 1e-12);
        assert!((content_after.1 - content_before.1).abs() < 1e-12);
    }

    /// A viewport where 1 MSPS spans 10 px and 100 MHz sits at y = 100.
    fn rx_test_viewport() -> Viewport {
        Viewport {
            translation_x: 0.0,
            translation_y: 1000.0,
            scale_x: 1.0,
            scale_y: 1e-5,
        }
    }

    #[test]
    fn rx_stream_geometry_maps_the_bar_and_passband_to_frequency() {
        let viewport = rx_test_viewport();
        let bar = rx_stream_bar_rect(100., &viewport, 100e6, 2e6, 500., RX_STREAM_BAR_WIDTH);
        assert!((bar.left() - 500.).abs() < 1e-3);
        assert!((bar.width() - RX_STREAM_BAR_WIDTH).abs() < 1e-3);
        // The bar spans the sample rate: +/- 1 MHz is +/- 10 px.
        assert!((bar.top() - 90.).abs() < 1e-3);
        assert!((bar.bottom() - 110.).abs() < 1e-3);

        let center_y = rx_frequency_to_y(100., &viewport, 100e6);
        assert!((center_y - 100.).abs() < 1e-3);
        assert!((bar.center().y - center_y).abs() < 1e-3);

        // The passband spans the bandwidth inside the bar, centered equally.
        let (pass_top, pass_bottom) = rx_stream_passband_edges(100., &viewport, 100e6, 1e6);
        assert!(pass_top > bar.top() && pass_top < center_y);
        assert!(pass_bottom < bar.bottom() && pass_bottom > center_y);
        assert!((pass_bottom - pass_top - 10.).abs() < 1e-3);
        assert!((0.5 * (pass_top + pass_bottom) - center_y).abs() < 1e-3);

        // Growing the sample rate keeps the center fixed and grows both edges.
        let wider = rx_stream_bar_rect(100., &viewport, 100e6, 2.2e6, 500., RX_STREAM_BAR_WIDTH);
        assert!((wider.center().y - bar.center().y).abs() < 1e-3);
        assert!(wider.top() < bar.top());
        assert!(wider.bottom() > bar.bottom());
    }

    #[test]
    fn rx_stream_hit_prefers_outer_edges_then_bandwidth_edges() {
        let bar = egui::Rect::from_min_max(egui::pos2(0., 10.), egui::pos2(56., 110.));
        let passband = Some((30., 90.));

        assert_eq!(
            rx_stream_hit(10., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::SampleRateTop
        );
        assert_eq!(
            rx_stream_hit(7., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::SampleRateTop
        );
        assert_eq!(
            rx_stream_hit(110., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::SampleRateBottom
        );
        assert_eq!(
            rx_stream_hit(33., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::BandwidthTop
        );
        assert_eq!(
            rx_stream_hit(87., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::BandwidthBottom
        );
        assert_eq!(
            rx_stream_hit(60., bar, passband, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::Interior
        );

        // A filter edge near the bar edge: the sample-rate edge owns it.
        let overlapping = Some((13., 90.));
        assert_eq!(
            rx_stream_hit(14., bar, overlapping, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::SampleRateTop
        );

        // Without a bandwidth value the whole interior moves frequency.
        assert_eq!(
            rx_stream_hit(30., bar, None, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::Interior
        );
    }

    #[test]
    fn rx_stream_resize_is_symmetric_and_clamped() {
        // Moving the top edge up 100 kHz grows the span by 200 kHz.
        assert_eq!(resize_span_symmetrically(2e6, 1e5, true, 1e6, 4e6), 2.2e6);
        // Moving the bottom edge down also grows it, symmetrically.
        assert_eq!(resize_span_symmetrically(2e6, -1e5, false, 1e6, 4e6), 2.2e6);
        // Moving either edge inward shrinks it.
        assert_eq!(resize_span_symmetrically(2e6, -1e5, true, 1e6, 4e6), 1.8e6);
        assert_eq!(resize_span_symmetrically(2e6, 1e5, false, 1e6, 4e6), 1.8e6);
        // Clamped to the hardware range.
        assert_eq!(resize_span_symmetrically(3.9e6, 1e6, true, 1e6, 4e6), 4e6);
        assert_eq!(resize_span_symmetrically(1.1e6, 1e6, false, 1e6, 4e6), 1e6);

        // Bandwidth is clamped to its own range and never above the sample
        // rate, even when the configured minimum would exceed it.
        assert_eq!(clamp_bandwidth(2.5e6, 1e3, 10e6, 2e6), 2e6);
        assert_eq!(clamp_bandwidth(500., 1e3, 10e6, 2e6), 1e3);
        assert_eq!(clamp_bandwidth(5e6, 3e6, 10e6, 2e6), 2e6);
    }
}
