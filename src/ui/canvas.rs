use crate::band_info::BandsInfo;
use crate::box_select::{
    box_selection_from_document_corners, clip_box_bounds_from_document_corners,
    clips_in_box_selection,
};
use crate::channel_plan::{ChannelCandidate, ChannelPlanCatalog};
use crate::clip_convert::{ClipEditKind, ConvertPrefill};
use crate::core::DocumentView;
use crate::core_state::SharedState;
use crate::document::{ClipDescriptor, ClipDirection, ClipId, ProcessorId};
use crate::document_graphics::DocumentGraphics;
use crate::format::{
    format_duration_compact, format_freq, format_freq_fixed, format_frequency_delta, format_time,
    parse_duration, parse_frequency_delta,
};
use crate::hardware::{
    HardwareDeviceState, HardwareParams, HardwareStreamState, StreamCapabilities, StreamDirection,
    minimal_device_names,
};
use crate::processor_graphics::ProcessorGraphics;
use crate::ui::{Viewport, paint_elided_text};
use crate::ui_glyphs;
use egui::epaint::MarginF32;
use egui::vec2;

use crate::core::{DocumentEditIntent, HardwareEditIntent, HardwareStreamPatch};

const SCROLL_SPEED: f32 = 1.0;
const WHEEL_ZOOM_SPEED: f32 = 1.0;
const DRAG_ZOOM_SPEED: f32 = 1.01;
const TARGET_GRIDLINE_SEPARATION: f32 = 40.;
/// Soft time-viewport margin beyond the current clip bounds.
const TIME_VIEWPORT_MARGIN: f64 = 5.0;
/// Soft time-viewport bounds when the document has no clips.
const EMPTY_DOCUMENT_TIME_MIN: f64 = -5.0;
const EMPTY_DOCUMENT_TIME_MAX: f64 = 20.0;

const AVAILABLE_FREQUENCY_GRIDLINES: [f64; 15] = [
    1e2, 5e2, 1e3, 5e3, 1e4, 5e4, 1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9,
];
const AVAILABLE_TIME_GRIDLINES: [f64; 15] = [
    1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1., 5., 10., 30., 60., 300., 600., 1800., 3600.,
];

/// Width of the band/allocation bars in the left margin.
const BAR_WIDTH: f32 = 14.;
/// Width of an RX-stream bar. Wide enough to stack a vertical label and a
/// response curve side by side.
const RX_STREAM_BAR_WIDTH: f32 = 56.;
/// Width of the vertical label column at the bar's left edge.
const RX_STREAM_LABEL_WIDTH: f32 = 16.;
/// Horizontal gap between the response line-art and both the label column and
/// the bar's right edge.
const RX_STREAM_RESPONSE_INSET: f32 = 6.;
/// Distance from the figure's left edge to the RX-stream bar's left edge.
const RX_STREAM_BAR_OFFSET: f32 = 160.;
/// Distance from the figure's left edge to the TX-stream bar's left edge.
const TX_STREAM_BAR_OFFSET: f32 = 256.;
/// Distance from the figure's left edge to the band bars.
const BAND_BAR_OFFSET: f32 = 198.;
/// Distance from the figure's left edge to the allocation bars.
const ALLOCATION_BAR_OFFSET: f32 = 180.;
/// Left margin reserved for gridline labels, hardware-stream bars, and band bars.
pub const LEFT_MARGIN: f32 = 272.;
/// Width of the frequency-axis label strip that starts a frequency-only
/// selection when dragged.
const FREQUENCY_AXIS_STRIP_WIDTH: f32 = 100.;
/// Pointer distance from an edge, in pixels, that counts as grabbing it.
const RX_STREAM_HANDLE_TOLERANCE: f32 = 5.;
/// Pointer distance from the playhead line, in pixels, that grabs it for
/// scrubbing.
const PLAYHEAD_GRAB_TOLERANCE: f32 = 5.;

/// Viewport transform snapshot used to detect changes between frames.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewportSnapshot {
    translation_x: f64,
    translation_y: f64,
    scale_x: f64,
    scale_y: f64,
}

impl ViewportSnapshot {
    fn capture(viewport: &Viewport) -> Self {
        Self {
            translation_x: viewport.translation_x,
            translation_y: viewport.translation_y,
            scale_x: viewport.scale_x,
            scale_y: viewport.scale_y,
        }
    }
}

/// Tracks the initial time-viewport fit while the layout is still settling,
/// and stops once the user or another controller changes the viewport.
#[derive(Clone, Copy, Debug)]
struct StartupTimeViewportFit {
    active: bool,
    width: f32,
    scale_x: f64,
    translation_x: f64,
}

/// Fit `min_time..=max_time` across the figure width.
fn fit_time_viewport(viewport: &mut Viewport, width: f64, min_time: f64, max_time: f64) {
    let span = max_time - min_time;
    if !width.is_finite() || width <= 0.0 || !span.is_finite() || span <= 0.0 {
        return;
    }
    viewport.scale_x = width / span;
    viewport.translation_x = -min_time * viewport.scale_x;
}

/// Playhead-follow state for the current playback/recording operation.
///
/// While a transport operation runs, the viewport scrolls to keep the moving
/// playhead visible. A user viewport change that pushes the playhead out of
/// view frees the viewport; bringing the playhead back into view resumes
/// following.
#[derive(Clone, Copy, Debug, Default)]
struct PlayheadFollowState {
    moving: bool,
    freed: bool,
    last_viewport: Option<ViewportSnapshot>,
}

/// A clipboard command requested by a canvas context menu. Keyboard shortcuts
/// and the Edit menu are handled by the host with the same helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipboardAction {
    Cut,
    Copy,
    Paste,
}

/// Predicted document-space bounds of a new clip produced by a conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvertGhost {
    pub time_start: f64,
    pub time_end: f64,
    pub frequency_low: f64,
    pub frequency_high: f64,
}

/// Side effects the canvas asks its host to apply after the frame. Keeping
/// them in one value lets the canvas add more without widening its argument
/// list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CanvasOutput {
    /// Document edits requested by this frame's interactions.
    pub document_edits: Vec<DocumentEditIntent>,
    /// Hardware edits requested by this frame's interactions.
    pub hardware_edits: Vec<HardwareEditIntent>,
    /// The host should delete the canvas's selected inactive clips.
    pub delete_selected_clips: bool,
    /// The user asked to open the spectrogram settings window for this clip.
    pub open_clip_settings: Option<ClipId>,
    /// A context menu asked the host to cut, copy, or paste clips.
    pub clipboard_action: Option<ClipboardAction>,
    /// Bounds to copy instead of the selected clip or its persisted region
    /// (for example a processor band region).
    pub copy_region: Option<ConvertPrefill>,
    /// The user asked to open the clip conversion dialog with these bounds.
    pub open_convert: Option<ConvertPrefill>,
    /// The user asked to open an in-place clip edit dialog (Zero or Noise)
    /// with these bounds.
    pub open_clip_edit: Option<(ClipEditKind, ConvertPrefill)>,
    /// A within-clip box drag was committed by releasing the pointer; this
    /// becomes the clip's persistent selection region.
    pub committed_region: Option<ConvertPrefill>,
    /// Selection-region bounds changed by dragging a boundary on the canvas.
    pub convert_region_updates: Vec<ConvertPrefill>,
    /// Clips whose persistent selection region was cleared by clicking them.
    pub cleared_regions: Vec<ClipId>,
    /// Figure size in pixels, used by the core to resolve viewport center and
    /// span in document units.
    pub figure_size: egui::Vec2,
    /// Whether this frame's input changed the viewport.
    pub viewport_changed_by_user: bool,
}

/// Which stream parameter an RX-stream drag edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxStreamDragKind {
    /// Interior drag: move the center frequency.
    Frequency,
    /// Outer bar edge: resize the sample rate symmetrically.
    SampleRate { positive: bool },
    /// Filter-response edge: resize the bandwidth symmetrically.
    Bandwidth { positive: bool },
}

/// The edge or region of an RX-stream bar under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RxStreamHit {
    SampleRateTop,
    SampleRateBottom,
    /// Low-frequency edge of the vertical filter response.
    BandwidthLeading,
    /// High-frequency edge of the vertical filter response.
    BandwidthTrailing,
    Interior,
}

impl RxStreamHit {
    fn drag_kind(self) -> RxStreamDragKind {
        match self {
            Self::SampleRateTop => RxStreamDragKind::SampleRate { positive: true },
            Self::SampleRateBottom => RxStreamDragKind::SampleRate { positive: false },
            Self::BandwidthLeading => RxStreamDragKind::Bandwidth { positive: false },
            Self::BandwidthTrailing => RxStreamDragKind::Bandwidth { positive: true },
            Self::Interior => RxStreamDragKind::Frequency,
        }
    }
}

#[derive(Clone)]
struct RxStreamDragState {
    direction: StreamDirection,
    device_id: String,
    channel_idx: usize,
    kind: RxStreamDragKind,
    proposed_frequency: f64,
    proposed_sample_rate: f64,
    proposed_bandwidth: Option<f64>,
}

/// One active hardware stream ready to draw as a bar on the canvas.
struct HardwareStreamView<'a> {
    direction: StreamDirection,
    device_id: &'a str,
    device_name: &'a str,
    stream_index: usize,
    multiple_streams: bool,
    capabilities: &'a StreamCapabilities,
    frequency: f64,
    sample_rate: f64,
    bandwidth: Option<f64>,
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

/// The part of the bar inside the canvas. The full bar keeps the sample-rate
/// frequency mapping; the visible intersection is what the label, response,
/// and edge handles anchor to, so a bar taller than the figure does not push
/// them off-screen.
fn rx_stream_visible_bar_rect(bar: egui::Rect, ui_rect: egui::Rect) -> egui::Rect {
    bar.intersect(ui_rect)
}

/// The vertical label column at the bar's left edge. The filter response is
/// drawn to its right so the two never overlap.
fn rx_stream_label_rect(bar: egui::Rect) -> egui::Rect {
    let width = RX_STREAM_LABEL_WIDTH.min(bar.width()).max(0.0);
    egui::Rect::from_min_max(bar.min, egui::pos2(bar.left() + width, bar.bottom()))
}

/// The vertical column right of the label where the filter response is drawn.
/// It collapses to an empty rect when the bar is too narrow or short.
fn rx_stream_response_rect(bar: egui::Rect) -> egui::Rect {
    let left = rx_stream_label_rect(bar).right();
    if bar.right() <= left || bar.height() <= 0.0 {
        egui::Rect::NOTHING
    } else {
        egui::Rect::from_min_max(
            egui::pos2(left, bar.top()),
            egui::pos2(bar.right(), bar.bottom()),
        )
    }
}

/// Screen Y positions of the passband's low- and high-frequency edges. The
/// response's vertical axis spans the sample-rate box, so the bandwidth maps
/// to a fraction of the bar height. A bandwidth wider than the sample rate
/// puts an edge outside the box; the caller draws those parts as ghosts. The
/// low edge is below the center because the frequency axis is bottom-up.
fn rx_stream_passband_y(bar: egui::Rect, sample_rate: f64, bandwidth: f64) -> Option<(f32, f32)> {
    if !sample_rate.is_finite()
        || sample_rate == 0.0
        || !bandwidth.is_finite()
        || bandwidth <= 0.0
        || bar.height() <= 0.0
    {
        return None;
    }
    let fraction = (bandwidth.abs() / sample_rate.abs()).max(0.0);
    let half = 0.5 * fraction * bar.height() as f64;
    let center = bar.center().y as f64;
    Some(((center + half) as f32, (center - half) as f32))
}

/// Frequency change per vertical pixel of the bar as drawn.
fn rx_stream_frequency_per_response_px(bar: egui::Rect, sample_rate: f64) -> f64 {
    if !sample_rate.is_finite() || sample_rate == 0.0 || bar.height() <= 0.0 {
        return 0.0;
    }
    sample_rate.abs() / bar.height() as f64
}

/// Shortest distance from a point to a line segment.
fn distance_to_segment(point: egui::Pos2, start: egui::Pos2, end: egui::Pos2) -> f32 {
    let segment = end - start;
    let length_sq = segment.length_sq();
    if length_sq <= f32::EPSILON {
        return (point - start).length();
    }
    let t = ((point - start).dot(segment) / length_sq).clamp(0.0, 1.0);
    (point - (start + segment * t)).length()
}

/// Pick the drag target for a pointer. Sample-rate edges (the top and bottom
/// of the bar) win over response edges; the response edges are the slanted
/// skirts, which may sit outside the sample-rate box.
fn rx_stream_hit(
    pointer: egui::Pos2,
    bar: egui::Rect,
    filter: Option<&RxStreamFilterGeometry>,
    tolerance: f32,
) -> RxStreamHit {
    // When the bar is small enough that the sample-rate handle zones would
    // dominate it, a resize would always win and the interior could never be
    // grabbed. Give the grab precedence while the bar is shorter than four
    // times the handle radius; zoom in to resize.
    if bar.height() < 4.0 * tolerance {
        return RxStreamHit::Interior;
    }
    if (pointer.y - bar.top()).abs() <= tolerance {
        RxStreamHit::SampleRateTop
    } else if (pointer.y - bar.bottom()).abs() <= tolerance {
        RxStreamHit::SampleRateBottom
    } else if let Some(filter) = filter
        && let Some(hit) = filter.hit_edge(pointer, tolerance)
    {
        hit
    } else {
        RxStreamHit::Interior
    }
}

/// Pick the drag target from the press origin, not the pointer position when
/// the drag is first recognized. Egui starts a drag only after a few pixels of
/// movement, which can carry the current position out of a narrow edge region
/// and turn an edge grab into an interior frequency move. Falls back to the
/// interact position when the origin is unavailable.
fn rx_stream_drag_hit(
    press_origin: Option<egui::Pos2>,
    interact_pos: Option<egui::Pos2>,
    bar: egui::Rect,
    filter: Option<&RxStreamFilterGeometry>,
    tolerance: f32,
) -> RxStreamHit {
    press_origin
        .or(interact_pos)
        .map(|pointer| rx_stream_hit(pointer, bar, filter, tolerance))
        .unwrap_or(RxStreamHit::Interior)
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
/// pointer's movement along the resized edge's outward direction (positive
/// upward for the top edge, positive rightward for the right edge); either
/// edge moves half the span, so the span changes by twice that.
fn resize_span_symmetrically(
    value: f64,
    delta_frequency: f64,
    positive: bool,
    min: f64,
    max: f64,
) -> f64 {
    let signed = if positive {
        delta_frequency
    } else {
        -delta_frequency
    };
    clamp_to_range(value + 2.0 * signed, min, max)
}

/// Build the polyline for the filter response: a vertical passband wall at the
/// label side, a baseline along the right edge, and diagonal skirts joining
/// them at the passband edges. Both axes are inset from the response column.
/// Edges may lie outside the sample-rate box; the caller draws those parts as
/// ghosts.
fn rx_stream_response_points(response: egui::Rect, low: f32, high: f32) -> Vec<egui::Pos2> {
    let inset = (0.5 * response.width()).min(RX_STREAM_RESPONSE_INSET);
    let plateau = response.left() + inset;
    let baseline = response.right() - inset;
    let skirt = ((low - high) * 0.35).clamp(2.0, 12.0);
    vec![
        egui::pos2(baseline, response.bottom()),
        egui::pos2(baseline, low + skirt),
        egui::pos2(plateau, low),
        egui::pos2(plateau, high),
        egui::pos2(baseline, high - skirt),
        egui::pos2(baseline, response.top()),
    ]
}

/// Screen geometry of an RX stream's filter response.
///
/// One instance drives both rendering and interaction: the solid in-box
/// display, the dashed out-of-box ghost, the interaction bounds, and the
/// bandwidth grips all come from `points`. Only the stroke and clip differ
/// between the solid and ghost renderings.
#[derive(Clone, Debug)]
struct RxStreamFilterGeometry {
    points: Vec<egui::Pos2>,
}

impl RxStreamFilterGeometry {
    /// Build the response geometry. Returns `None` when the response column is
    /// too small to draw meaningfully.
    fn new(response: egui::Rect, low: f32, high: f32) -> Option<Self> {
        if response.height() < 2.0 || response.width() < 2.0 {
            return None;
        }
        Some(Self {
            points: rx_stream_response_points(response, low, high),
        })
    }

    /// The passband wall and its two skirts. The ghost draws this path and the
    /// bandwidth grips follow it; the baseline is solid-only.
    fn passband(&self) -> &[egui::Pos2] {
        &self.points[1..self.points.len() - 1]
    }

    /// Vertical extent of the passband path, which may lie outside the box.
    fn passband_bounds(&self) -> (f32, f32) {
        self.passband().iter().fold(
            (f32::INFINITY, f32::NEG_INFINITY),
            |(top, bottom), point| (top.min(point.y), bottom.max(point.y)),
        )
    }

    /// Which bandwidth edge the pointer is near, if any. The grips are the two
    /// slanted skirts.
    fn hit_edge(&self, pointer: egui::Pos2, tolerance: f32) -> Option<RxStreamHit> {
        let passband = self.passband();
        if passband.len() != 4 {
            return None;
        }
        let low_distance = distance_to_segment(pointer, passband[0], passband[1]);
        let high_distance = distance_to_segment(pointer, passband[2], passband[3]);
        let (kind, distance) = if low_distance <= high_distance {
            (RxStreamHit::BandwidthLeading, low_distance)
        } else {
            (RxStreamHit::BandwidthTrailing, high_distance)
        };
        (distance <= tolerance).then_some(kind)
    }
}

/// Draw the filter response as line-art: a flat passband wall at the label
/// side, with triangular skirts down to the baseline, reading bottom-to-top
/// like vertical text. The ghost is the same passband path dashed; the solid
/// stroke carries the full response and is clipped to the box. `solid_painter`
/// is clipped to the box and covers the ghost inside it.
fn paint_rx_stream_response(
    ghost_painter: &egui::Painter,
    solid_painter: &egui::Painter,
    filter: Option<&RxStreamFilterGeometry>,
    stroke: egui::Stroke,
) {
    let Some(filter) = filter else {
        return;
    };
    let ghost_stroke = egui::Stroke::new(stroke.width, stroke.color.gamma_multiply(0.5));
    // The ghost is just the wall and its skirts; the baseline ghosts nowhere.
    ghost_painter.extend(egui::Shape::dashed_line(
        filter.passband(),
        ghost_stroke,
        4.0,
        4.0,
    ));
    solid_painter.add(egui::Shape::line(filter.points.clone(), stroke));
}

/// Screen-pixel movement required before the drag axis is chosen.
const CLIP_DRAG_DEAD_ZONE_PX: f32 = 4.0;
/// Screen-pixel distance within which a dragged clip edge snaps to a target.
const CLIP_DRAG_SNAP_PX: f32 = 8.0;
#[derive(Clone, Copy, Debug, Default)]
struct PlayheadScrubState {
    active: bool,
    /// Horizontal distance from the pointer to the grabbed playhead line at
    /// press time, so the line does not jump to the pointer on press.
    offset_x: f32,
}

#[derive(Clone, Debug)]
struct CanvasBoxSelectState {
    document_id: u64,
    start: egui::Pos2,
    current: egui::Pos2,
    additive: bool,
    initial_selection: std::collections::BTreeSet<ClipId>,
    /// Axis-forced drags (for example dragging on an axis label strip)
    /// ignore pointer movement on the other axis.
    axis_lock: Option<DragAxis>,
}

#[derive(Clone, Debug)]
struct ClipBoxSelectState {
    document_id: u64,
    clip_id: ClipId,
    start: egui::Pos2,
    current: egui::Pos2,
}

/// Screen-space overlay for an active box-select drag. One-axis drags expand
/// across the full perpendicular extent of their bounds and suppress the
/// borders in that expanded direction.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BoxOverlay {
    rect: egui::Rect,
    show_left_right: bool,
    show_top_bottom: bool,
}

fn box_overlay_for_drag(
    start: egui::Pos2,
    current: egui::Pos2,
    bounds: egui::Rect,
    clip_to: egui::Rect,
) -> Option<BoxOverlay> {
    let eps = crate::box_select::BOX_SELECT_AXIS_EPSILON_PX;
    let width = (current.x - start.x).abs();
    let height = (current.y - start.y).abs();
    let height_only = width < eps;
    let width_only = height < eps;
    if height_only && width_only {
        return None;
    }
    let (rect, show_left_right, show_top_bottom) = if height_only {
        let y0 = start.y.clamp(bounds.top(), bounds.bottom());
        let y1 = current.y.clamp(bounds.top(), bounds.bottom());
        if (y1 - y0).abs() < eps {
            return None;
        }
        (
            egui::Rect::from_min_max(
                egui::pos2(bounds.left(), y0.min(y1)),
                egui::pos2(bounds.right(), y0.max(y1)),
            ),
            false,
            true,
        )
    } else if width_only {
        let x0 = start.x.clamp(bounds.left(), bounds.right());
        let x1 = current.x.clamp(bounds.left(), bounds.right());
        if (x1 - x0).abs() < eps {
            return None;
        }
        (
            egui::Rect::from_min_max(
                egui::pos2(x0.min(x1), bounds.top()),
                egui::pos2(x0.max(x1), bounds.bottom()),
            ),
            true,
            false,
        )
    } else {
        let x0 = start.x.clamp(bounds.left(), bounds.right());
        let x1 = current.x.clamp(bounds.left(), bounds.right());
        let y0 = start.y.clamp(bounds.top(), bounds.bottom());
        let y1 = current.y.clamp(bounds.top(), bounds.bottom());
        (
            egui::Rect::from_min_max(
                egui::pos2(x0.min(x1), y0.min(y1)),
                egui::pos2(x0.max(x1), y0.max(y1)),
            ),
            true,
            true,
        )
    };
    let rect = rect.intersect(clip_to);
    if !rect.is_positive() {
        return None;
    }
    Some(BoxOverlay {
        rect,
        show_left_right,
        show_top_bottom,
    })
}

/// Collapse a drag onto its locked axis, placing both points at the center of
/// the figure on the other axis. Without a lock the points pass through.
fn project_box_drag_axis(
    start: egui::Pos2,
    end: egui::Pos2,
    axis_lock: Option<DragAxis>,
    figure_rect: egui::Rect,
) -> (egui::Pos2, egui::Pos2) {
    match axis_lock {
        Some(DragAxis::Time) => {
            let y = figure_rect.center().y;
            (egui::pos2(start.x, y), egui::pos2(end.x, y))
        }
        Some(DragAxis::Frequency) => {
            let x = figure_rect.center().x;
            (egui::pos2(x, start.y), egui::pos2(x, end.y))
        }
        None => (start, end),
    }
}

/// Interpret a screen-space drag as a document-space box selection.
fn box_selection_from_drag(
    start: egui::Pos2,
    end: egui::Pos2,
    viewport: &Viewport,
    figure_rect: egui::Rect,
    axis_lock: Option<DragAxis>,
) -> Option<crate::box_select::BoxSelection> {
    let (start, end) = project_box_drag_axis(start, end, axis_lock, figure_rect);
    let start_time = viewport.canvas_x(start.x - figure_rect.left());
    let end_time = viewport.canvas_x(end.x - figure_rect.left());
    let start_frequency = viewport.canvas_y(start.y - figure_rect.top());
    let end_frequency = viewport.canvas_y(end.y - figure_rect.top());
    box_selection_from_document_corners(
        start_time,
        start_frequency,
        end_time,
        end_frequency,
        viewport.scale_x.abs(),
        viewport.scale_y.abs(),
    )
}

/// Resolve an open conversion dialog's document-space bounds. Unset or
/// non-finite endpoints fall back to the corresponding clip edge.
fn convert_region_bounds(
    region: &ConvertPrefill,
    document: &DocumentView,
) -> Option<(f64, f64, f64, f64)> {
    let clip = document.document.clips.get(&region.clip_id)?;
    let descriptor = &clip.descriptor;
    let time_a = descriptor.time(clip.chunks.start_index() as f64);
    let time_b = descriptor.time(clip.chunks.end_index() as f64);
    let freq_a = descriptor.freq_min();
    let freq_b = descriptor.freq_max();
    if !time_a.is_finite() || !time_b.is_finite() || !freq_a.is_finite() || !freq_b.is_finite() {
        return None;
    }
    let time_min = time_a.min(time_b);
    let time_max = time_a.max(time_b);
    let freq_min = freq_a.min(freq_b);
    let freq_max = freq_a.max(freq_b);
    let resolve = |value: Option<f64>, fallback: f64| {
        value.filter(|value| value.is_finite()).unwrap_or(fallback)
    };
    Some((
        resolve(region.time_start, time_min),
        resolve(region.time_end, time_max),
        resolve(region.frequency_low, freq_min),
        resolve(region.frequency_high, freq_max),
    ))
}

/// Screen-space rectangle for an open conversion dialog, clipped to the
/// figure. Unset bounds span the corresponding clip edge; non-finite or
/// reversed bounds are tolerated.
fn convert_region_rect(
    region: &ConvertPrefill,
    document: &DocumentView,
    viewport: &Viewport,
    figure_rect: egui::Rect,
) -> Option<egui::Rect> {
    let (time_start, time_end, frequency_low, frequency_high) =
        convert_region_bounds(region, document)?;
    convert_bounds_rect(
        time_start,
        time_end,
        frequency_low,
        frequency_high,
        viewport,
        figure_rect,
    )
}

fn convert_ghost_rect(
    ghost: &ConvertGhost,
    viewport: &Viewport,
    figure_rect: egui::Rect,
) -> Option<egui::Rect> {
    convert_bounds_rect(
        ghost.time_start,
        ghost.time_end,
        ghost.frequency_low,
        ghost.frequency_high,
        viewport,
        figure_rect,
    )
}

fn convert_bounds_rect(
    time_start: f64,
    time_end: f64,
    frequency_low: f64,
    frequency_high: f64,
    viewport: &Viewport,
    figure_rect: egui::Rect,
) -> Option<egui::Rect> {
    if !time_start.is_finite()
        || !time_end.is_finite()
        || !frequency_low.is_finite()
        || !frequency_high.is_finite()
    {
        return None;
    }
    let (t0, t1) = (time_start.min(time_end), time_start.max(time_end));
    let (f0, f1) = (
        frequency_low.min(frequency_high),
        frequency_low.max(frequency_high),
    );
    if !(t1 > t0) || !(f1 > f0) {
        return None;
    }
    let x0 = figure_rect.left() + viewport.screen_space_x(t0);
    let x1 = figure_rect.left() + viewport.screen_space_x(t1);
    let y0 = figure_rect.top() + viewport.screen_space_y(f1);
    let y1 = figure_rect.top() + viewport.screen_space_y(f0);
    let rect = egui::Rect::from_min_max(
        egui::pos2(x0.min(x1), y0.min(y1)),
        egui::pos2(x0.max(x1), y0.max(y1)),
    )
    .intersect(figure_rect);
    rect.is_positive().then_some(rect)
}

/// Pointer distance in pixels from a conversion region edge that grabs it.
const CONVERT_REGION_HANDLE_TOLERANCE: f32 = 6.0;
/// Pointer distance in pixels from a conversion region corner that grabs it.
const CONVERT_REGION_CORNER_TOLERANCE: f32 = 8.0;

/// Screen-space corners of an open conversion region.
#[derive(Clone, Copy, Debug)]
struct ConvertRegionGeometry {
    x_start: f32,
    x_end: f32,
    y_low: f32,
    y_high: f32,
}

impl ConvertRegionGeometry {
    fn new(
        time_start: f64,
        time_end: f64,
        frequency_low: f64,
        frequency_high: f64,
        viewport: &Viewport,
        figure_rect: egui::Rect,
    ) -> Self {
        Self {
            x_start: figure_rect.left() + viewport.screen_space_x(time_start),
            x_end: figure_rect.left() + viewport.screen_space_x(time_end),
            y_low: figure_rect.top() + viewport.screen_space_y(frequency_low),
            y_high: figure_rect.top() + viewport.screen_space_y(frequency_high),
        }
    }
}

/// A draggable boundary or corner of an open conversion region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConvertRegionHandle {
    TimeStart,
    TimeEnd,
    FrequencyLow,
    FrequencyHigh,
    TimeStartFrequencyHigh,
    TimeEndFrequencyHigh,
    TimeStartFrequencyLow,
    TimeEndFrequencyLow,
}

impl ConvertRegionHandle {
    /// Edges before corners, so corners are registered later and take
    /// pointer priority where they overlap edges.
    const ALL: [Self; 8] = [
        Self::TimeStart,
        Self::TimeEnd,
        Self::FrequencyLow,
        Self::FrequencyHigh,
        Self::TimeStartFrequencyHigh,
        Self::TimeEndFrequencyHigh,
        Self::TimeStartFrequencyLow,
        Self::TimeEndFrequencyLow,
    ];

    fn cursor(self) -> egui::CursorIcon {
        match self {
            Self::TimeStart | Self::TimeEnd => egui::CursorIcon::ResizeHorizontal,
            Self::FrequencyLow | Self::FrequencyHigh => egui::CursorIcon::ResizeVertical,
            Self::TimeStartFrequencyHigh | Self::TimeEndFrequencyLow => {
                egui::CursorIcon::ResizeNwSe
            }
            Self::TimeEndFrequencyHigh | Self::TimeStartFrequencyLow => {
                egui::CursorIcon::ResizeNeSw
            }
        }
    }

    fn drags_time_start(self) -> bool {
        matches!(
            self,
            Self::TimeStart | Self::TimeStartFrequencyHigh | Self::TimeStartFrequencyLow
        )
    }

    fn drags_time_end(self) -> bool {
        matches!(
            self,
            Self::TimeEnd | Self::TimeEndFrequencyHigh | Self::TimeEndFrequencyLow
        )
    }

    fn drags_frequency_low(self) -> bool {
        matches!(
            self,
            Self::FrequencyLow | Self::TimeStartFrequencyLow | Self::TimeEndFrequencyLow
        )
    }

    fn drags_frequency_high(self) -> bool {
        matches!(
            self,
            Self::FrequencyHigh | Self::TimeStartFrequencyHigh | Self::TimeEndFrequencyHigh
        )
    }

    fn rect(self, geometry: &ConvertRegionGeometry, figure_rect: egui::Rect) -> Option<egui::Rect> {
        let edge = CONVERT_REGION_HANDLE_TOLERANCE;
        let corner = CONVERT_REGION_CORNER_TOLERANCE;
        let x_left = geometry.x_start.min(geometry.x_end);
        let x_right = geometry.x_start.max(geometry.x_end);
        let y_top = geometry.y_high.min(geometry.y_low);
        let y_bottom = geometry.y_high.max(geometry.y_low);
        let corner_rect = |x: f32, y: f32| {
            egui::Rect::from_min_max(
                egui::pos2(x - corner, y - corner),
                egui::pos2(x + corner, y + corner),
            )
        };
        let rect = match self {
            Self::TimeStart => egui::Rect::from_min_max(
                egui::pos2(geometry.x_start - edge, y_top),
                egui::pos2(geometry.x_start + edge, y_bottom),
            ),
            Self::TimeEnd => egui::Rect::from_min_max(
                egui::pos2(geometry.x_end - edge, y_top),
                egui::pos2(geometry.x_end + edge, y_bottom),
            ),
            Self::FrequencyLow => egui::Rect::from_min_max(
                egui::pos2(x_left, geometry.y_low - edge),
                egui::pos2(x_right, geometry.y_low + edge),
            ),
            Self::FrequencyHigh => egui::Rect::from_min_max(
                egui::pos2(x_left, geometry.y_high - edge),
                egui::pos2(x_right, geometry.y_high + edge),
            ),
            Self::TimeStartFrequencyHigh => corner_rect(geometry.x_start, geometry.y_high),
            Self::TimeEndFrequencyHigh => corner_rect(geometry.x_end, geometry.y_high),
            Self::TimeStartFrequencyLow => corner_rect(geometry.x_start, geometry.y_low),
            Self::TimeEndFrequencyLow => corner_rect(geometry.x_end, geometry.y_low),
        };
        let rect = rect.intersect(figure_rect);
        rect.is_positive().then_some(rect)
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_convert_region_handle_drag(
    handle: ConvertRegionHandle,
    pointer: egui::Pos2,
    viewport: &Viewport,
    figure_rect: egui::Rect,
    time_start: &mut f64,
    time_end: &mut f64,
    frequency_low: &mut f64,
    frequency_high: &mut f64,
) -> bool {
    let mut changed = false;
    if handle.drags_time_start() || handle.drags_time_end() {
        let time = viewport
            .canvas_x(pointer.x - figure_rect.left())
            .clamp(-1.0e9, 1.0e9);
        if handle.drags_time_start() {
            let new_value = time.min(*time_end);
            if *time_start != new_value {
                *time_start = new_value;
                changed = true;
            }
        } else {
            let new_value = time.max(*time_start);
            if *time_end != new_value {
                *time_end = new_value;
                changed = true;
            }
        }
    }
    if handle.drags_frequency_low() || handle.drags_frequency_high() {
        let frequency = viewport
            .canvas_y(pointer.y - figure_rect.top())
            .clamp(0.0, 1.0e12);
        if handle.drags_frequency_low() {
            let new_value = frequency.min(*frequency_high);
            if *frequency_low != new_value {
                *frequency_low = new_value;
                changed = true;
            }
        } else {
            let new_value = frequency.max(*frequency_low);
            if *frequency_high != new_value {
                *frequency_high = new_value;
                changed = true;
            }
        }
    }
    changed
}

fn paint_box_overlay(
    painter: &egui::Painter,
    rect: egui::Rect,
    show_left_right: bool,
    show_top_bottom: bool,
) {
    painter.rect_filled(
        rect,
        0.0,
        egui::Color32::from_rgba_unmultiplied(120, 180, 255, 32),
    );
    let stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(150, 200, 255));
    if show_top_bottom {
        painter.hline(rect.left()..=rect.right(), rect.top(), stroke);
        painter.hline(rect.left()..=rect.right(), rect.bottom(), stroke);
    }
    if show_left_right {
        painter.vline(rect.left(), rect.top()..=rect.bottom(), stroke);
        painter.vline(rect.right(), rect.top()..=rect.bottom(), stroke);
    }
}

/// Dashed rectangle used for the ghost preview of a converted clip.
fn paint_ghost_outline(painter: &egui::Painter, rect: egui::Rect) {
    painter.rect_filled(
        rect,
        0.0,
        egui::Color32::from_rgba_unmultiplied(255, 215, 120, 24),
    );
    let stroke = egui::Stroke::new(
        1.5,
        egui::Color32::from_rgba_unmultiplied(255, 215, 120, 190),
    );
    let paint_dashed = |start: egui::Pos2, end: egui::Pos2| {
        let delta = end - start;
        let length = delta.length();
        if length <= f32::EPSILON {
            return;
        }
        let direction = delta / length;
        let mut position = 0.0;
        while position < length {
            let segment_end = (position + 6.0).min(length);
            painter.line_segment(
                [
                    start + direction * position,
                    start + direction * segment_end,
                ],
                stroke,
            );
            position += 10.0;
        }
    };
    let top_left = rect.left_top();
    let top_right = rect.right_top();
    let bottom_left = rect.left_bottom();
    let bottom_right = rect.right_bottom();
    paint_dashed(top_left, top_right);
    paint_dashed(bottom_left, bottom_right);
    paint_dashed(top_left, bottom_left);
    paint_dashed(top_right, bottom_right);
}

/// Convert a within-clip box drag into conversion dialog bounds. A drag
/// narrower than the axis threshold yields a frequency-only or time-only
/// selection with the other pair of bounds unset.
fn clip_box_convert_prefill(
    clip_id: ClipId,
    start: egui::Pos2,
    end: egui::Pos2,
    clip_rect: egui::Rect,
    viewport: &Viewport,
    figure_rect: egui::Rect,
) -> Option<ConvertPrefill> {
    let clamp = |pos: egui::Pos2| {
        egui::pos2(
            pos.x.clamp(clip_rect.left(), clip_rect.right()),
            pos.y.clamp(clip_rect.top(), clip_rect.bottom()),
        )
    };
    let start = clamp(start);
    let end = clamp(end);
    let clip_time_start = viewport.canvas_x(clip_rect.left() - figure_rect.left());
    let clip_time_end = viewport.canvas_x(clip_rect.right() - figure_rect.left());
    let clip_freq_min = viewport.canvas_y(clip_rect.bottom() - figure_rect.top());
    let clip_freq_max = viewport.canvas_y(clip_rect.top() - figure_rect.top());
    let start_time = viewport.canvas_x(start.x - figure_rect.left());
    let end_time = viewport.canvas_x(end.x - figure_rect.left());
    let start_frequency = viewport.canvas_y(start.y - figure_rect.top());
    let end_frequency = viewport.canvas_y(end.y - figure_rect.top());
    let (time_range, frequency_range) = clip_box_bounds_from_document_corners(
        clip_time_start,
        clip_time_end,
        clip_freq_min,
        clip_freq_max,
        start_time,
        start_frequency,
        end_time,
        end_frequency,
        viewport.scale_x.abs(),
        viewport.scale_y.abs(),
    )?;
    let time_min = clip_time_start.min(clip_time_end);
    let time_max = clip_time_start.max(clip_time_end);
    let freq_min = clip_freq_min.min(clip_freq_max);
    let freq_max = clip_freq_min.max(clip_freq_max);
    Some(ConvertPrefill {
        clip_id,
        time_start: Some(time_range.map_or(time_min, |range| range.0)),
        time_end: Some(time_range.map_or(time_max, |range| range.1)),
        frequency_low: Some(frequency_range.map_or(freq_min, |range| range.0)),
        frequency_high: Some(frequency_range.map_or(freq_max, |range| range.1)),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragAxis {
    Time,
    Frequency,
}

impl DragAxis {
    fn label(self) -> &'static str {
        match self {
            DragAxis::Time => "Δ time:",
            DragAxis::Frequency => "Δ frequency:",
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
    /// The pointer was released; the popup stays open and the unit-aware
    /// field drives the delta until the drag is accepted or rejected.
    Editing,
}

#[derive(Clone, Debug)]
struct ClipDragMember {
    clip_id: ClipId,
    original: ClipDescriptor,
    start_index: isize,
    end_index: isize,
}

#[derive(Clone, Debug)]
struct ClipDragState {
    /// Anchor clip that owns the drag popup.
    clip_id: usize,
    /// All selected clips moved together by this drag, including the anchor.
    members: Vec<ClipDragMember>,
    /// Document ID the drag started in. A drag from a replaced document is
    /// discarded instead of applying its delta to whichever new clip reuses
    /// the old id.
    document_id: u64,
    /// Anchor descriptor as it was when the drag started. The document is
    /// never mutated until commit.
    original: ClipDescriptor,
    /// Pointer position where the primary press started.
    press_pos: egui::Pos2,
    axis: Option<DragAxis>,
    /// Signed delta in document units on the locked axis. The popup's
    /// unit-aware field edits this directly. It always holds the last value
    /// that parsed successfully.
    delta: f64,
    /// Raw text in the delta field. While the field is focused this is the
    /// user's text, which may be invalid; otherwise it mirrors `delta`.
    delta_text: String,
    /// The current `delta_text` could not be parsed. Commit is blocked until
    /// the text parses again, so malformed input cannot apply a stale delta.
    invalid: bool,
    /// The current drag delta is aligned to a snap target.
    snapped: bool,
    phase: DragPhase,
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

/// Time positions a dragged clip can snap to: the start and end of every clip
/// not being dragged, plus `t = 0`.
fn time_snap_targets(document: &DocumentView, dragged_clip_ids: &[ClipId]) -> Vec<f64> {
    let mut targets = vec![0.0];
    for (clip_id, clip) in &document.document.clips {
        if dragged_clip_ids.contains(clip_id) {
            continue;
        }
        let descriptor = &clip.descriptor;
        targets.push(descriptor.time(clip.chunks.start_index() as f64));
        targets.push(descriptor.time(clip.chunks.end_index() as f64));
    }
    targets
}

/// Adjust a raw time delta so the dragged clip's start or end snaps to the
/// nearest target within `threshold`, if any. Returns the adjusted delta and
/// whether it snapped.
fn snap_time_delta(
    original: &ClipDescriptor,
    start_index: isize,
    end_index: isize,
    raw_delta: f64,
    targets: &[f64],
    threshold: f64,
) -> (f64, bool) {
    if !raw_delta.is_finite() || !threshold.is_finite() || threshold < 0.0 {
        return (raw_delta, false);
    }
    let start = original.time(start_index as f64) + raw_delta;
    let end = original.time(end_index as f64) + raw_delta;
    let mut best: Option<(f64, f64)> = None;
    for &target in targets {
        if !target.is_finite() {
            continue;
        }
        for edge in [start, end] {
            let distance = (target - edge).abs();
            if distance <= threshold
                && best.is_none_or(|(best_distance, _)| distance < best_distance)
            {
                best = Some((distance, target - edge));
            }
        }
    }
    best.map_or((raw_delta, false), |(_, correction)| {
        (raw_delta + correction, true)
    })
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

/// Format a delta for the popup's text field, using the same units the
/// unit-aware widgets display.
fn format_drag_delta(axis: DragAxis, delta: f64) -> String {
    match axis {
        DragAxis::Time => format_duration_compact(delta),
        DragAxis::Frequency => format_frequency_delta(delta),
    }
}

/// Parse typed text with the unit-aware parser for the locked axis. Invalid
/// and non-finite text returns `None`; the caller keeps the last valid delta.
fn parse_drag_delta(axis: DragAxis, text: &str) -> Option<f64> {
    let delta = match axis {
        DragAxis::Time => parse_duration(text),
        DragAxis::Frequency => parse_frequency_delta(text),
    }?;
    delta.is_finite().then_some(delta)
}

/// A commit is a no-op when the popup's text is invalid, there is no locked
/// axis, the delta is non-finite, or the delta is exactly zero (which must not
/// touch the document or restart analysis).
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

/// Decide what a drag-popup frame asks for. Invalid text blocks Enter and
/// click-away (the popup stays open), so a parser rejection can never commit
/// the previous delta. Escape and Cancel still dismiss the popup.
fn clip_drag_outcome(
    escape: bool,
    cancel: bool,
    accept: bool,
    enter: bool,
    lost_focus: bool,
    pointer_outside: bool,
    invalid: bool,
) -> DragPopupOutcome {
    if escape || cancel {
        DragPopupOutcome::Reject
    } else if invalid {
        DragPopupOutcome::None
    } else if accept || enter || (lost_focus && pointer_outside) {
        DragPopupOutcome::Accept
    } else {
        DragPopupOutcome::None
    }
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

    // While the pointer is still down the drag owns the value; keep the text
    // field mirroring it. After release the user edits the text directly.
    if state.phase == DragPhase::Dragging {
        state.delta_text = format_drag_delta(axis, state.delta);
        state.invalid = false;
    }

    let popup_id = ui.scope_id().with(("clip_drag_popup", state.clip_id));
    let mut accept = false;
    let mut cancel = false;
    let mut lost_focus = false;

    let area_response = egui::Area::new(popup_id)
        .order(egui::Order::Tooltip)
        .fixed_pos(state.anchor + egui::vec2(16.0, 16.0))
        .constrain_to(canvas_rect)
        .show(ui.ctx(), |ui| {
            egui::Frame::group(ui.style())
                .fill(ui.visuals().window_fill)
                .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(axis.label());
                        let mut text = if state.phase == DragPhase::Dragging {
                            format_drag_delta(axis, state.delta)
                        } else {
                            state.delta_text.clone()
                        };
                        let mut edit = egui::TextEdit::singleline(&mut text)
                            .desired_width(120.0)
                            .id_salt(("clip_drag_delta_field", state.clip_id));
                        if state.invalid {
                            edit = edit.text_color(ui.visuals().error_fg_color);
                        }
                        let response = ui.add(edit);
                        if response.changed() {
                            state.delta_text = text.clone();
                            match parse_drag_delta(axis, &text) {
                                Some(delta) => {
                                    state.delta = delta;
                                    state.invalid = false;
                                }
                                None => state.invalid = true,
                            }
                        }
                        if state.phase == DragPhase::Editing && !state.focus_requested {
                            response.request_focus();
                            state.focus_requested = true;
                        }
                        if response.gained_focus() {
                            // Match the number widget: start with everything
                            // selected so typing replaces the value.
                            let mut edit_state = egui::TextEdit::load_state(ui.ctx(), response.id)
                                .unwrap_or_default();
                            edit_state.cursor.set_char_range(Some(
                                egui::text::CCursorRange::select_all_str(&text),
                            ));
                            edit_state.store(ui.ctx(), response.id);
                        }
                        lost_focus = response.lost_focus();
                        accept = ui.button("Apply").clicked();
                        cancel = ui.button("Cancel").clicked();
                    });
                });
        });

    // Defocus commits, but only when the pointer genuinely left the popup.
    // Clicking the popup's own label is not a click-away.
    let pointer_outside = ui
        .input(|i| i.pointer.interact_pos())
        .is_none_or(|pos| !area_response.response.rect.contains(pos));

    clip_drag_outcome(
        escape,
        cancel,
        accept,
        enter,
        lost_focus,
        pointer_outside,
        state.invalid,
    )
}

/// The descriptor a commit would write, or `None` when the drag is a no-op
/// (invalid text, zero or non-finite delta, or no locked axis). This keeps the
/// zero-delta rule testable without a document or GPU analysis.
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

/// The channel presets a context menu can offer at a pointer frequency.
#[derive(Debug, PartialEq)]
enum ChannelPresetMenu {
    /// No usable pointer frequency was captured.
    NoFrequency,
    /// Matching candidates, possibly empty when out of range.
    Candidates(Vec<ChannelCandidate>),
}

fn channel_preset_menu_state(
    channels: &ChannelPlanCatalog,
    frequency: Option<f64>,
) -> ChannelPresetMenu {
    match frequency.filter(|frequency| frequency.is_finite()) {
        Some(frequency) => ChannelPresetMenu::Candidates(channels.candidates(frequency)),
        None => ChannelPresetMenu::NoFrequency,
    }
}

/// Which of a clip's two overlapping responses received a secondary click.
///
/// The name bar is registered after the clip body, so egui routes the click
/// there whenever the bar is interactive. Both responses must select the clip
/// and open the same context menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipSecondaryClick {
    None,
    Body,
    NameBar,
}

/// Which content a clip context menu targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipContextTarget {
    Clip,
    Region,
}

fn clip_secondary_click(body: bool, name_bar: Option<bool>) -> ClipSecondaryClick {
    if body {
        ClipSecondaryClick::Body
    } else if name_bar == Some(true) {
        ClipSecondaryClick::NameBar
    } else {
        ClipSecondaryClick::None
    }
}

/// Entries shared by the clip body and clip name-bar context menus.
#[allow(clippy::too_many_arguments)]
fn clip_context_menu(
    ui: &mut egui::Ui,
    clip_id: ClipId,
    channels: &ChannelPlanCatalog,
    frequency: Option<f64>,
    document_edits: &mut Vec<DocumentEditIntent>,
    open_clip_settings: &mut Option<ClipId>,
    open_convert: &mut Option<ConvertPrefill>,
    open_clip_edit: &mut Option<(ClipEditKind, ConvertPrefill)>,
    region: Option<ConvertPrefill>,
    copy_region_override: Option<ConvertPrefill>,
    clipboard_action: &mut Option<ClipboardAction>,
    copy_region: &mut Option<ConvertPrefill>,
    continuous_start_time: Option<f64>,
    target: ClipContextTarget,
    processor_id: Option<ProcessorId>,
    clip_is_recording: bool,
    clip_direction: ClipDirection,
) {
    match target {
        ClipContextTarget::Clip => {
            if ui
                .add_enabled(!clip_is_recording, egui::Button::new("Cut clip"))
                .clicked()
            {
                *clipboard_action = Some(ClipboardAction::Cut);
                ui.close();
            }
            if ui.button("Copy clip").clicked() {
                *clipboard_action = Some(ClipboardAction::Copy);
                *copy_region = None;
                ui.close();
            }
        }
        ClipContextTarget::Region => {
            if ui.button("Copy region").clicked() {
                *clipboard_action = Some(ClipboardAction::Copy);
                *copy_region = copy_region_override;
                ui.close();
            }
        }
    }
    let (next_direction, next_label, next_icon) = match clip_direction {
        ClipDirection::Receive => (
            ClipDirection::Transmit,
            "Change direction to transmit",
            ui_glyphs::OUTBOX,
        ),
        ClipDirection::Transmit => (
            ClipDirection::Receive,
            "Change direction to receive",
            ui_glyphs::INBOX,
        ),
    };
    if ui
        .add_enabled(
            !clip_is_recording,
            egui::Button::new(format!("{next_icon} {next_label}")),
        )
        .on_disabled_hover_text("A recording clip stays Receive.")
        .clicked()
    {
        document_edits.push(DocumentEditIntent::SetClipDirection {
            clip_id,
            direction: next_direction,
        });
        ui.close();
    }
    ui.separator();
    let prefill = region.unwrap_or(ConvertPrefill {
        clip_id,
        ..Default::default()
    });
    if ui.button("Convert...").clicked() {
        *open_convert = Some(prefill);
        ui.close();
    }
    if ui.button("Zero...").clicked() {
        *open_clip_edit = Some((ClipEditKind::Zero, prefill));
        ui.close();
    }
    if ui.button("Noise...").clicked() {
        *open_clip_edit = Some((ClipEditKind::Noise, prefill));
        ui.close();
    }
    if ui.button("Spectrogram settings...").clicked() {
        *open_clip_settings = Some(clip_id);
        ui.close();
    }
    if let Some(processor_id) = processor_id {
        ui.separator();
        if ui.button("Delete processor").clicked() {
            document_edits.push(DocumentEditIntent::RemoveProcessor { processor_id });
            ui.close();
        }
    }
    ui.separator();
    match target {
        ClipContextTarget::Region => {
            let frequency_range = copy_region_override.or(region).and_then(|prefill| {
                let low = prefill.frequency_low?;
                let high = prefill.frequency_high?;
                (low.is_finite() && high.is_finite()).then_some((low, high))
            });
            if let Some((low, high)) = frequency_range {
                channel_preset_menu_in_range(
                    ui,
                    channels,
                    frequency,
                    low,
                    high,
                    document_edits,
                    continuous_start_time,
                );
            } else {
                channel_preset_menu(
                    ui,
                    channels,
                    frequency,
                    document_edits,
                    continuous_start_time,
                );
            }
        }
        ClipContextTarget::Clip => {
            channel_preset_menu(
                ui,
                channels,
                frequency,
                document_edits,
                continuous_start_time,
            );
        }
    }
}

/// Render the channel-preset entries and emit the chosen processor edit.
///
/// Shared by the canvas-background and clip context menus so both offer the
/// same candidates and create the same processor defaults.
fn channel_preset_menu(
    ui: &mut egui::Ui,
    channels: &ChannelPlanCatalog,
    frequency: Option<f64>,
    document_edits: &mut Vec<DocumentEditIntent>,
    continuous_start_time: Option<f64>,
) {
    match channel_preset_menu_state(channels, frequency) {
        ChannelPresetMenu::NoFrequency => {
            ui.label("No channel presets available.");
        }
        ChannelPresetMenu::Candidates(candidates) if candidates.is_empty() => {
            ui.label("No channel presets at this frequency.");
        }
        ChannelPresetMenu::Candidates(candidates) => {
            draw_channel_preset_candidates(ui, candidates, document_edits, continuous_start_time);
        }
    }
}

fn channel_preset_menu_in_range(
    ui: &mut egui::Ui,
    channels: &ChannelPlanCatalog,
    frequency: Option<f64>,
    frequency_low: f64,
    frequency_high: f64,
    document_edits: &mut Vec<DocumentEditIntent>,
    continuous_start_time: Option<f64>,
) {
    let mut candidates = channels.candidates_in_range(frequency_low, frequency_high);
    if let Some(frequency) = frequency.filter(|frequency| frequency.is_finite()) {
        for candidate in channels.candidates(frequency) {
            let duplicate = candidates.iter().any(|existing| {
                existing.plan_name == candidate.plan_name
                    && existing.processor_key == candidate.processor_key
                    && existing.frequency == candidate.frequency
            });
            if !duplicate {
                candidates.push(candidate);
            }
        }
    }
    candidates.sort_by(|a, b| {
        a.frequency
            .partial_cmp(&b.frequency)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.plan_name.cmp(&b.plan_name))
            .then_with(|| a.processor_key.cmp(&b.processor_key))
    });
    if candidates.is_empty() {
        ui.label("No channel presets in this region.");
        return;
    }
    draw_channel_preset_candidates(ui, candidates, document_edits, continuous_start_time);
}

fn draw_channel_preset_candidates(
    ui: &mut egui::Ui,
    candidates: Vec<ChannelCandidate>,
    document_edits: &mut Vec<DocumentEditIntent>,
    continuous_start_time: Option<f64>,
) {
    for candidate in candidates {
        if ui.button(candidate.menu_label()).clicked() {
            if let Some(parameters) = candidate.specific_parameters() {
                document_edits.push(DocumentEditIntent::AddProcessor {
                    parameters,
                    start_time: continuous_start_time,
                    name: Some(candidate.title()),
                });
            }
            ui.close();
        }
    }
}

/// Return the clip-move edit for a drag's proposed delta, if it commits.
/// A zero delta, invalid input, or a vanished clip is a no-op.
fn commit_clip_drag(document: &DocumentView, state: &ClipDragState) -> Option<DocumentEditIntent> {
    drag_commit_value(state)?;
    let axis = state.axis?;
    if state.members.is_empty() {
        return None;
    }
    if state
        .members
        .iter()
        .any(|member| !document.document.clips.contains_key(&member.clip_id))
    {
        return None;
    }
    let clip_ids: Vec<ClipId> = state.members.iter().map(|member| member.clip_id).collect();
    let (time_delta, frequency_delta) = match axis {
        DragAxis::Time => (Some(state.delta), None),
        DragAxis::Frequency => (None, Some(state.delta)),
    };
    Some(DocumentEditIntent::MoveClips {
        clip_ids,
        time_delta,
        frequency_delta,
    })
}

/// Whether a secondary-button drag should zoom the canvas.
///
/// A right-click without movement is not a drag and still reaches the context
/// menus. The distance threshold is egui's own click distance, so the gesture
/// is either a click or a drag and never both. The zoom is exclusive: it does
/// not run while the clip-drag backdrop is up or while another widget owns a
/// primary drag, so a secondary drag can never edit a clip or stream behind
/// an overlay. The press must have started inside the canvas.
fn right_drag_zooms(
    press_origin: Option<egui::Pos2>,
    pointer: Option<egui::Pos2>,
    canvas_rect: egui::Rect,
    max_click_dist: f32,
    popup_open: bool,
    another_widget_drags: bool,
) -> bool {
    if popup_open || another_widget_drags {
        return false;
    }
    match (press_origin, pointer) {
        (Some(origin), Some(pointer)) => {
            canvas_rect.contains(origin) && (pointer - origin).length() > max_click_dist
        }
        _ => false,
    }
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
    let (zoom_x, zoom_y) = uniform_zoom_factors(viewport, zoom, min_scale, max_zoom);
    viewport.scale_x *= zoom_x;
    viewport.scale_y *= zoom_y;
    viewport.translation_x = anchor.x as f64
        - (anchor.x as f64 - viewport.translation_x) * (viewport.scale_x / old_scale_x);
    viewport.translation_y = anchor.y as f64
        - (anchor.y as f64 - viewport.translation_y) * (viewport.scale_y / old_scale_y);
}

/// Per-axis zoom factors for an aspect-preserving (square) zoom.
///
/// Both axes use the same factor unless the current scales cannot satisfy
/// their limits together; when either axis reaches its scale limit, both stop
/// so the axes stay in step.
fn uniform_zoom_factors(
    viewport: &Viewport,
    zoom: f64,
    min_scale: egui::Vec2,
    max_zoom: f32,
) -> (f64, f64) {
    let min_x = min_scale.x as f64 / viewport.scale_x;
    let max_x = min_scale.x as f64 * max_zoom as f64 / viewport.scale_x;
    let min_y = min_scale.y as f64 / viewport.scale_y;
    let max_y = min_scale.y as f64 * max_zoom as f64 / viewport.scale_y;

    let min_factor = min_x.max(min_y);
    let max_factor = max_x.min(max_y);
    if min_factor <= max_factor {
        let factor = zoom.clamp(min_factor, max_factor);
        (factor, factor)
    } else {
        (zoom.clamp(min_x, max_x), zoom.clamp(min_y, max_y))
    }
}

/// Clamp horizontal panning to the soft time bounds.
///
/// When zoomed out wider than the bounds, the viewport may extend past them but
/// must still cover the bounds, so the bounds cannot be scrolled out of view.
fn clamp_time_viewport(viewport: &mut Viewport, width: f64, limit_min: f64, limit_max: f64) {
    if !width.is_finite() || width <= 0.0 || viewport.scale_x <= 0.0 {
        return;
    }
    let visible_left = -viewport.translation_x / viewport.scale_x;
    let span = width / viewport.scale_x;
    let min_left = limit_min.min(limit_max - span);
    let max_left = limit_min.max(limit_max - span);
    let clamped_left = visible_left.clamp(min_left, max_left);
    viewport.translation_x = -clamped_left * viewport.scale_x;
}

/// Whether `time` lies within the `width`-pixel viewport.
fn time_is_in_viewport(viewport: &Viewport, time: f64, width: f64) -> bool {
    let time_x = viewport.scale_x * time;
    let viewport_left = -viewport.translation_x;
    time_x >= viewport_left && time_x <= viewport_left + width
}

/// Pan horizontally only if `time` is outside the `width`-pixel viewport,
/// aligning it to the nearest edge.
fn reveal_time_in_viewport(viewport: &mut Viewport, time: f64, width: f64) {
    let time_x = viewport.scale_x * time;
    let viewport_left = -viewport.translation_x;
    let viewport_right = viewport_left + width;

    // If the time is offscreen to the left, left-align it
    if time_x < viewport_left {
        viewport.translation_x = -time_x;
    }
    // If the time is offscreen to the right, right-align it
    else if time_x > viewport_right {
        viewport.translation_x = -(time_x - width);
    }
}

/// Frequency extent of the hardware RX and TX channels currently present,
/// including their sample-rate/bandwidth span.
fn present_radio_channel_frequency_range(hardware_params: &HardwareParams) -> Option<(f64, f64)> {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    let mut include = |frequency: Option<f64>, sample_rate: Option<f64>, bandwidth: Option<f64>| {
        let Some(frequency) = frequency.filter(|value| value.is_finite()) else {
            return;
        };
        let sample_rate_half = sample_rate
            .filter(|value| value.is_finite())
            .map(|value| 0.5 * value.abs())
            .unwrap_or(0.0);
        let bandwidth_half = bandwidth
            .filter(|value| value.is_finite())
            .map(|value| 0.5 * value.abs())
            .unwrap_or(0.0);
        let half_span = sample_rate_half.max(bandwidth_half);
        low = low.min(frequency - half_span);
        high = high.max(frequency + half_span);
    };
    for device in hardware_params.devices.values() {
        if !matches!(device.state, HardwareDeviceState::Active) {
            continue;
        }
        for stream in &device.rx_streams {
            if matches!(stream.runtime.state, HardwareStreamState::Active) {
                include(stream.frequency, stream.sample_rate, stream.bandwidth);
            }
        }
        for stream in &device.tx_streams {
            if matches!(stream.runtime.state, HardwareStreamState::Active) {
                include(stream.frequency, stream.sample_rate, stream.bandwidth);
            }
        }
    }
    (low.is_finite() && high.is_finite() && high >= low).then_some((low, high))
}

/// Zoom the frequency axis to include `min_frequency..=max_frequency`, adding
/// a small margin and staying within the configured frequency bounds.
#[allow(clippy::too_many_arguments)]
fn fit_viewport_frequency_range(
    viewport: &mut Viewport,
    min_frequency: f64,
    max_frequency: f64,
    canvas_height: f64,
    highest_frequency: f64,
    min_scale_y: f64,
    max_zoom: f64,
) {
    if !min_frequency.is_finite()
        || !max_frequency.is_finite()
        || !canvas_height.is_finite()
        || canvas_height <= 0.0
        || !highest_frequency.is_finite()
        || highest_frequency <= 0.0
    {
        return;
    }
    let low = min_frequency.min(max_frequency).max(0.0);
    let high = min_frequency.max(max_frequency).min(highest_frequency);
    if high < low {
        return;
    }
    let raw_span = high - low;
    let margin = if raw_span > 0.0 {
        raw_span * 0.05
    } else {
        (high.abs() * 1e-3).max(1.0)
    };
    let view_low = (low - margin).max(0.0);
    let view_high = (high + margin).min(highest_frequency);
    let span = view_high - view_low;
    if !(span > 0.0) || !span.is_finite() {
        return;
    }
    let min_scale = min_scale_y.max(f64::MIN_POSITIVE);
    let max_scale = min_scale * max_zoom.max(1.0);
    let scale_y = (canvas_height / span).clamp(min_scale, max_scale);
    viewport.scale_y = scale_y;
    viewport.translation_y = view_high * scale_y;
}

pub fn ui(
    shared: &SharedState,
    ui: &mut egui::Ui,
    viewport: &mut Viewport,
    pending_frequency_viewport: Option<(f64, f64)>,
    startup_frequency_fit_allowed: bool,
    document: &DocumentView,
    document_graphics: &mut DocumentGraphics,
    playhead: &mut f64,
    dt: f64,
    hardware_params: &HardwareParams,
    bands_info: &BandsInfo,
    channels: &ChannelPlanCatalog,
    playback_enabled: bool,
    loop_active: bool,
    loop_duration: f64,
    scroll_to_playhead: bool,
    processor_graphics: &mut ProcessorGraphics,
    document_id: u64,
    clipboard_has_clips: bool,
    continuous_start_time: Option<f64>,
    convert_regions: &[ConvertPrefill],
    convert_ghosts: &[ConvertGhost],
) -> CanvasOutput {
    let mut document_edits = Vec::new();
    let mut hardware_edits = Vec::new();
    let mut delete_selected_clips = false;
    let mut open_clip_settings: Option<ClipId> = None;
    let mut clipboard_action = None;
    let mut copy_region: Option<ConvertPrefill> = None;
    let mut open_convert: Option<ConvertPrefill> = None;
    let mut open_clip_edit: Option<(ClipEditKind, ConvertPrefill)> = None;
    let mut committed_region: Option<ConvertPrefill> = None;
    let mut convert_region_updates: Vec<ConvertPrefill> = Vec::new();
    let mut cleared_regions: Vec<ClipId> = Vec::new();
    let mut convert_regions: Vec<ConvertPrefill> = convert_regions.to_vec();
    let mut box_overlay: Option<BoxOverlay> = None;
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
        .allocate_rect(timeline_rect, egui::Sense::click_and_drag())
        .on_hover_cursor(egui::CursorIcon::Text);

    // Frequency-axis label strip: dragging on it starts a frequency-only
    // selection, matching the time-only selection a drag on the timeline axis
    // starts. The strip stops short of the RX-stream and band bars.
    let frequency_axis_rect = egui::Rect::from_min_max(
        egui::pos2(
            figure_rect.left() - FREQUENCY_AXIS_STRIP_WIDTH,
            figure_rect.top(),
        ),
        egui::pos2(figure_rect.left(), figure_rect.bottom()),
    )
    .intersect(ui_rect);
    let frequency_axis_response = ui.interact(
        frequency_axis_rect,
        ui.scope_id().with("frequency_axis_selection"),
        egui::Sense::click_and_drag(),
    );

    // Allocate the figure region. Background primary drags draw a box-selection
    // rectangle; clips and overlays register later and keep pointer priority.
    let figure_response = ui.allocate_rect(figure_rect, egui::Sense::click_and_drag());

    let figure_size = figure_rect.size();
    let min_scale_y = figure_size.y / highest_freq as f32;
    let loop_duration = if loop_duration.is_finite() && loop_duration > 0.0 {
        loop_duration
    } else {
        crate::preferences::DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS
    };
    let min_scale_x = if loop_active {
        // When continuous mode is active, set min_scale_x so the entire loop fits in the viewport
        figure_size.x / loop_duration as f32
    } else {
        min_scale_y * 1e6 // Difference in dynamic range between default scales of X and Y axes
    };
    let min_scale = vec2(min_scale_x, min_scale_y);
    let max_zoom = 1e9;

    // On first layout, show the full default time range so the timeline
    // starts at its widest default view. Keep refitting while the layout is
    // still settling, but stop as soon as the viewport is changed.
    let startup_time_viewport_fit_id = ui.scope_id().with("startup_viewport_time_fit");
    let previous_time_fit = ui.ctx().memory(|memory| {
        memory
            .data
            .get_temp::<StartupTimeViewportFit>(startup_time_viewport_fit_id)
    });
    match previous_time_fit {
        Some(fit) if fit.active => {
            let scale_tolerance = 1e-9 * fit.scale_x.abs().max(1.0);
            let translation_tolerance = 1e-9 * fit.translation_x.abs().max(fit.scale_x).max(1.0);
            let viewport_matches_fit = (viewport.scale_x - fit.scale_x).abs() <= scale_tolerance
                && (viewport.translation_x - fit.translation_x).abs() <= translation_tolerance;
            if !viewport_matches_fit {
                ui.ctx().memory_mut(|memory| {
                    memory.data.insert_temp(
                        startup_time_viewport_fit_id,
                        StartupTimeViewportFit {
                            active: false,
                            ..fit
                        },
                    )
                });
            } else if figure_size.x > 0.0 && (figure_size.x - fit.width).abs() > 0.5 {
                fit_time_viewport(
                    viewport,
                    figure_size.x as f64,
                    EMPTY_DOCUMENT_TIME_MIN,
                    EMPTY_DOCUMENT_TIME_MAX,
                );
                ui.ctx().memory_mut(|memory| {
                    memory.data.insert_temp(
                        startup_time_viewport_fit_id,
                        StartupTimeViewportFit {
                            active: true,
                            width: figure_size.x,
                            scale_x: viewport.scale_x,
                            translation_x: viewport.translation_x,
                        },
                    )
                });
            }
        }
        Some(_) => {}
        None => {
            let default_viewport = Viewport::new();
            let viewport_is_default = (viewport.scale_x - default_viewport.scale_x).abs()
                <= 1e-9 * default_viewport.scale_x.abs().max(1.0)
                && (viewport.translation_x - default_viewport.translation_x).abs() <= 1e-9;
            let mut fit_state = StartupTimeViewportFit {
                active: false,
                width: figure_size.x,
                scale_x: viewport.scale_x,
                translation_x: viewport.translation_x,
            };
            if viewport_is_default && figure_size.x > 0.0 {
                fit_time_viewport(
                    viewport,
                    figure_size.x as f64,
                    EMPTY_DOCUMENT_TIME_MIN,
                    EMPTY_DOCUMENT_TIME_MAX,
                );
                fit_state = StartupTimeViewportFit {
                    active: true,
                    width: figure_size.x,
                    scale_x: viewport.scale_x,
                    translation_x: viewport.translation_x,
                };
            }
            ui.ctx().memory_mut(|memory| {
                memory
                    .data
                    .insert_temp(startup_time_viewport_fit_id, fit_state)
            });
        }
    }

    if let Some((center, span)) = pending_frequency_viewport
        && center.is_finite()
        && span.is_finite()
        && span > 0.0
        && figure_size.y > 0.0
    {
        let height = figure_size.y as f64;
        viewport.scale_y = height / span;
        viewport.translation_y = center * viewport.scale_y + height / 2.0;
    }

    // Until hardware streams finish activating, retry the initial frequency
    // fit; a restored or explicitly configured frequency viewport suppresses
    // the hardware auto-fit, and once fitted the viewport stays user-controlled.
    let startup_viewport_fit_id = ui.scope_id().with("startup_viewport_frequency_fit");
    if startup_frequency_fit_allowed
        && !ui.ctx().memory(|memory| {
            memory
                .data
                .get_temp::<bool>(startup_viewport_fit_id)
                .unwrap_or(false)
        })
        && let Some((min_frequency, max_frequency)) =
            present_radio_channel_frequency_range(hardware_params)
    {
        fit_viewport_frequency_range(
            viewport,
            min_frequency,
            max_frequency,
            figure_size.y as f64,
            highest_freq,
            min_scale.y as f64,
            max_zoom as f64,
        );
        ui.ctx()
            .memory_mut(|memory| memory.data.insert_temp(startup_viewport_fit_id, true));
    }

    // Get clip drag state from egui memory. Read it before the zoom handlers:
    // its foreground backdrop must suppress the raw-pointer right-drag zoom.
    // A drag that started before the document was replaced is discarded: clip
    // ids restart per document, so it would otherwise act on an unrelated new
    // clip.
    let clip_drag_state_id = ui.scope_id().with("clip_drag_state");
    let mut clip_drag_state: Option<ClipDragState> = ui.ctx().memory_mut(|m| {
        let stored = m
            .data
            .get_temp::<Option<ClipDragState>>(clip_drag_state_id)
            .flatten()
            .clone();
        match stored {
            Some(state) if state.document_id == document_id => Some(state),
            Some(_) => {
                m.data
                    .insert_temp(clip_drag_state_id, None::<ClipDragState>);
                None
            }
            None => None,
        }
    });
    let clip_drag_popup_open = clip_drag_state
        .as_ref()
        .is_some_and(|state| state.axis.is_some());

    let canvas_box_select_id = ui.scope_id().with("canvas_box_select");
    let mut canvas_box_select: Option<CanvasBoxSelectState> = ui.ctx().memory_mut(|m| {
        let stored = m
            .data
            .get_temp::<Option<CanvasBoxSelectState>>(canvas_box_select_id)
            .flatten()
            .clone();
        match stored {
            Some(state) if state.document_id == document_id => Some(state),
            Some(_) => {
                m.data
                    .insert_temp(canvas_box_select_id, None::<CanvasBoxSelectState>);
                None
            }
            None => None,
        }
    });

    // Sticky viewport tracking for continuous mode
    let sticky_viewport_id = ui.scope_id().with("sticky_viewport_translation");
    let prev_translation_x: Option<f64> = ui
        .ctx()
        .memory_mut(|m| *m.data.get_temp_mut_or_default(sticky_viewport_id));

    let follow_state_id = ui.scope_id().with("playhead_follow_state");
    let mut follow_state: PlayheadFollowState = ui
        .ctx()
        .memory_mut(|m| *m.data.get_temp_mut_or_default(follow_state_id));
    // A viewport edit from outside the canvas (for example viewport_set)
    // counts as a user viewport change during the operation.
    let mut viewport_changed_by_user = playback_enabled
        && follow_state.moving
        && follow_state
            .last_viewport
            .is_some_and(|last| last != ViewportSnapshot::capture(viewport));
    let viewport_before_input = ViewportSnapshot::capture(viewport);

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
            let (zoom_x, zoom_y) = uniform_zoom_factors(viewport, zoom, min_scale, max_zoom);
            viewport.scale_x *= zoom_x;
            viewport.scale_y *= zoom_y;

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

    // Handle right mouse button drag for zooming. Read the raw pointer state
    // instead of the canvas response: clips and processor overlays register
    // later and own the press, but a right-drag over them must still zoom like
    // the empty canvas. A right-click without movement is not a drag and still
    // reaches the widget's context menu. Widget drags are primary-button-only,
    // so a secondary drag never edits a widget; the zoom also yields while the
    // clip-drag backdrop or another primary drag is active.
    let max_click_dist = ui
        .ctx()
        .options(|options| options.input_options.max_click_dist);
    let another_widget_drags = ui.input(|i| i.pointer.primary_down())
        && ui.ctx().dragged_id().is_some_and(|id| id != ui_response.id);
    let (secondary_down, secondary_origin, secondary_pointer, secondary_delta) = ui.input(|i| {
        (
            i.pointer.button_down(egui::PointerButton::Secondary),
            i.pointer.press_origin(),
            i.pointer.latest_pos(),
            i.pointer.delta(),
        )
    });
    if secondary_down
        && right_drag_zooms(
            secondary_origin,
            secondary_pointer,
            ui_rect,
            max_click_dist,
            clip_drag_popup_open,
            another_widget_drags,
        )
    {
        let old_scale_x = viewport.scale_x;
        let old_scale_y = viewport.scale_y;
        let (zoom_x, zoom_y) = drag_zoom_factors(secondary_delta);
        viewport.scale_x *= zoom_x;
        viewport.scale_y *= zoom_y;
        viewport.scale_x = viewport
            .scale_x
            .clamp(min_scale.x as f64, (min_scale.x * max_zoom) as f64);
        viewport.scale_y = viewport
            .scale_y
            .clamp(min_scale.y as f64, (min_scale.y * max_zoom) as f64);
        // Keep pointer position stationary
        if let Some(pointer_pos) = secondary_pointer {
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

    viewport_changed_by_user |= ViewportSnapshot::capture(viewport) != viewport_before_input;

    //let max_translation_x =
    //    (viewport.scale_x * overall_size.x as f64 - figure_size.x as f64).max(0.0);
    let max_translation_y = (viewport.scale_y * highest_freq - figure_size.y as f64).max(0.0);
    let offset_y = figure_size.y as f64;

    // Clamp translation_x in continuous mode to keep viewport within loop window
    let new_translation_x = if loop_active {
        let loop_start_time = *playhead - loop_duration;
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
        reveal_time_in_viewport(viewport, *playhead, figure_size.x as f64);
    }

    // Soft time bounds: +/- 5 s around the current clip range, or a default
    // range when the document is empty. These apply outside continuous mode,
    // which clamps to its loop window above.
    if !loop_active {
        let (limit_min, limit_max) = match (
            document.document.earliest_time(),
            document.document.latest_time(),
        ) {
            (Some(earliest), Some(latest)) => (
                earliest - TIME_VIEWPORT_MARGIN,
                latest + TIME_VIEWPORT_MARGIN,
            ),
            _ => (EMPTY_DOCUMENT_TIME_MIN, EMPTY_DOCUMENT_TIME_MAX),
        };
        clamp_time_viewport(viewport, figure_size.x as f64, limit_min, limit_max);
    }

    // While the playhead is moving, keep it in view. A user viewport change
    // that moves it out of view frees the viewport; putting the playhead back
    // into view resumes following. Auto-follow runs after the soft time clamp
    // so following the playhead can move beyond the clip margins.
    if playback_enabled {
        if !follow_state.moving {
            follow_state.freed = false;
        }
        follow_state.moving = true;
        let playhead_visible = time_is_in_viewport(viewport, *playhead, figure_size.x as f64);
        if follow_state.freed {
            if playhead_visible {
                follow_state.freed = false;
            }
        } else if viewport_changed_by_user && !playhead_visible {
            follow_state.freed = true;
        }
    } else {
        follow_state.moving = false;
        follow_state.freed = false;
    }
    let follow_playhead = playback_enabled && !follow_state.freed;
    if follow_playhead {
        reveal_time_in_viewport(viewport, *playhead, figure_size.x as f64);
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

            let stroke = if val == 0.0 {
                egui::Stroke::new(2.0, gridline_stroke.color)
            } else {
                gridline_stroke
            };
            painter.vline(x, figure_rect.top()..=figure_rect.bottom(), stroke);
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

    // Hardware streams (RX and TX)
    let device_names = minimal_device_names(&hardware_params.devices);
    let mut stream_views = Vec::new();
    for (device_id, device_params) in &hardware_params.devices {
        if !matches!(device_params.state, HardwareDeviceState::Active) {
            continue;
        }
        let device_name = device_names
            .get(device_id)
            .map(String::as_str)
            .unwrap_or(device_id);
        for (channel_idx, stream) in device_params.rx_streams.iter().enumerate() {
            if !matches!(stream.runtime.state, HardwareStreamState::Active) {
                continue;
            }
            let Some(active_info) = stream.capabilities() else {
                continue;
            };
            let (Some(frequency), Some(sample_rate)) = (stream.frequency, stream.sample_rate)
            else {
                continue;
            };
            let bandwidth = stream
                .bandwidth
                .map(|bw| clamp_to_range(bw, active_info.bandwidth_min, active_info.bandwidth_max));
            stream_views.push(HardwareStreamView {
                direction: StreamDirection::Rx,
                device_id,
                device_name,
                stream_index: channel_idx,
                multiple_streams: device_params.rx_streams.len() > 1,
                capabilities: active_info,
                frequency,
                sample_rate,
                bandwidth,
            });
        }
        for (channel_idx, stream) in device_params.tx_streams.iter().enumerate() {
            if !matches!(stream.runtime.state, HardwareStreamState::Active) {
                continue;
            }
            let Some(active_info) = stream.capabilities() else {
                continue;
            };
            let (Some(frequency), Some(sample_rate)) = (stream.frequency, stream.sample_rate)
            else {
                continue;
            };
            let bandwidth = stream
                .bandwidth
                .map(|bw| clamp_to_range(bw, active_info.bandwidth_min, active_info.bandwidth_max));
            stream_views.push(HardwareStreamView {
                direction: StreamDirection::Tx,
                device_id,
                device_name,
                stream_index: channel_idx,
                multiple_streams: device_params.tx_streams.len() > 1,
                capabilities: active_info,
                frequency,
                sample_rate,
                bandwidth,
            });
        }
    }
    for view in &stream_views {
        let direction = view.direction;
        let device_id = view.device_id;
        let device_name = view.device_name;
        let channel_idx = view.stream_index;
        let multiple_streams = view.multiple_streams;
        let active_info = view.capabilities;
        let current_freq = view.frequency;
        let sample_rate = view.sample_rate;
        let min_sample_rate = active_info.sample_rate_min;
        let max_sample_rate = active_info.sample_rate_max;
        let min_bandwidth = active_info.bandwidth_min;
        let max_bandwidth = active_info.bandwidth_max;
        // The visualization uses the configured bandwidth, which may be
        // wider than the sample rate; the part outside the box is ghosted.
        let display_bandwidth = view.bandwidth;
        let direction_label = match direction {
            StreamDirection::Rx => "RX",
            StreamDirection::Tx => "TX",
        };
        let direction_icon = match direction {
            StreamDirection::Rx => ui_glyphs::INBOX,
            StreamDirection::Tx => ui_glyphs::OUTBOX,
        };
        let bar_offset = match direction {
            StreamDirection::Rx => RX_STREAM_BAR_OFFSET,
            StreamDirection::Tx => TX_STREAM_BAR_OFFSET,
        };
        let rect_left = figure_rect.left() - bar_offset;
        let rect = rx_stream_bar_rect(
            figure_rect.top(),
            viewport,
            current_freq,
            sample_rate,
            rect_left,
            RX_STREAM_BAR_WIDTH,
        );
        let visible_rect = rx_stream_visible_bar_rect(rect, ui_rect);
        if !visible_rect.is_positive() {
            // No part of the sample-rate span is on-screen: nothing to
            // draw or interact with.
            continue;
        }
        // The response uses the full sample-rate box; the solid part is
        // clipped to the visible intersection and the rest is ghosted.
        let response_rect = rx_stream_response_rect(rect);
        let filter = display_bandwidth
            .and_then(|bw| rx_stream_passband_y(rect, sample_rate, bw))
            .and_then(|(low, high)| RxStreamFilterGeometry::new(response_rect, low, high));
        // The skirts may sit outside the sample-rate box. Include them in
        // the widget so a press on a ghost skirt still starts a bandwidth
        // drag.
        let interaction_rect = filter.as_ref().map_or(visible_rect, |filter| {
            let (top, bottom) = filter.passband_bounds();
            egui::Rect::from_min_max(
                egui::pos2(visible_rect.left(), visible_rect.top().min(top)),
                egui::pos2(visible_rect.right(), visible_rect.bottom().max(bottom)),
            )
            .expand2(egui::vec2(0.0, RX_STREAM_HANDLE_TOLERANCE))
            .intersect(ui_rect)
        });

        let response = ui.allocate_rect(interaction_rect, egui::Sense::click_and_drag());
        let visuals = ui.visuals().widgets.style(&response);

        // Draw the bar frame.
        painter.rect(
            rect,
            visuals.corner_radius,
            visuals.bg_fill,
            visuals.fg_stroke,
            egui::StrokeKind::Outside,
        );

        // The label anchors to the visible part of the bar so it stays
        // on-screen when the sample-rate span overflows the figure. The
        // bar's own frequency mapping is unchanged. The label is vertical
        // in the left column, reading bottom-to-top.
        let label_rect = rx_stream_label_rect(visible_rect);
        let stream_label = if multiple_streams {
            format!("{direction_icon} {device_name} {direction_label} stream {channel_idx}")
        } else {
            format!("{direction_icon} {device_name}")
        };
        paint_elided_text(
            &painter,
            label_rect,
            &stream_label,
            egui::FontId::proportional(12.),
            visuals.fg_stroke.color,
            true,
            true,
        );

        response.clone().on_hover_ui(|ui| {
            let title =
                format!("{direction_icon} {device_name} {direction_label} stream {channel_idx}");
            ui.label(format!(
                "{title}\n\
                 Center: {}\n\
                 Sample rate: {}\n\
                 Bandwidth: {}\n\
                 Drag the top/bottom edges to change sample rate, the slanted\n\
                 response edges to change bandwidth, or the interior to retune.",
                format_freq_fixed(current_freq, 3),
                format_freq_fixed(sample_rate, 3),
                display_bandwidth
                    .map(|bw| format_freq_fixed(bw, 3))
                    .unwrap_or_else(|| "n/a".to_string()),
            ));
        });

        // Filter response: vertical line-art in the column right of the
        // label, spanning the sample-rate box. This is a visualization of
        // the configured bandwidth, not the DSP response. The solid stroke
        // is clipped to the visible box; the wall and skirts outside it
        // are dashed ghosts (the baseline ghosts nowhere).
        let bar_painter = painter.with_clip_rect(visible_rect);
        let ghost_painter = painter.with_clip_rect(ui_rect);

        // Get stream drag state from egui memory
        let drag_state_id = ui.scope_id().with("rx_stream_drag_state");
        let mut drag_state: Option<RxStreamDragState> = ui.ctx().memory_mut(|m| {
            m.data
                .get_temp::<Option<RxStreamDragState>>(drag_state_id)
                .flatten()
                .clone()
        });

        let hover_hit = response.hover_pos().map(|pos| {
            rx_stream_hit(
                pos,
                visible_rect,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE,
            )
        });
        let active_kind = drag_state
            .as_ref()
            .filter(|state| {
                state.direction == direction
                    && state.device_id == device_id
                    && state.channel_idx == channel_idx
            })
            .map(|state| state.kind);
        let highlight_kind = active_kind.or(hover_hit.map(RxStreamHit::drag_kind));
        if response.hovered() || response.dragged_by(egui::PointerButton::Primary) {
            let cursor = match highlight_kind {
                Some(RxStreamDragKind::Frequency) => egui::CursorIcon::Grab,
                _ => egui::CursorIcon::ResizeVertical,
            };
            ui.ctx().set_cursor_icon(cursor);
        }

        // Outer edges resize the sample rate. The frame already draws the
        // top and bottom edges; thicken the highlighted one rather than
        // laying a second line over it.
        if matches!(highlight_kind, Some(RxStreamDragKind::SampleRate { .. })) {
            let outer_stroke = egui::Stroke::new(3.0, visuals.fg_stroke.color);
            bar_painter.hline(rect.x_range(), rect.top(), outer_stroke);
            bar_painter.hline(rect.x_range(), rect.bottom(), outer_stroke);
        }

        // The slanted skirts of the filter response resize the bandwidth.
        let filter_width = if matches!(highlight_kind, Some(RxStreamDragKind::Bandwidth { .. })) {
            2.5
        } else {
            1.5
        };
        let filter_color = ui.visuals().selection.stroke.color;
        paint_rx_stream_response(
            &ghost_painter,
            &bar_painter,
            filter.as_ref(),
            egui::Stroke::new(filter_width, filter_color),
        );

        // Stream edits stay available during recording and playback, like
        // the hardware sidebar controls. A committed change is applied by
        // the next core tick; during recording the restarted stream starts
        // a new clip, so the existing capture is preserved.
        if response.drag_started_by(egui::PointerButton::Primary) {
            // Use the press origin: by the time egui reports the drag,
            // the pointer may already have moved out of a narrow edge.
            let hit = rx_stream_drag_hit(
                ui.input(|i| i.pointer.press_origin()),
                response.interact_pointer_pos(),
                visible_rect,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE,
            );
            drag_state = Some(RxStreamDragState {
                direction,
                device_id: device_id.to_string(),
                channel_idx,
                kind: hit.drag_kind(),
                proposed_frequency: current_freq,
                proposed_sample_rate: sample_rate,
                proposed_bandwidth: display_bandwidth,
            });

            // Store drag state back to egui memory
            ui.ctx().memory_mut(|m| {
                m.data.insert_temp(drag_state_id, drag_state.clone());
            });
        }

        // Handle active drag
        if let Some(ref mut state) = drag_state
            && state.direction == direction
            && state.device_id == device_id
            && state.channel_idx == channel_idx
        {
            if response.dragged_by(egui::PointerButton::Primary) {
                // Y axis is flipped, so an upward drag is positive. The
                // response's horizontal axis increases to the right.
                let drag = response.drag_delta();
                let freq_delta = -drag.y as f64 / viewport.scale_y;
                match state.kind {
                    RxStreamDragKind::Frequency => {
                        state.proposed_frequency += freq_delta;
                    }
                    RxStreamDragKind::SampleRate { positive } => {
                        // The filter keeps its configured bandwidth; it
                        // may sit outside the new sample-rate box and is
                        // shown as a ghost.
                        state.proposed_sample_rate = resize_span_symmetrically(
                            state.proposed_sample_rate,
                            freq_delta,
                            positive,
                            min_sample_rate,
                            max_sample_rate,
                        );
                    }
                    RxStreamDragKind::Bandwidth { positive } => {
                        let bandwidth = state.proposed_bandwidth;
                        let sample_rate = state.proposed_sample_rate;
                        let per_px = rx_stream_frequency_per_response_px(rect, sample_rate);
                        // Upward movement is positive frequency, matching
                        // the bar's bottom-up frequency axis.
                        let bandwidth_delta = -drag.y as f64 * per_px;
                        state.proposed_bandwidth = bandwidth.map(|bw| {
                            let resized = resize_span_symmetrically(
                                bw,
                                bandwidth_delta,
                                positive,
                                min_bandwidth,
                                max_bandwidth,
                            );
                            // Only the hardware range applies; exceeding
                            // the sample rate is what produces the ghost.
                            clamp_to_range(resized, min_bandwidth, max_bandwidth)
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
                // Draw the proposed response against its full sample-rate
                // box so the part outside it is ghosted like the live bar.
                let ghost_visible = rx_stream_visible_bar_rect(ghost_rect, ui_rect);
                let ghost_response = rx_stream_response_rect(ghost_rect);
                let ghost_filter = rx_stream_passband_y(
                    ghost_rect,
                    state.proposed_sample_rate,
                    proposed_bandwidth,
                )
                .and_then(|(low, high)| RxStreamFilterGeometry::new(ghost_response, low, high));
                let ghost_bar_painter = painter.with_clip_rect(ghost_visible);
                paint_rx_stream_response(
                    &ghost_painter,
                    &ghost_bar_painter,
                    ghost_filter.as_ref(),
                    egui::Stroke::new(1.0, egui::Color32::WHITE),
                );
            }

            if response.drag_stopped_by(egui::PointerButton::Primary) {
                // Emit the proposed value. A sample-rate drag leaves the
                // configured filter unchanged.
                if let Some(ref state) = drag_state {
                    let patch = match state.kind {
                        RxStreamDragKind::Frequency => HardwareStreamPatch {
                            frequency: Some(state.proposed_frequency),
                            ..Default::default()
                        },
                        RxStreamDragKind::SampleRate { .. } => HardwareStreamPatch {
                            sample_rate: Some(state.proposed_sample_rate),
                            ..Default::default()
                        },
                        RxStreamDragKind::Bandwidth { .. } => state
                            .proposed_bandwidth
                            .map(|bandwidth| HardwareStreamPatch {
                                bandwidth: Some(bandwidth),
                                ..Default::default()
                            })
                            .unwrap_or_default(),
                    };
                    if !patch.is_empty() {
                        hardware_edits.push(HardwareEditIntent::Configure {
                            direction,
                            device_id: Some(device_id.to_string()),
                            stream_index: Some(channel_idx),
                            patch,
                        });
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
                        &band.description,
                        egui::FontId::proportional(12.),
                        visuals.fg_stroke.color,
                        true,
                        true,
                    );
                }
            }
        }
    }

    // Frequency under the last right-click, shared by the clip and canvas
    // context menus. Both capture it with the same canvas-to-frequency
    // conversion before their menu opens.
    let channel_menu_frequency_id = ui.scope_id().with("channel_menu_frequency");
    let processor_menu_time_id = ui.scope_id().with("processor_region_menu_time");

    // Get clip drag state from egui memory. A drag that started before the
    // document was replaced is discarded: clip ids restart per document, so it
    // would otherwise act on an unrelated new clip.
    // (The state was read earlier so the zoom handlers can see the backdrop.)

    // A drag whose clip vanished or became active, or whose playback started,
    // is discarded without committing: the document was never modified.
    let drag_cancelled = clip_drag_state.as_ref().is_some_and(|state| {
        playback_enabled
            || state.members.is_empty()
            || state.members.iter().any(|member| {
                !document.document.clips.contains_key(&member.clip_id)
                    || document.active_clips.contains(&member.clip_id)
            })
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
            let clicked_away = backdrop.inner.1.clicked()
                || backdrop
                    .inner
                    .1
                    .drag_stopped_by(egui::PointerButton::Primary);
            let invalid_text = state.invalid;
            drag_popup_outcome = clip_drag_popup(ui, ui_rect, state);
            // Invalid typed text keeps the popup open; a click-away must not
            // commit the last valid delta behind it.
            if clicked_away && !invalid_text && drag_popup_outcome != DragPopupOutcome::Reject {
                drag_popup_outcome = DragPopupOutcome::ClickAway;
            }
        }
    }
    match drag_popup_outcome {
        DragPopupOutcome::None => {}
        DragPopupOutcome::Reject => clip_drag_state = None,
        DragPopupOutcome::Accept | DragPopupOutcome::ClickAway => {
            // Invalid text is filtered by the popup outcome, so any state here
            // holds a parsed delta. Commit is still a no-op for zero.
            if let Some(state) = clip_drag_state.take()
                && let Some(edit) = commit_clip_drag(document, &state)
            {
                document_edits.push(edit);
            }
        }
    }
    let drag_popup_consumed_pointer = matches!(drag_popup_outcome, DragPopupOutcome::ClickAway);

    // Playhead scrubbing: a primary press on the playhead line grabs it and
    // dragging moves the playhead to the pointer's time until release. The
    // state is latched in egui memory because the line moves with the pointer
    // and the press origin no longer marks it after the first frame.
    let playhead_scrub_id = ui.scope_id().with(("playhead_scrub", document_id));
    let mut playhead_scrub: PlayheadScrubState = ui
        .ctx()
        .memory(|m| m.data.get_temp::<PlayheadScrubState>(playhead_scrub_id))
        .unwrap_or_default();
    let playhead_x = figure_rect.left() + viewport.screen_space_x(*playhead);
    let primary_down_for_playhead = ui.input(|i| i.pointer.primary_down());
    if playback_enabled
        || drag_popup_consumed_pointer
        || clip_drag_popup_open
        || !primary_down_for_playhead
    {
        playhead_scrub.active = false;
    } else if !playhead_scrub.active {
        if let Some(origin) = ui.input(|i| i.pointer.press_origin())
            && origin.y >= figure_rect.top()
            && origin.y <= figure_rect.bottom()
            && origin.x >= figure_rect.left()
            && origin.x <= figure_rect.right()
            && (origin.x - playhead_x).abs() <= PLAYHEAD_GRAB_TOLERANCE
        {
            playhead_scrub.active = true;
            playhead_scrub.offset_x = playhead_x - origin.x;
        }
    }
    if playhead_scrub.active
        && let Some(pointer) = ui.input(|i| i.pointer.latest_pos())
    {
        let x =
            (pointer.x + playhead_scrub.offset_x).clamp(figure_rect.left(), figure_rect.right());
        let time = viewport.canvas_x(x - figure_rect.left());
        if time.is_finite() {
            *playhead = time;
        }
    }
    let playhead_scrub_active = playhead_scrub.active;
    ui.ctx()
        .memory_mut(|m| m.data.insert_temp(playhead_scrub_id, playhead_scrub));

    // Sort draw_order by hover state (non-hovered first, hovered last)
    let mut sorted_draw_order: Vec<_> = document_graphics
        .draw_order
        .iter()
        .map(|&clip_id| (clip_id, document_graphics.hovered.contains(&clip_id)))
        .collect();
    sorted_draw_order.sort_by_key(|&(_clip_id, is_hovered)| is_hovered);

    document_graphics.hovered.clear();
    let mut processor_band_clicked = false;
    let mut commit_snapped_drop = false;

    for (clip_id, is_hovered) in sorted_draw_order.into_iter() {
        ui.push_id(ui.scope_id().with(("clip", clip_id)), |ui| {
            let clip = document_graphics.clips.get(&clip_id).unwrap();
            let is_selected = document_graphics.selected.contains(&clip_id);
            let is_being_dragged = clip_drag_state
                .as_ref()
                .is_some_and(|state| state.clip_id == clip_id);
            let (response, head_bar_response, clip_name_bar_rect) = clip.draw(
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
            let clip_is_recording = document.active_clips.contains(&clip_id);
            let overlay = {
                let mut region_menu =
                    |ui: &mut egui::Ui,
                     menu_clip_id: ClipId,
                     copy_region_prefill: ConvertPrefill,
                     frequency: Option<f64>,
                     processor_id: ProcessorId| {
                        let frequency = frequency.or_else(|| {
                            ui.ctx()
                                .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id))
                        });
                        let persisted_region = convert_regions
                            .iter()
                            .find(|region| region.clip_id == menu_clip_id)
                            .copied();
                        clip_context_menu(
                            ui,
                            menu_clip_id,
                            channels,
                            frequency,
                            &mut document_edits,
                            &mut open_clip_settings,
                            &mut open_convert,
                            &mut open_clip_edit,
                            persisted_region,
                            Some(copy_region_prefill),
                            &mut clipboard_action,
                            &mut copy_region,
                            continuous_start_time,
                            ClipContextTarget::Region,
                            Some(processor_id),
                            clip_is_recording,
                            document
                                .document
                                .clips
                                .get(&menu_clip_id)
                                .map(|clip| clip.descriptor.direction)
                                .unwrap_or_default(),
                        );
                    };
                processor_graphics.draw_clip(
                    ui,
                    &figure_painter,
                    figure_rect,
                    viewport,
                    dt,
                    clip_id,
                    &mut focus_response,
                    Some(clip_name_bar_rect),
                    &document.document,
                    shared,
                    document_id,
                    &mut region_menu,
                )
            };
            document_edits.extend(overlay.edits);
            processor_band_clicked |= overlay.band_clicked;
            if overlay.band_clicked {
                ui_response.request_focus();
            }
            for band in &overlay.bands {
                // Both the band body and its header share secondary-click
                // selection and the clip context menu; Copy copies the band
                // region.
                for band_response in
                    std::iter::once(&band.body_response).chain(band.header_response.iter())
                {
                    if band_response.secondary_clicked() {
                        document_graphics.bring_to_top(clip_id);
                        if !document_graphics.selected.contains(&clip_id) {
                            document_graphics.selected.clear();
                            document_graphics.selected.insert(clip_id);
                        }
                        if let Some(pos) = band_response.interact_pointer_pos() {
                            let frequency = viewport.canvas_y(pos.y - figure_rect.top());
                            if frequency.is_finite() {
                                ui.ctx().memory_mut(|m| {
                                    m.data.insert_temp(channel_menu_frequency_id, frequency)
                                });
                            }
                            let time = viewport.canvas_x(pos.x - figure_rect.left());
                            if time.is_finite() {
                                ui.ctx().memory_mut(|m| {
                                    m.data.insert_temp(processor_menu_time_id, time)
                                });
                            }
                        }
                    }
                    let band_processor_id = band.processor_id;
                    let band_region = band.region;
                    band_response.context_menu(|ui| {
                        let frequency = ui
                            .ctx()
                            .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id));
                        clip_context_menu(
                            ui,
                            clip_id,
                            channels,
                            frequency,
                            &mut document_edits,
                            &mut open_clip_settings,
                            &mut open_convert,
                            &mut open_clip_edit,
                            convert_regions
                                .iter()
                                .find(|region| region.clip_id == clip_id)
                                .copied(),
                            Some(band_region),
                            &mut clipboard_action,
                            &mut copy_region,
                            continuous_start_time,
                            ClipContextTarget::Region,
                            Some(band_processor_id),
                            clip_is_recording,
                            document
                                .document
                                .clips
                                .get(&clip_id)
                                .map(|clip| clip.descriptor.direction)
                                .unwrap_or_default(),
                        );
                        ui.separator();
                        let time = ui
                            .ctx()
                            .memory(|m| m.data.get_temp::<f64>(processor_menu_time_id));
                        processor_graphics.draw_region_export_menu_items(
                            shared,
                            ui,
                            band_processor_id,
                            clip_id,
                            time,
                        );
                    });
                }
            }

            // Handle hover. The head bar is its own widget above the body, so
            // while the pointer is on the bar the body no longer reports hover.
            // Feed the bar's hover (and an active drag) back in, otherwise the
            // hover set alternates frames and the bar blinks on and off.
            let head_bar_hovered = head_bar_response
                .as_ref()
                .is_some_and(|response| response.hovered());
            if crate::document_graphics::clip_keeps_hover(
                focus_response.hovered() || overlay.band_hovered,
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
            if !drag_popup_consumed_pointer
                && !playhead_scrub_active
                && (focus_response.clicked() || head_bar_clicked)
            {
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
                if convert_regions
                    .iter()
                    .any(|region| region.clip_id == clip_id)
                {
                    convert_regions.retain(|region| region.clip_id != clip_id);
                    cleared_regions.push(clip_id);
                    ui.ctx().memory_mut(|m| {
                        m.data.insert_temp(
                            ui.scope_id().with("clip_context_target"),
                            ClipContextTarget::Clip,
                        );
                    });
                }
            }

            // Right-clicking a clip selects it like a regular click, so the
            // context-menu actions apply to the clip under the pointer. The
            // pointer frequency is captured for the channel-preset entries
            // with the same conversion the canvas background uses.
            // A secondary click reaches the body unless the interactive name
            // bar overlaps it, in which case egui gives the later widget the
            // click. Route both responses through the same selection and menu.
            let secondary_click = clip_secondary_click(
                response.secondary_clicked(),
                head_bar_response
                    .as_ref()
                    .map(|response| response.secondary_clicked()),
            );
            let clip_context_target_id = ui.scope_id().with("clip_context_target");
            if !drag_popup_consumed_pointer && secondary_click != ClipSecondaryClick::None {
                document_graphics.bring_to_top(clip_id);
                if !document_graphics.selected.contains(&clip_id) {
                    document_graphics.selected.clear();
                    document_graphics.selected.insert(clip_id);
                }
                let click_position = match secondary_click {
                    ClipSecondaryClick::Body => response.interact_pointer_pos(),
                    ClipSecondaryClick::NameBar => head_bar_response
                        .as_ref()
                        .and_then(|response| response.interact_pointer_pos()),
                    ClipSecondaryClick::None => None,
                };
                let clip_region = convert_regions
                    .iter()
                    .find(|region| region.clip_id == clip_id)
                    .copied();
                let inside_region =
                    click_position
                        .zip(clip_region)
                        .is_some_and(|(position, region)| {
                            convert_region_rect(&region, document, viewport, figure_rect)
                                .is_some_and(|rect| rect.contains(position))
                        });
                if clip_region.is_some() && !inside_region {
                    convert_regions.retain(|region| region.clip_id != clip_id);
                    if !cleared_regions.contains(&clip_id) {
                        cleared_regions.push(clip_id);
                    }
                }
                let target = if inside_region {
                    ClipContextTarget::Region
                } else {
                    ClipContextTarget::Clip
                };
                ui.ctx().memory_mut(|m| {
                    m.data.insert_temp(clip_context_target_id, target);
                });
                if let Some(pos) = click_position {
                    let frequency = viewport.canvas_y(pos.y - figure_rect.top());
                    if frequency.is_finite() {
                        ui.ctx().memory_mut(|m| {
                            m.data.insert_temp(channel_menu_frequency_id, frequency)
                        });
                    }
                }
            }
            response.context_menu(|ui| {
                let frequency = ui
                    .ctx()
                    .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id));
                let persisted_region = convert_regions
                    .iter()
                    .find(|region| region.clip_id == clip_id)
                    .copied();
                let target = if persisted_region.is_none() {
                    ClipContextTarget::Clip
                } else {
                    ui.ctx()
                        .memory(|m| m.data.get_temp::<ClipContextTarget>(clip_context_target_id))
                        .unwrap_or(ClipContextTarget::Clip)
                };
                clip_context_menu(
                    ui,
                    clip_id,
                    channels,
                    frequency,
                    &mut document_edits,
                    &mut open_clip_settings,
                    &mut open_convert,
                    &mut open_clip_edit,
                    persisted_region,
                    if target == ClipContextTarget::Region {
                        persisted_region
                    } else {
                        None
                    },
                    &mut clipboard_action,
                    &mut copy_region,
                    continuous_start_time,
                    target,
                    None,
                    clip_is_recording,
                    document
                        .document
                        .clips
                        .get(&clip_id)
                        .map(|clip| clip.descriptor.direction)
                        .unwrap_or_default(),
                );
            });
            if let Some(head_bar_response) = &head_bar_response {
                head_bar_response.context_menu(|ui| {
                    let frequency = ui
                        .ctx()
                        .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id));
                    let persisted_region = convert_regions
                        .iter()
                        .find(|region| region.clip_id == clip_id)
                        .copied();
                    let target = if persisted_region.is_none() {
                        ClipContextTarget::Clip
                    } else {
                        ui.ctx()
                            .memory(|m| {
                                m.data.get_temp::<ClipContextTarget>(clip_context_target_id)
                            })
                            .unwrap_or(ClipContextTarget::Clip)
                    };
                    clip_context_menu(
                        ui,
                        clip_id,
                        channels,
                        frequency,
                        &mut document_edits,
                        &mut open_clip_settings,
                        &mut open_convert,
                        &mut open_clip_edit,
                        persisted_region,
                        if target == ClipContextTarget::Region {
                            persisted_region
                        } else {
                            None
                        },
                        &mut clipboard_action,
                        &mut copy_region,
                        continuous_start_time,
                        target,
                        None,
                        clip_is_recording,
                        document
                            .document
                            .clips
                            .get(&clip_id)
                            .map(|clip| clip.descriptor.direction)
                            .unwrap_or_default(),
                    );
                });
            }

            let (start_index, end_index) = {
                let clip = document_graphics.clips.get(&clip_id).unwrap();
                (clip.start_index, clip.end_index)
            };
            let clip_rect_for_box = {
                let clip = document_graphics.clips.get(&clip_id).unwrap();
                let y_top = viewport.screen_space_y(clip.descriptor.freq_max());
                let y_bottom = viewport.screen_space_y(clip.descriptor.freq_min());
                let x_left = viewport.screen_space_x(clip.descriptor.time(clip.start_index as f64));
                let x_right = viewport.screen_space_x(clip.descriptor.time(clip.end_index as f64));
                egui::Rect::from_min_max(
                    figure_rect.min + egui::vec2(x_left, y_top),
                    figure_rect.min + egui::vec2(x_right, y_bottom),
                )
            };

            // Box-select within a clip body commits a persistent time/frequency
            // region on release. Dragging the head bar still moves clips;
            // head-bar widgets register above the body.
            let clip_box_state_id = ui.scope_id().with("clip_box_select");
            let mut clip_box_state: Option<ClipBoxSelectState> = ui.ctx().memory_mut(|m| {
                let stored = m
                    .data
                    .get_temp::<Option<ClipBoxSelectState>>(clip_box_state_id)
                    .flatten();
                match stored {
                    Some(state) if state.document_id == document_id && state.clip_id == clip_id => {
                        Some(state)
                    }
                    Some(_) => {
                        m.data
                            .insert_temp(clip_box_state_id, None::<ClipBoxSelectState>);
                        None
                    }
                    None => None,
                }
            });
            let primary_down_clip = ui.input(|i| i.pointer.primary_down());
            if !drag_popup_consumed_pointer
                && !playhead_scrub_active
                && clip_drag_state.is_none()
                && response.drag_started_by(egui::PointerButton::Primary)
            {
                if let Some(press_pos) = ui.input(|i| i.pointer.press_origin()) {
                    ui_response.request_focus();
                    document_graphics.bring_to_top(clip_id);
                    document_graphics.selected.clear();
                    document_graphics.selected.insert(clip_id);
                    clip_box_state = Some(ClipBoxSelectState {
                        document_id,
                        clip_id,
                        start: press_pos,
                        current: press_pos,
                    });
                }
            }
            if let Some(state) = clip_box_state.as_mut() {
                if let Some(pointer) = ui.input(|i| i.pointer.latest_pos()) {
                    state.current = pointer;
                }
                box_overlay = box_overlay_for_drag(
                    state.start,
                    state.current,
                    clip_rect_for_box,
                    figure_rect,
                );
                if !primary_down_clip {
                    if let Some(prefill) = clip_box_convert_prefill(
                        clip_id,
                        state.start,
                        state.current,
                        clip_rect_for_box,
                        viewport,
                        figure_rect,
                    ) {
                        committed_region = Some(prefill);
                    }
                    clip_box_state = None;
                }
            }
            ui.ctx().memory_mut(|m| {
                m.data
                    .insert_temp(clip_box_state_id, clip_box_state.clone());
            });

            // Start a drag only from the head bar. The body still senses
            // clicks and drags for selection and processor overlays, but a
            // body drag must not move the clip or open the delta editor.
            // Processor overlays are registered later, so a press on one
            // leaves these responses un-dragged. A drag is also blocked for
            // active clips and while playback/recording runs, and while
            // another drag popup is open.
            // Only a primary press starts a clip drag. Egui starts drags for
            // every pointer button, but a secondary drag is the canvas zoom.
            let head_bar_drag_started = head_bar_response
                .as_ref()
                .is_some_and(|response| response.drag_started_by(egui::PointerButton::Primary));
            if !playhead_scrub_active
                && can_start_clip_drag(
                    clip_drag_state.is_some(),
                    playback_enabled,
                    document.active_clips.contains(&clip_id),
                    head_bar_drag_started,
                )
            {
                if let Some(press_pos) = ui.input(|i| i.pointer.press_origin()) {
                    // Moving a selected clip carries the whole selection;
                    // dragging an unselected clip selects it first.
                    document_graphics.bring_to_top(clip_id);
                    if !document_graphics.selected.contains(&clip_id) {
                        document_graphics.selected.clear();
                        document_graphics.selected.insert(clip_id);
                    }
                    let selected_ids: Vec<ClipId> = document_graphics
                        .selected
                        .iter()
                        .copied()
                        .filter(|id| {
                            document.document.clips.contains_key(id)
                                && !document.active_clips.contains(id)
                        })
                        .collect();
                    let member_ids: Vec<ClipId> = if selected_ids.contains(&clip_id) {
                        selected_ids
                    } else {
                        vec![clip_id]
                    };
                    let members: Vec<ClipDragMember> = member_ids
                        .iter()
                        .filter_map(|id| {
                            let clip = document.document.clips.get(id)?;
                            Some(ClipDragMember {
                                clip_id: *id,
                                original: clip.descriptor.clone(),
                                start_index: clip.chunks.start_index(),
                                end_index: clip.chunks.end_index(),
                            })
                        })
                        .collect();
                    let original = members
                        .iter()
                        .find(|member| member.clip_id == clip_id)
                        .map(|member| member.original.clone())
                        .or_else(|| {
                            document_graphics
                                .clips
                                .get(&clip_id)
                                .map(|clip| clip.descriptor.clone())
                        })
                        .expect("clip was drawn");

                    clip_drag_state = Some(ClipDragState {
                        clip_id,
                        members,
                        document_id,
                        original,
                        press_pos,
                        axis: None,
                        delta: 0.0,
                        delta_text: String::new(),
                        invalid: false,
                        snapped: false,
                        phase: DragPhase::Dragging,
                        anchor: press_pos,
                        focus_requested: false,
                    });
                }
            }

            // Move the preview while the button is down, then hand control to
            // the popup's unit-aware field after release. The document is not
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
                            let raw_delta = drag_delta_for_axis(
                                axis,
                                total,
                                viewport.scale_x,
                                viewport.scale_y,
                            );
                            let (delta, snapped) =
                                if axis == DragAxis::Time && viewport.scale_x > 0.0 {
                                    let dragged_ids: Vec<ClipId> =
                                        state.members.iter().map(|member| member.clip_id).collect();
                                    let targets = time_snap_targets(document, &dragged_ids);
                                    let threshold = CLIP_DRAG_SNAP_PX as f64 / viewport.scale_x;
                                    let anchor_start = state
                                        .members
                                        .iter()
                                        .find(|member| member.clip_id == clip_id)
                                        .map_or(start_index, |member| member.start_index);
                                    let anchor_end = state
                                        .members
                                        .iter()
                                        .find(|member| member.clip_id == clip_id)
                                        .map_or(end_index, |member| member.end_index);
                                    snap_time_delta(
                                        &state.original,
                                        anchor_start,
                                        anchor_end,
                                        raw_delta,
                                        &targets,
                                        threshold,
                                    )
                                } else {
                                    (raw_delta, false)
                                };
                            state.delta = delta;
                            state.snapped = snapped;
                            state.anchor = pointer;
                        }
                    }
                    if !primary_down {
                        state.phase = DragPhase::Editing;
                        // Hand the last dragged value to the text field in
                        // canonical units. Anything typed later is parsed
                        // separately and may be invalid.
                        if let Some(axis) = state.axis {
                            state.delta_text = format_drag_delta(axis, state.delta);
                        }
                        state.invalid = false;
                        if state.snapped && state.axis.is_some() {
                            commit_snapped_drop = true;
                        }
                    }
                }

                // Draw a ghost at the proposed position for every moved clip
                // once an axis is locked.
                if let Some(axis) = state.axis {
                    for member in &state.members {
                        let preview = preview_descriptor(&member.original, axis, state.delta);
                        let y_top = viewport.screen_space_y(preview.freq_max());
                        let y_bottom = viewport.screen_space_y(preview.freq_min());
                        let x_left =
                            viewport.screen_space_x(preview.time(member.start_index as f64));
                        let x_right =
                            viewport.screen_space_x(preview.time(member.end_index as f64));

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
                    }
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

    // Dropping on a snapped position commits directly instead of opening the
    // adjustment popup.
    if commit_snapped_drop
        && let Some(state) = clip_drag_state.take()
        && let Some(edit) = commit_clip_drag(document, &state)
    {
        document_edits.push(edit);
    }

    // Conversion-region boundaries are registered after the clips so their
    // edges and corners take pointer priority and own dragging.
    for region_index in 0..convert_regions.len() {
        let (mut time_start, mut time_end, mut frequency_low, mut frequency_high) = {
            let region = &convert_regions[region_index];
            let Some(bounds) = convert_region_bounds(region, document) else {
                continue;
            };
            bounds
        };
        let geometry = ConvertRegionGeometry::new(
            time_start,
            time_end,
            frequency_low,
            frequency_high,
            viewport,
            figure_rect,
        );
        let handle_scope = ui.scope_id().with((
            "convert_region_handle",
            document_id,
            convert_regions[region_index].clip_id,
        ));
        let mut changed = false;
        let region_prefill = convert_regions[region_index];
        for handle in ConvertRegionHandle::ALL {
            let Some(rect) = handle.rect(&geometry, figure_rect) else {
                continue;
            };
            let response = ui.interact(
                rect,
                handle_scope.with(handle as u8),
                egui::Sense::click_and_drag(),
            );
            if response.hovered() || response.dragged_by(egui::PointerButton::Primary) {
                ui.ctx().set_cursor_icon(handle.cursor());
            }
            if response.secondary_clicked() && !drag_popup_consumed_pointer {
                ui_response.request_focus();
                document_graphics.bring_to_top(region_prefill.clip_id);
                if !document_graphics.selected.contains(&region_prefill.clip_id) {
                    document_graphics.selected.clear();
                    document_graphics.selected.insert(region_prefill.clip_id);
                }
                if let Some(pos) = response.interact_pointer_pos() {
                    let frequency = viewport.canvas_y(pos.y - figure_rect.top());
                    if frequency.is_finite() {
                        ui.ctx().memory_mut(|m| {
                            m.data.insert_temp(channel_menu_frequency_id, frequency)
                        });
                    }
                }
            }
            response.context_menu(|ui| {
                let frequency = ui
                    .ctx()
                    .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id));
                clip_context_menu(
                    ui,
                    region_prefill.clip_id,
                    channels,
                    frequency,
                    &mut document_edits,
                    &mut open_clip_settings,
                    &mut open_convert,
                    &mut open_clip_edit,
                    Some(region_prefill),
                    Some(region_prefill),
                    &mut clipboard_action,
                    &mut copy_region,
                    continuous_start_time,
                    ClipContextTarget::Region,
                    None,
                    document.active_clips.contains(&region_prefill.clip_id),
                    document
                        .document
                        .clips
                        .get(&region_prefill.clip_id)
                        .map(|clip| clip.descriptor.direction)
                        .unwrap_or_default(),
                );
            });
            if !playhead_scrub_active
                && (response.drag_started_by(egui::PointerButton::Primary)
                    || response.clicked_by(egui::PointerButton::Primary))
            {
                ui_response.request_focus();
                document_graphics.bring_to_top(convert_regions[region_index].clip_id);
                document_graphics.selected.clear();
                document_graphics
                    .selected
                    .insert(convert_regions[region_index].clip_id);
            }
            if !playhead_scrub_active
                && response.dragged_by(egui::PointerButton::Primary)
                && let Some(pointer) = response
                    .interact_pointer_pos()
                    .or_else(|| ui.input(|i| i.pointer.latest_pos()))
            {
                changed |= apply_convert_region_handle_drag(
                    handle,
                    pointer,
                    viewport,
                    figure_rect,
                    &mut time_start,
                    &mut time_end,
                    &mut frequency_low,
                    &mut frequency_high,
                );
            }
        }
        if changed {
            let region = &mut convert_regions[region_index];
            region.time_start = Some(time_start);
            region.time_end = Some(time_end);
            region.frequency_low = Some(frequency_low);
            region.frequency_high = Some(frequency_high);
            convert_region_updates.push(*region);
        }
    }

    // The playhead line is registered after clips and region handles so a
    // press on it grabs the playhead instead of starting a clip or box edit.
    let playhead_line_x = figure_rect.left() + viewport.screen_space_x(*playhead);
    let playhead_hovered = if !playback_enabled
        && !drag_popup_consumed_pointer
        && !clip_drag_popup_open
        && playhead_line_x >= figure_rect.left() - PLAYHEAD_GRAB_TOLERANCE
        && playhead_line_x <= figure_rect.right() + PLAYHEAD_GRAB_TOLERANCE
    {
        let rect = egui::Rect::from_min_max(
            egui::pos2(
                (playhead_line_x - PLAYHEAD_GRAB_TOLERANCE).max(figure_rect.left()),
                figure_rect.top(),
            ),
            egui::pos2(
                (playhead_line_x + PLAYHEAD_GRAB_TOLERANCE).min(figure_rect.right()),
                figure_rect.bottom(),
            ),
        );
        let response = ui.interact(
            rect,
            ui.scope_id().with(("playhead_grab", document_id)),
            egui::Sense::click_and_drag(),
        );
        let dragging = response.dragged_by(egui::PointerButton::Primary);
        if response.hovered() || dragging || playhead_scrub_active {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if response.clicked_by(egui::PointerButton::Primary) || dragging {
            ui_response.request_focus();
        }
        response.hovered() || dragging
    } else {
        false
    };

    // Canvas box select: a primary drag on the figure background, the time
    // axis strip (X axis), or the frequency axis strip (Y axis). Axis-strip
    // drags lock the selection to that axis.
    let primary_down_canvas = ui.input(|i| i.pointer.primary_down());
    if !playback_enabled && !drag_popup_consumed_pointer {
        let press_origin = ui.input(|i| i.pointer.press_origin());
        let drag_start = if playhead_scrub_active {
            None
        } else if timeline_response.drag_started_by(egui::PointerButton::Primary) {
            press_origin.map(|press| (press, Some(DragAxis::Time)))
        } else if frequency_axis_response.drag_started_by(egui::PointerButton::Primary) {
            press_origin.map(|press| (press, Some(DragAxis::Frequency)))
        } else if figure_response.drag_started_by(egui::PointerButton::Primary) {
            press_origin
                .filter(|press| figure_rect.contains(*press))
                .map(|press| (press, None))
        } else {
            None
        };
        if let Some((start, axis_lock)) = drag_start {
            let modifiers = ui.input(|i| i.modifiers);
            let additive = modifiers.shift || modifiers.ctrl || modifiers.command;
            canvas_box_select = Some(CanvasBoxSelectState {
                document_id,
                start,
                current: start,
                additive,
                initial_selection: if additive {
                    document_graphics.selected.clone()
                } else {
                    std::collections::BTreeSet::new()
                },
                axis_lock,
            });
        }
        if let Some(state) = canvas_box_select.as_mut() {
            if state.document_id != document_id {
                canvas_box_select = None;
            } else {
                if let Some(pointer) = ui.input(|i| i.pointer.latest_pos()) {
                    state.current = match state.axis_lock {
                        Some(DragAxis::Time) => egui::pos2(
                            pointer.x.clamp(figure_rect.left(), figure_rect.right()),
                            state.start.y,
                        ),
                        Some(DragAxis::Frequency) => egui::pos2(
                            state.start.x,
                            pointer.y.clamp(figure_rect.top(), figure_rect.bottom()),
                        ),
                        None => egui::pos2(
                            pointer.x.clamp(figure_rect.left(), figure_rect.right()),
                            pointer.y.clamp(figure_rect.top(), figure_rect.bottom()),
                        ),
                    };
                }
                if let Some(selection) = box_selection_from_drag(
                    state.start,
                    state.current,
                    viewport,
                    figure_rect,
                    state.axis_lock,
                ) {
                    let hits = clips_in_box_selection(&document.document, selection);
                    if state.additive {
                        document_graphics.selected = state.initial_selection.clone();
                        document_graphics.selected.extend(hits);
                    } else {
                        document_graphics.selected = hits;
                    }
                }
                let (overlay_start, overlay_end) =
                    project_box_drag_axis(state.start, state.current, state.axis_lock, figure_rect);
                box_overlay =
                    box_overlay_for_drag(overlay_start, overlay_end, figure_rect, figure_rect);
                if !primary_down_canvas {
                    canvas_box_select = None;
                }
            }
        }
    } else {
        canvas_box_select = None;
    }
    ui.ctx().memory_mut(|m| {
        m.data
            .insert_temp(canvas_box_select_id, canvas_box_select.clone());
    });

    let overlay_painter = ui.painter().with_clip_rect(ui_rect);
    if let Some(overlay) = box_overlay {
        paint_box_overlay(
            &overlay_painter,
            overlay.rect,
            overlay.show_left_right,
            overlay.show_top_bottom,
        );
    }
    for region in &convert_regions {
        if let Some(rect) = convert_region_rect(region, document, viewport, figure_rect) {
            paint_box_overlay(&overlay_painter, rect, true, true);
        }
    }
    for ghost in convert_ghosts {
        if let Some(rect) = convert_ghost_rect(ghost, viewport, figure_rect) {
            paint_ghost_outline(&overlay_painter, rect);
        }
    }

    // A primary click on the canvas outside every processor band clears the
    // band selection; clicking a band keeps it.
    let canvas_primary_click = ui.input(|i| {
        i.pointer.primary_clicked()
            && i.pointer
                .interact_pos()
                .is_some_and(|pos| ui_rect.contains(pos))
    });
    if canvas_primary_click && !processor_band_clicked {
        processor_graphics.clear_selection();
    }

    // Persist the drag state once per frame, after the loop may have started
    // or advanced it.
    ui.ctx().memory_mut(|m| {
        m.data
            .insert_temp(clip_drag_state_id, clip_drag_state.clone());
    });

    // Right-click on the canvas (without a right-drag zoom) offers channel
    // presets through the same shared menu as the clip context menu. Clip,
    // transmission, and processor-band widgets are registered later than the
    // figure and keep their own context menus.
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
        if ui
            .add_enabled(clipboard_has_clips, egui::Button::new("Paste"))
            .clicked()
        {
            clipboard_action = Some(ClipboardAction::Paste);
            ui.close();
        }
        ui.separator();
        let frequency = ui
            .ctx()
            .memory(|m| m.data.get_temp::<f64>(channel_menu_frequency_id));
        channel_preset_menu(
            ui,
            channels,
            frequency,
            &mut document_edits,
            continuous_start_time,
        );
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

    // Show the text caret over background spots where a click moves the
    // playhead.
    if !playback_enabled
        && !drag_popup_consumed_pointer
        && clip_drag_state.is_none()
        && !playhead_hovered
        && !playhead_scrub_active
        && figure_response.hovered()
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
    }

    // Clear selection if background is clicked; also move the playhead there
    // when stopped, since no clip owns the click.
    if !drag_popup_consumed_pointer && figure_response.clicked_by(egui::PointerButton::Primary) {
        let modifiers = ui.input(|i| i.modifiers);
        if !modifiers.shift && !modifiers.ctrl && !modifiers.command {
            document_graphics.selected.clear();
        }
        if !playback_enabled && let Some(pointer_pos) = figure_response.interact_pointer_pos() {
            let time = viewport.canvas_x(pointer_pos.x - figure_rect.left());
            if time.is_finite() {
                *playhead = time;
            }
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

    // Handle Delete/Backspace to delete the selected processor region or
    // selected clips (only when canvas has focus and no drag popup is open, so
    // typing a delta cannot delete anything).
    let selected_processor = processor_graphics
        .selected_processor(document_id)
        .filter(|processor_id| document.document.processors.contains_key(processor_id));
    if clip_drag_state.is_none()
        && ui_response.has_focus()
        && (selected_processor.is_some() || !document_graphics.selected.is_empty())
    {
        let delete_consumed = ui.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
        });
        if delete_consumed {
            if let Some(processor_id) = selected_processor {
                document_edits.push(DocumentEditIntent::RemoveProcessor { processor_id });
                processor_graphics.clear_selection();
            } else {
                // Delete selected clips (skips active clips and keeps them selected)
                delete_selected_clips = true;
            }
        }
    }

    follow_state.last_viewport = Some(ViewportSnapshot::capture(viewport));
    ui.ctx().memory_mut(|m| {
        m.data.insert_temp(follow_state_id, follow_state);
    });

    CanvasOutput {
        viewport_changed_by_user,
        document_edits,
        hardware_edits,
        delete_selected_clips,
        open_clip_settings,
        clipboard_action,
        copy_region,
        open_convert,
        open_clip_edit,
        committed_region,
        convert_region_updates,
        cleared_regions,
        figure_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Core;
    use std::collections::BTreeSet;
    fn insert_clip(core: &mut Core) -> usize {
        let clip_id = core
            .shared
            .lock()
            .insert_clip_data(crate::document::ClipData {
                descriptor: drag_original(),
                chunks: crate::chunked_deque::ChunkedDeque::new(),
            });
        core.refresh_view();
        clip_id
    }

    #[test]
    fn canvas_delete_removes_selected_inactive_clips_and_reports_a_change() {
        let mut core = Core::without_gpu(None);
        let first = insert_clip(&mut core);
        let second = insert_clip(&mut core);
        let mut selection = BTreeSet::from([first, second]);

        assert!(core.delete_selected_clips(&mut selection));
        assert!(core.document.document.clips.is_empty());
        assert!(selection.is_empty());
        assert!(core.can_undo());

        // Nothing left to delete: no undo entry is added.
        let undo_steps = core.history.undo_len();
        assert!(!core.delete_selected_clips(&mut selection));
        assert_eq!(core.history.undo_len(), undo_steps);
    }

    #[test]
    fn committing_a_clip_drag_mutates_the_real_document() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_clip(&mut core);
        let mut state = drag_state(Some(DragAxis::Time), 1.5);
        state.clip_id = clip_id;
        state.members[0].clip_id = clip_id;

        let edit = commit_clip_drag(&core.document, &state)
            .expect("a nonzero drag emits a MoveClips edit");
        core.apply_document_edit(edit);
        let clip = core.document.document.clips.get(&clip_id).unwrap();
        assert_eq!(
            clip.descriptor.reference_time,
            drag_original().reference_time + 1.5
        );
        assert!(core.can_undo());

        // A zero delta is a no-op and emits no edit.
        let zero = drag_state(Some(DragAxis::Time), 0.0);
        assert!(commit_clip_drag(&core.document, &zero).is_none());
    }

    fn drag_original() -> ClipDescriptor {
        ClipDescriptor {
            name: "Clip".to_string(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 3.0,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn drag_state(axis: Option<DragAxis>, delta: f64) -> ClipDragState {
        ClipDragState {
            clip_id: 1,
            members: vec![ClipDragMember {
                clip_id: 1,
                original: drag_original(),
                start_index: 0,
                end_index: 1,
            }],
            document_id: 0,
            original: drag_original(),
            press_pos: egui::pos2(10.0, 10.0),
            axis,
            delta,
            delta_text: axis
                .map(|axis| format_drag_delta(axis, delta))
                .unwrap_or_default(),
            invalid: false,
            snapped: false,
            phase: DragPhase::Editing,
            anchor: egui::pos2(10.0, 10.0),
            focus_requested: true,
        }
    }

    fn invalid_drag_state(axis: DragAxis) -> ClipDragState {
        let mut state = drag_state(Some(axis), -250e3);
        state.delta_text = "abc".to_string();
        state.invalid = true;
        state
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
    fn zero_and_non_finite_deltas_are_commit_no_ops() {
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), 1.0)),
            DragCommitDecision::Apply
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), 0.0)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Time), -0.0)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(Some(DragAxis::Frequency), f64::NAN)),
            DragCommitDecision::NoOp
        );
        assert_eq!(
            drag_commit_decision(&drag_state(None, 1.0)),
            DragCommitDecision::NoOp
        );

        // A zero delta produces no value at all, so the document is untouched.
        assert!(drag_commit_value(&drag_state(Some(DragAxis::Time), 0.0)).is_none());
    }

    #[test]
    fn invalid_typed_delta_blocks_enter_click_away_and_apply() {
        // Parser-rejected text leaves `delta` at the last valid value; the
        // explicit invalid flag is what stops a stale commit.
        assert_eq!(parse_drag_delta(DragAxis::Frequency, "abc"), None);
        assert_eq!(parse_drag_delta(DragAxis::Time, ""), None);
        assert_eq!(parse_drag_delta(DragAxis::Frequency, "inf"), None);
        let state = invalid_drag_state(DragAxis::Frequency);
        assert_eq!(state.delta, -250e3, "the last valid delta is kept");
        assert_eq!(drag_commit_decision(&state), DragCommitDecision::NoOp);
        assert!(drag_commit_value(&state).is_none());

        // Enter, click-away, and Apply all leave the popup open rather than
        // committing a stale delta.
        assert_eq!(
            clip_drag_outcome(false, false, false, true, false, false, true),
            DragPopupOutcome::None
        );
        assert_eq!(
            clip_drag_outcome(false, false, false, false, true, true, true),
            DragPopupOutcome::None
        );
        assert_eq!(
            clip_drag_outcome(false, false, true, false, false, false, true),
            DragPopupOutcome::None
        );
        // Escape and Cancel still dismiss it without committing.
        assert_eq!(
            clip_drag_outcome(true, false, false, false, false, false, true),
            DragPopupOutcome::Reject
        );
        assert_eq!(
            clip_drag_outcome(false, true, false, false, false, false, true),
            DragPopupOutcome::Reject
        );

        // Valid typed text on the same paths still commits.
        assert_eq!(
            clip_drag_outcome(false, false, false, true, false, false, false),
            DragPopupOutcome::Accept
        );
        assert_eq!(
            clip_drag_outcome(false, false, false, false, true, true, false),
            DragPopupOutcome::Accept
        );
        assert_eq!(
            parse_drag_delta(DragAxis::Frequency, "-250 kHz"),
            Some(-250e3)
        );
        assert_eq!(parse_drag_delta(DragAxis::Time, "1.5 s"), Some(1.5));
    }

    #[test]
    fn unit_aware_delta_values_commit_on_both_axes() {
        let time = drag_commit_value(&drag_state(Some(DragAxis::Time), 1.5))
            .expect("nonzero time delta commits");
        assert_eq!(time.reference_time, drag_original().reference_time + 1.5);
        assert_eq!(time.frequency, drag_original().frequency);

        let frequency = drag_commit_value(&drag_state(Some(DragAxis::Frequency), -250e3))
            .expect("nonzero frequency delta commits");
        assert_eq!(frequency.frequency, drag_original().frequency - 250e3);
        assert_eq!(frequency.reference_time, drag_original().reference_time);

        // The unit-aware parser output feeds the same delta field: -250 kHz
        // entered as text is the same commit value.
        let parsed = crate::format::parse_frequency_delta("-250 kHz").expect("parses");
        let frequency_from_text = drag_commit_value(&drag_state(Some(DragAxis::Frequency), parsed))
            .expect("parsed delta commits");
        assert_eq!(frequency_from_text, frequency);
    }

    #[test]
    fn drag_start_is_modal_and_blocked_during_playback_and_for_active_clips() {
        assert!(can_start_clip_drag(false, false, false, true));
        assert!(!can_start_clip_drag(true, false, false, true));
        assert!(!can_start_clip_drag(false, true, false, true));
        assert!(!can_start_clip_drag(false, false, true, true));
        assert!(!can_start_clip_drag(false, false, false, false));
    }

    fn channel_catalog() -> ChannelPlanCatalog {
        ChannelPlanCatalog::from_json_str(
            r#"
            {
              "version": 1,
              "channels": [
                {
                  "processor": "fm",
                  "name": "Broadcast FM",
                  "frequency_min": 88.1e6,
                  "frequency_max": 107.9e6,
                  "spacing": 100e3,
                  "bandwidth": 200e3
                }
              ]
            }
            "#,
            "canvas test",
        )
    }

    #[test]
    fn clip_secondary_click_routes_from_body_or_name_bar() {
        // The body handles the click when it is the widget that received it.
        assert_eq!(clip_secondary_click(true, None), ClipSecondaryClick::Body);
        // While the name bar is interactive it is the later overlapping
        // widget, so egui reports the click there instead of on the body.
        assert_eq!(
            clip_secondary_click(false, Some(true)),
            ClipSecondaryClick::NameBar
        );
        // No secondary click, or a bar that exists but did not receive one.
        assert_eq!(
            clip_secondary_click(false, Some(false)),
            ClipSecondaryClick::None
        );
        assert_eq!(clip_secondary_click(false, None), ClipSecondaryClick::None);
    }

    #[test]
    fn channel_preset_menu_state_handles_missing_in_range_and_out_of_range() {
        let channels = channel_catalog();

        assert_eq!(
            channel_preset_menu_state(&channels, None),
            ChannelPresetMenu::NoFrequency
        );
        assert_eq!(
            channel_preset_menu_state(&channels, Some(f64::NAN)),
            ChannelPresetMenu::NoFrequency
        );
        assert_eq!(
            channel_preset_menu_state(&channels, Some(f64::INFINITY)),
            ChannelPresetMenu::NoFrequency
        );

        // Out of range keeps the menu usable but reports no candidates.
        assert_eq!(
            channel_preset_menu_state(&channels, Some(50e6)),
            ChannelPresetMenu::Candidates(Vec::new())
        );

        // Overlapping in-range channels are all offered to the menu.
        let ChannelPresetMenu::Candidates(candidates) =
            channel_preset_menu_state(&channels, Some(102.89e6))
        else {
            panic!("expected candidates");
        };
        assert_eq!(candidates.len(), 2);
        assert_eq!(
            candidates[0].menu_label(),
            "Add Processor: Broadcast FM - 102.8 MHz"
        );
        assert_eq!(
            candidates[1].menu_label(),
            "Add Processor: Broadcast FM - 102.9 MHz"
        );
    }

    #[test]
    fn right_drag_needs_an_inside_origin_real_movement_and_no_other_drag() {
        let canvas = egui::Rect::from_min_max(egui::pos2(0., 0.), egui::pos2(800., 400.));
        let origin = egui::pos2(100., 100.);
        let threshold = 6.0;

        // A right-click with only jitter is not a drag and must open menus.
        assert!(!right_drag_zooms(
            None,
            Some(origin),
            canvas,
            threshold,
            false,
            false
        ));
        assert!(!right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(2.0, 2.0)),
            canvas,
            threshold,
            false,
            false
        ));
        // The dead zone is egui's click distance: at five pixels this is still
        // a click, past six it is a zoom. A gesture is never both.
        assert!(!right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(5.0, 0.0)),
            canvas,
            threshold,
            false,
            false
        ));
        assert!(!right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(6.0, 0.0)),
            canvas,
            threshold,
            false,
            false
        ));
        assert!(right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(7.0, 0.0)),
            canvas,
            threshold,
            false,
            false
        ));
        // Movement past the dead zone zooms.
        assert!(right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(10.0, 0.0)),
            canvas,
            threshold,
            false,
            false
        ));
        // A drag that started outside the canvas does not zoom it.
        assert!(!right_drag_zooms(
            Some(egui::pos2(-10., 100.)),
            Some(origin),
            canvas,
            threshold,
            false,
            false
        ));
        // The zoom yields while the clip-drag backdrop or another widget's
        // primary drag owns the pointer.
        assert!(!right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(20.0, 0.0)),
            canvas,
            threshold,
            true,
            false
        ));
        assert!(!right_drag_zooms(
            Some(origin),
            Some(origin + egui::vec2(20.0, 0.0)),
            canvas,
            threshold,
            false,
            true
        ));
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

        // The label is a vertical column at the bar's left edge and the
        // response fills the rest of the bar's width.
        let label = rx_stream_label_rect(bar);
        let response = rx_stream_response_rect(bar);
        assert!((label.left() - bar.left()).abs() < 1e-3);
        assert!((label.width() - RX_STREAM_LABEL_WIDTH).abs() < 1e-3);
        assert!((label.top() - bar.top()).abs() < 1e-3);
        assert!((label.bottom() - bar.bottom()).abs() < 1e-3);
        assert!((response.left() - label.right()).abs() < 1e-3);
        assert!((response.right() - bar.right()).abs() < 1e-3);
        assert!((response.top() - bar.top()).abs() < 1e-3);
        assert!((response.bottom() - bar.bottom()).abs() < 1e-3);

        // At a normal zoom the response still spans the full bar height.
        let tall_bar = egui::Rect::from_min_max(egui::pos2(500., 0.), egui::pos2(556., 220.));
        let tall_response = rx_stream_response_rect(tall_bar);
        assert!((rx_stream_label_rect(tall_bar).width() - RX_STREAM_LABEL_WIDTH).abs() < 1e-3);
        assert!((tall_response.height() - tall_bar.height()).abs() < 1e-3);
        assert!(
            (tall_response.width() - (RX_STREAM_BAR_WIDTH - RX_STREAM_LABEL_WIDTH)).abs() < 1e-3
        );

        // The response's vertical axis spans the sample rate, and the
        // passband is centered with a height proportional to the bandwidth.
        // This bar is 20 px tall, so half of the sample rate is 10 px and a
        // 1 MHz bandwidth is 5 px either side of the center.
        let (low, high) = rx_stream_passband_y(bar, 2e6, 1e6).expect("valid bandwidth");
        assert!(low > high);
        assert!((0.5 * (low + high) - bar.center().y).abs() < 1e-3);
        assert!((low - high - 0.5 * bar.height()).abs() < 1e-3);

        // Growing the sample rate keeps the center fixed and grows both edges.
        let wider = rx_stream_bar_rect(100., &viewport, 100e6, 2.2e6, 500., RX_STREAM_BAR_WIDTH);
        assert!((wider.center().y - bar.center().y).abs() < 1e-3);
        assert!(wider.top() < bar.top());
        assert!(wider.bottom() > bar.bottom());

        // Invalid or unset bandwidths produce no response edges.
        assert_eq!(rx_stream_passband_y(bar, 2e6, 0.0), None);
        assert_eq!(rx_stream_passband_y(bar, 0.0, 1e6), None);
    }

    #[test]
    fn rx_stream_content_stays_onscreen_when_the_bar_overflows_the_figure() {
        // The default 1e-3 scale makes a 2.4 MSPS bar 2400 px tall, centered
        // at y = 100 in the figure.
        let viewport = Viewport {
            translation_x: 0.0,
            translation_y: 100_100.0,
            scale_x: 1.0,
            scale_y: 1e-3,
        };
        let bar = rx_stream_bar_rect(100., &viewport, 100e6, 2.4e6, 500., RX_STREAM_BAR_WIDTH);
        assert!((bar.height() - 2400.).abs() < 1e-3);
        assert!(bar.top() < 0.);
        assert!(bar.bottom() > 400.);

        let ui_rect = egui::Rect::from_min_max(egui::pos2(0., 0.), egui::pos2(800., 400.));
        let visible = rx_stream_visible_bar_rect(bar, ui_rect);
        // The visible intersection keeps the x span and the figure's y span.
        assert!((visible.left() - bar.left()).abs() < 1e-3);
        assert!((visible.width() - bar.width()).abs() < 1e-3);
        assert!((visible.top() - ui_rect.top()).abs() < 1e-3);
        assert!((visible.bottom() - ui_rect.bottom()).abs() < 1e-3);

        // The label and response anchor to the visible part of the bar and
        // stay inside it.
        let label = rx_stream_label_rect(visible);
        let response = rx_stream_response_rect(visible);
        assert!(ui_rect.contains_rect(label));
        assert!(ui_rect.contains_rect(response));
        assert!((label.left() - visible.left()).abs() < 1e-3);
        assert!((label.bottom() - visible.bottom()).abs() < 1e-3);
        assert!((response.left() - label.right()).abs() < 1e-3);
        assert!((response.bottom() - visible.bottom()).abs() < 1e-3);

        // The sample-rate edges are reachable at the visible top and bottom,
        // and the bandwidth edges are the slanted skirts.
        let low = visible.center().y + 50.;
        let high = visible.center().y - 50.;
        let filter = RxStreamFilterGeometry::new(response, low, high);
        let points = rx_stream_response_points(response, low, high);
        let low_edge = egui::pos2(
            0.5 * (points[1].x + points[2].x),
            0.5 * (points[1].y + points[2].y),
        );
        let high_edge = egui::pos2(
            0.5 * (points[3].x + points[4].x),
            0.5 * (points[3].y + points[4].y),
        );
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., visible.top()),
                visible,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateTop
        );
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., visible.bottom()),
                visible,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateBottom
        );
        assert_eq!(
            rx_stream_hit(
                low_edge,
                visible,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthLeading
        );
        assert_eq!(
            rx_stream_hit(
                high_edge,
                visible,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthTrailing
        );
        // A press between the passband edges is still an interior retune.
        assert_eq!(
            rx_stream_hit(
                egui::pos2(response.center().x, visible.center().y),
                visible,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::Interior
        );
    }

    #[test]
    fn rx_stream_hit_prefers_bar_edges_then_response_edges() {
        // Bar 0..56 x 10..110; label column 0..16; response column 16..56.
        let bar = egui::Rect::from_min_max(egui::pos2(0., 10.), egui::pos2(56., 110.));
        let response = rx_stream_response_rect(bar);
        let filter = RxStreamFilterGeometry::new(response, 70., 50.);

        // Sample-rate edges span the whole bar width, regardless of x.
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., 10.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateTop
        );
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., 113.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateBottom
        );

        // Response edges are the slanted grips inside the response column.
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., 70.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthLeading
        );
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., 50.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthTrailing
        );
        assert_eq!(
            rx_stream_hit(
                egui::pos2(30., 60.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::Interior
        );

        // The same response edge in the label column is interior: the handle
        // only lives in the response column.
        assert_eq!(
            rx_stream_hit(
                egui::pos2(5., 70.),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::Interior
        );

        // Without a bandwidth value the whole interior moves frequency.
        assert_eq!(
            rx_stream_hit(egui::pos2(30., 70.), bar, None, RX_STREAM_HANDLE_TOLERANCE),
            RxStreamHit::Interior
        );

        // A bar no wider than the label column has no response column; its
        // sample-rate edges still resize.
        let narrow = egui::Rect::from_min_max(egui::pos2(0., 10.), egui::pos2(10., 110.));
        assert_eq!(egui::Rect::NOTHING, rx_stream_response_rect(narrow));
        assert_eq!(
            rx_stream_hit(
                egui::pos2(5., 10.),
                narrow,
                None,
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateTop
        );
    }

    #[test]
    fn rx_stream_drag_hit_uses_the_press_origin_not_the_moved_pointer() {
        let bar = egui::Rect::from_min_max(egui::pos2(0., 10.), egui::pos2(56., 110.));
        let response = rx_stream_response_rect(bar);
        let filter = RxStreamFilterGeometry::new(response, 70., 50.);

        // The press was on the top sample-rate edge, but egui recognized the
        // drag only after the pointer moved into the interior.
        assert_eq!(
            rx_stream_drag_hit(
                Some(egui::pos2(30., 12.)),
                Some(egui::pos2(30., 50.)),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::SampleRateTop
        );
        // Press origin also wins for a response edge.
        assert_eq!(
            rx_stream_drag_hit(
                Some(egui::pos2(30., 70.)),
                Some(egui::pos2(30., 60.)),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthLeading
        );
        // Falls back to the interact position when no origin is available.
        assert_eq!(
            rx_stream_drag_hit(
                None,
                Some(egui::pos2(30., 50.)),
                bar,
                filter.as_ref(),
                RX_STREAM_HANDLE_TOLERANCE
            ),
            RxStreamHit::BandwidthTrailing
        );
        assert_eq!(
            rx_stream_drag_hit(None, None, bar, None, 5.),
            RxStreamHit::Interior
        );
    }

    #[test]
    fn rx_stream_resize_is_symmetric() {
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

        // Vertical response movement converts to frequency through the
        // sample-rate span. A 100 px tall bar at 2.8 MSPS is 28 kHz per pixel.
        let bar = egui::Rect::from_min_max(egui::pos2(0., 0.), egui::pos2(56., 100.));
        assert!((rx_stream_frequency_per_response_px(bar, 2.8e6) - 28e3).abs() < 1e-6);
        let per_px = rx_stream_frequency_per_response_px(bar, 2e6);
        // The high-frequency (top) edge moving up grows the bandwidth
        // symmetrically.
        assert_eq!(
            resize_span_symmetrically(1e6, 2.0 * per_px, true, 1e3, 10e6),
            1e6 + 4.0 * per_px
        );
        // The low-frequency (bottom) edge moving down grows it by the same
        // amount.
        assert_eq!(
            resize_span_symmetrically(1e6, -2.0 * per_px, false, 1e3, 10e6),
            1e6 + 4.0 * per_px
        );
    }
}
