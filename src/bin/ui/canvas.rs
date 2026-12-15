use egui::epaint::MarginF32;
use egui::vec2;
use sdr::analysis::Analysis;
use sdr::band_info::BandsInfo;
use sdr::document::ActiveDocument;
use sdr::document_graphics::DocumentGraphics;
use sdr::format::{format_freq, format_time};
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

const BAR_WIDTH: f32 = 14.;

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

#[derive(Clone)]
struct RxStreamDragState {
    device_id: String,
    channel_idx: usize,
    proposed_frequency: f64,
}

#[derive(Clone)]
struct ClipDragState {
    clip_id: usize,
    proposed_reference_time: f64,
    /// Document epoch the drag started in. A drag from a replaced document is
    /// discarded instead of applying its time to whichever new clip reuses the
    /// old id.
    document_epoch: u64,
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
            left: -154.,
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
            let current_freq = rx_channel_params.frequency.unwrap();
            let channel_min_freq = current_freq - 0.5 * rx_channel_params.sample_rate.unwrap();
            let channel_max_freq = current_freq + 0.5 * rx_channel_params.sample_rate.unwrap();

            let rect_left = figure_rect.left() - 114.;
            let rect_right = rect_left + BAR_WIDTH;
            // Y axis is flipped: max freq (larger value) has smaller Y pixel coordinate
            let rect_top = figure_rect.top() + viewport.screen_space_y(channel_max_freq);
            let rect_bottom = figure_rect.top() + viewport.screen_space_y(channel_min_freq);
            let rect = egui::Rect {
                min: egui::pos2(rect_left, rect_top),
                max: egui::pos2(rect_right, rect_bottom),
            };
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let visuals = ui.visuals().widgets.style(&response);

            // Draw the original rect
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

            // Get RX stream drag state from egui memory
            let drag_state_id = ui.scope_id().with("rx_stream_drag_state");
            let mut drag_state: Option<RxStreamDragState> = ui.ctx().memory_mut(|m| {
                m.data
                    .get_temp::<Option<RxStreamDragState>>(drag_state_id)
                    .flatten()
                    .clone()
            });

            // Handle starting drag (disabled during recording)
            if response.drag_started() {
                drag_state = Some(RxStreamDragState {
                    device_id: device_id.clone(),
                    channel_idx,
                    proposed_frequency: current_freq,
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
                    let drag = response.drag_delta();
                    // Y axis is flipped, so negate the drag delta
                    let freq_delta = -drag.y as f64 / viewport.scale_y;
                    state.proposed_frequency += freq_delta;
                }

                // Draw ghost outline if this stream is being dragged
                let ghost_min_freq =
                    state.proposed_frequency - 0.5 * rx_channel_params.sample_rate.unwrap();
                let ghost_max_freq =
                    state.proposed_frequency + 0.5 * rx_channel_params.sample_rate.unwrap();
                let ghost_rect_top = figure_rect.top() + viewport.screen_space_y(ghost_max_freq);
                let ghost_rect_bottom = figure_rect.top() + viewport.screen_space_y(ghost_min_freq);
                let ghost_rect = egui::Rect {
                    min: egui::pos2(rect_left, ghost_rect_top),
                    max: egui::pos2(rect_right, ghost_rect_bottom),
                };
                painter.rect_stroke(
                    ghost_rect,
                    visuals.corner_radius,
                    egui::Stroke::new(1.5, egui::Color32::WHITE),
                    egui::StrokeKind::Outside,
                );

                if response.drag_stopped() {
                    // Apply the frequency change
                    if let Some(ref state) = drag_state {
                        *rx_channel_params.frequency.as_mut().unwrap() = state.proposed_frequency;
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
        for (bands_or_allocations, offset) in
            [(&bands_info.bands, 150.), (&bands_info.allocations, 132.)]
        {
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

            // Draw processor UI on top of clip
            let mut focus_response = response.clone();
            processor_graphics.draw_clip(
                ui,
                &figure_painter,
                figure_rect,
                viewport,
                dt,
                clip_id,
                &mut focus_response,
                &document.document,
                analysis,
            );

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
            if focus_response.clicked() || head_bar_clicked {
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
            if response.secondary_clicked() {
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

            // Refresh for the borrow checker
            let clip = document_graphics.clips.get(&clip_id).unwrap();

            // Handle starting drag (disabled during playback)
            if !playback_enabled
                && head_bar_response
                    .as_ref()
                    .is_some_and(|response| response.drag_started())
            {
                clip_drag_state = Some(ClipDragState {
                    clip_id,
                    proposed_reference_time: clip.descriptor.reference_time,
                    document_epoch,
                });
                // Stop stale processing for this edit immediately rather than
                // waiting for the next core tick to forward the new document.
                analysis.invalidate("clip drag started");

                // Store drag state back to egui memory
                ui.ctx().memory_mut(|m| {
                    m.data
                        .insert_temp(clip_drag_state_id, clip_drag_state.clone());
                });
            }

            // Handle active drag
            if let Some(ref mut state) = clip_drag_state
                && state.clip_id == clip_id
            {
                if let Some(head_bar_response) = &head_bar_response
                    && head_bar_response.dragged()
                {
                    let drag = head_bar_response.drag_delta();
                    let time_delta = drag.x as f64 / viewport.scale_x;
                    state.proposed_reference_time = state.proposed_reference_time + time_delta;
                }

                // Draw ghost outline if this clip is being dragged
                let time_offset = state.proposed_reference_time - clip.descriptor.reference_time;
                let y_top = viewport.screen_space_y(clip.descriptor.freq_max());
                let y_bottom = viewport.screen_space_y(clip.descriptor.freq_min());
                let x_left = viewport.screen_space_x(clip.descriptor.time(clip.start_index as f64))
                    + time_offset as f32 * viewport.scale_x as f32;
                let x_right = viewport.screen_space_x(clip.descriptor.time(clip.end_index as f64))
                    + time_offset as f32 * viewport.scale_x as f32;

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

                if head_bar_response
                    .as_ref()
                    .is_some_and(|response| response.drag_stopped())
                {
                    // Apply the time change
                    if let Some(doc_clip) = document.document.clips.get_mut(&clip_id) {
                        Arc::make_mut(doc_clip).descriptor.reference_time =
                            state.proposed_reference_time;
                    }
                    // Invalidate now so the worker stops old work before the
                    // next core tick forwards the changed document.
                    analysis.invalidate("clip drag committed");
                    clip_drag_state = None;
                    document_changed = true;
                }

                // Store drag state back to egui memory
                ui.ctx().memory_mut(|m| {
                    m.data
                        .insert_temp(clip_drag_state_id, clip_drag_state.clone());
                });
            }
        });
    }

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
    if !playback_enabled && timeline_response.clicked_by(egui::PointerButton::Primary) {
        if let Some(pointer_pos) = timeline_response.interact_pointer_pos() {
            let canvas_x = pointer_pos.x - figure_rect.left();
            let time = viewport.canvas_x(canvas_x);
            *playhead = time;
            document_graphics.selected.clear();
        }
    }

    // Clear selection if background is clicked
    if figure_response.clicked_by(egui::PointerButton::Primary) {
        let modifiers = ui.input(|i| i.modifiers);
        if !modifiers.shift && !modifiers.ctrl && !modifiers.command {
            document_graphics.selected.clear();
        }
    }

    // Clicking on background should focus the canvas
    if ui_response.clicked() || figure_response.clicked() {
        ui_response.request_focus();
    }

    // Handle Delete/Backspace to delete selected clips (only when canvas has focus)
    if ui_response.has_focus() && !document_graphics.selected.is_empty() {
        let delete_consumed = ui.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
        });
        if delete_consumed {
            // Delete selected clips (skips active clips and keeps them selected)
            if document.delete_selection(&mut document_graphics.selected) {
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
}
