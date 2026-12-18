pub mod canvas;

use crate::format::{
    duration_unit_scale, format_duration_compact, format_duration_significant, format_freq_compact,
    format_freq_significant, format_frequency_delta, frequency_unit_scale, parse_duration,
    parse_frequency, parse_frequency_delta, round_to_significant_figures, significant_figure_step,
};

/// Height of a clip's name bar in screen pixels. Matches the processor band
/// header so their drag targets stack without overlapping.
pub const CLIP_NAME_BAR_HEIGHT: f32 = 20.0;

/// Fraction of the currently displayed frequency unit moved per logical pixel
/// of drag. At 0.1, roughly 10 px moves one displayed unit, and the step
/// scales by 1000x as the displayed prefix changes.
pub const FREQUENCY_DRAG_UNIT_FRACTION: f64 = 0.1;

/// A unit-aware frequency entry widget for a value stored in Hz.
///
/// The committed value is shown through the shared compact formatter (shared
/// unit thresholds, at most three decimals, trailing zeros trimmed). Typed
/// input accepts unit suffixes such as `1090M`, `1.09 GHz`, or `500k` and
/// rejects negative, malformed, and non-finite values without changing the
/// committed value. The drag step is derived from the displayed unit, so it
/// changes by 1000x between Hz/kHz/MHz/GHz. When `sig_figs` is set, display,
/// typed input, committed values, and drag steps are rounded to that many
/// significant figures.
pub fn frequency_drag_value<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
) -> egui::DragValue<'a> {
    build_value_drag(
        value,
        range,
        sig_figs,
        frequency_drag_step(*value, sig_figs),
        format_frequency_drag_value,
        parse_frequency,
    )
}

fn frequency_drag_step(value: f64, sig_figs: Option<u8>) -> f64 {
    match sig_figs {
        Some(sig_figs) => significant_figure_step(value, sig_figs) * FREQUENCY_DRAG_UNIT_FRACTION,
        None => frequency_drag_speed(value),
    }
}

fn format_frequency_drag_value(value: f64, sig_figs: Option<u8>) -> String {
    match sig_figs {
        Some(sig_figs) => format_freq_significant(value, sig_figs),
        None => format_freq_compact(value),
    }
}

/// Drag speed in Hz per logical pixel for a frequency stored in `freq` Hz.
/// Derived from the displayed unit so the step tracks the prefix shown.
pub fn frequency_drag_speed(freq: f64) -> f64 {
    frequency_unit_scale(freq) * FREQUENCY_DRAG_UNIT_FRACTION
}

/// A signed, unit-aware frequency delta widget for a value stored in Hz.
///
/// Unlike [`frequency_drag_value`], the value is a delta: negative values and
/// a leading sign are accepted. Typed input uses the same suffixes as the
/// frequency widget; malformed text is rejected by the parser and cannot
/// become the committed delta. The drag speed tracks the magnitude's displayed
/// unit.
pub fn frequency_delta_drag_value<'a>(value: &'a mut f64) -> egui::DragValue<'a> {
    let speed = frequency_delta_drag_speed(*value);
    egui::DragValue::new(value)
        .speed(speed)
        .max_decimals(3)
        .custom_formatter(|value, _| format_frequency_delta(value))
        .custom_parser(parse_frequency_delta)
}

/// Drag speed in Hz per logical pixel for a signed frequency delta.
pub fn frequency_delta_drag_speed(delta: f64) -> f64 {
    frequency_unit_scale(delta.abs()) * FREQUENCY_DRAG_UNIT_FRACTION
}

/// Fraction of the displayed time unit moved per logical pixel of drag.
pub const DURATION_DRAG_UNIT_FRACTION: f64 = 0.1;

/// A unit-aware duration entry widget for a value stored in seconds.
///
/// The committed value is shown through the shared compact formatter, which
/// switches between milliseconds and seconds. Typed input accepts both with a
/// `ms`/`msec`/`s`/`sec` suffix or a bare number in seconds and rejects
/// negative, malformed, and non-finite values without changing the committed
/// value. The drag step is derived from the displayed unit. When `sig_figs` is
/// set, display, typed input, committed values, and drag steps are rounded to
/// that many significant figures.
pub fn duration_drag_value<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
) -> egui::DragValue<'a> {
    build_value_drag(
        value,
        range,
        sig_figs,
        duration_drag_step(*value, sig_figs),
        format_duration_drag_value,
        parse_positive_duration,
    )
}

fn duration_drag_step(value: f64, sig_figs: Option<u8>) -> f64 {
    match sig_figs {
        Some(sig_figs) => significant_figure_step(value, sig_figs) * DURATION_DRAG_UNIT_FRACTION,
        None => duration_drag_speed(value),
    }
}

fn format_duration_drag_value(value: f64, sig_figs: Option<u8>) -> String {
    match sig_figs {
        Some(sig_figs) => format_duration_significant(value, sig_figs),
        None => format_duration_compact(value),
    }
}

fn round_for_sig_figs(value: f64, sig_figs: Option<u8>) -> f64 {
    match sig_figs {
        Some(sig_figs) => round_to_significant_figures(value, sig_figs),
        None => value,
    }
}

fn build_value_drag<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    speed: f64,
    format: fn(f64, Option<u8>) -> String,
    parse: fn(&str) -> Option<f64>,
) -> egui::DragValue<'a> {
    let min = *range.start();
    let max = *range.end();
    egui::DragValue::from_get_set(move |new_value| {
        if let Some(new_value) = new_value {
            *value = round_for_sig_figs(new_value, sig_figs).clamp(min, max);
        }
        *value
    })
    .range(range)
    .speed(speed)
    .max_decimals(3)
    .custom_formatter(move |value, _| format(value, sig_figs))
    .custom_parser(move |text| Some(round_for_sig_figs(parse(text)?, sig_figs)))
}

fn parse_positive_duration(input: &str) -> Option<f64> {
    parse_duration(input).filter(|value| *value >= 0.0)
}

/// Drag speed in seconds per logical pixel for a positive duration.
pub fn duration_drag_speed(duration: f64) -> f64 {
    duration_unit_scale(duration.abs()) * DURATION_DRAG_UNIT_FRACTION
}

/// Internal `None` sentinel for optional numeric widgets.
///
/// Negative zero lies at the non-negative range start while remaining
/// distinguishable from a typed or dragged zero, and `DragValue` clamping
/// preserves its sign.
const OPTIONAL_NONE_SENTINEL: f64 = -0.0;

fn is_optional_none(value: f64) -> bool {
    value == 0.0 && value.is_sign_negative()
}

/// A unit-aware optional duration entry widget for a value stored in seconds.
///
/// `None` displays `none_text`, and deleting all text in the entry sets the
/// value back to `None`. Typed input otherwise accepts the same `ms`/`msec`/
/// `s`/`sec` suffixes or a bare number in seconds as [`duration_drag_value`].
/// The drag step tracks the displayed unit; when `sig_figs` is set, display,
/// typed input, committed values, and drag steps are rounded to that many
/// significant figures.
pub fn optional_duration_drag_value<'a>(
    value: &'a mut Option<f64>,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    none_text: &'a str,
) -> impl egui::Widget + 'a {
    let min = *range.start();
    let max = *range.end();
    let speed = duration_drag_step(value.unwrap_or(0.0), sig_figs);
    build_optional_value_drag(
        value,
        OPTIONAL_NONE_SENTINEL..=max,
        min..=max,
        sig_figs,
        speed,
        none_text,
        format_duration_drag_value,
        parse_positive_duration,
    )
}

/// A signed, unit-aware optional time entry widget for a value stored in
/// seconds. `None` displays `none_text`; deleting all text clears the value.
/// Typed input accepts the same signed durations as
/// [`duration_delta_drag_value`].
pub fn optional_time_drag_value<'a>(
    value: &'a mut Option<f64>,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    none_text: &'a str,
) -> impl egui::Widget + 'a {
    let min = *range.start();
    let max = *range.end();
    let speed = duration_drag_step(value.unwrap_or(0.0), sig_figs);
    build_optional_value_drag(
        value,
        min..=max,
        min..=max,
        sig_figs,
        speed,
        none_text,
        format_duration_drag_value,
        parse_duration,
    )
}

/// A unit-aware optional frequency entry widget for a value stored in Hz.
///
/// `None` displays `none_text`, and deleting all text in the entry sets the
/// value back to `None`. Typed input otherwise accepts the same unit suffixes
/// as [`frequency_drag_value`]. The drag step tracks the displayed unit; when
/// `sig_figs` is set, display, typed input, committed values, and drag steps
/// are rounded to that many significant figures.
pub fn optional_frequency_drag_value<'a>(
    value: &'a mut Option<f64>,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    none_text: &'a str,
) -> impl egui::Widget + 'a {
    let min = *range.start();
    let max = *range.end();
    let speed = frequency_drag_step(value.unwrap_or(0.0), sig_figs);
    build_optional_value_drag(
        value,
        OPTIONAL_NONE_SENTINEL..=max,
        min.max(0.0)..=max,
        sig_figs,
        speed,
        none_text,
        format_frequency_drag_value,
        parse_frequency,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_optional_value_drag<'a>(
    value: &'a mut Option<f64>,
    drag_range: std::ops::RangeInclusive<f64>,
    clamp_range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    speed: f64,
    none_text: &'a str,
    format: fn(f64, Option<u8>) -> String,
    parse: fn(&str) -> Option<f64>,
) -> impl egui::Widget + 'a {
    let clamp_min = *clamp_range.start();
    let clamp_max = *clamp_range.end();
    let changed = std::rc::Rc::new(std::cell::Cell::new(false));
    let changed_ref = std::rc::Rc::clone(&changed);
    let drag = egui::DragValue::from_get_set(move |new_value| {
        if let Some(new_value) = new_value {
            let new_option = if is_optional_none(new_value) {
                None
            } else {
                Some(round_for_sig_figs(new_value, sig_figs).clamp(clamp_min, clamp_max))
            };
            if *value != new_option {
                *value = new_option;
                changed_ref.set(true);
            }
        }
        match *value {
            Some(value) => value,
            None => OPTIONAL_NONE_SENTINEL,
        }
    })
    .range(drag_range)
    .speed(speed)
    .max_decimals(3)
    .custom_formatter(move |value, _| {
        if is_optional_none(value) {
            none_text.to_string()
        } else {
            format(value, sig_figs)
        }
    })
    .custom_parser(move |text| {
        if text.trim().is_empty() {
            return Some(OPTIONAL_NONE_SENTINEL);
        }
        Some(round_for_sig_figs(parse(text)?, sig_figs))
    });
    OptionalValueWidget { drag, changed }
}

struct OptionalValueWidget<'a> {
    drag: egui::DragValue<'a>,
    changed: std::rc::Rc<std::cell::Cell<bool>>,
}

impl egui::Widget for OptionalValueWidget<'_> {
    fn ui(self, ui: &mut egui::Ui) -> egui::Response {
        let mut response = ui.add(self.drag);
        if self.changed.get() {
            response.mark_changed();
        }
        response
    }
}

/// A signed, unit-aware time entry widget for a value stored in seconds.
///
/// Deleting all text resets the value to `default`. Typed input accepts the
/// same signed durations as [`duration_delta_drag_value`], and the drag step
/// tracks the displayed unit.
pub fn defaulting_time_drag_value<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    default: f64,
) -> egui::DragValue<'a> {
    let speed = duration_drag_step(*value, sig_figs);
    build_defaulting_value_drag(
        value,
        range,
        sig_figs,
        speed,
        default,
        format_duration_drag_value,
        parse_duration,
    )
}

/// A unit-aware frequency entry widget for a value stored in Hz.
///
/// Deleting all text resets the value to `default`. Typed input accepts the
/// same unit suffixes as [`frequency_drag_value`], and the drag step tracks
/// the displayed unit.
pub fn defaulting_frequency_drag_value<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    default: f64,
) -> egui::DragValue<'a> {
    let speed = frequency_drag_step(*value, sig_figs);
    build_defaulting_value_drag(
        value,
        range,
        sig_figs,
        speed,
        default,
        format_frequency_drag_value,
        parse_frequency,
    )
}

fn build_defaulting_value_drag<'a>(
    value: &'a mut f64,
    range: std::ops::RangeInclusive<f64>,
    sig_figs: Option<u8>,
    speed: f64,
    default: f64,
    format: fn(f64, Option<u8>) -> String,
    parse: fn(&str) -> Option<f64>,
) -> egui::DragValue<'a> {
    let min = *range.start();
    let max = *range.end();
    let default = round_for_sig_figs(default, sig_figs).clamp(min, max);
    egui::DragValue::from_get_set(move |new_value| {
        if let Some(new_value) = new_value {
            *value = round_for_sig_figs(new_value, sig_figs).clamp(min, max);
        }
        *value
    })
    .range(range)
    .speed(speed)
    .max_decimals(3)
    .custom_formatter(move |value, _| format(value, sig_figs))
    .custom_parser(move |text| {
        if text.trim().is_empty() {
            return Some(default);
        }
        Some(round_for_sig_figs(parse(text)?, sig_figs))
    })
}

/// A signed, unit-aware duration delta widget for a value stored in seconds.
///
/// The displayed unit switches between milliseconds and seconds; typed input
/// accepts both with a `ms`/`msec`/`s`/`sec` suffix or a bare number in
/// seconds. Malformed text is rejected and cannot become the committed delta.
pub fn duration_delta_drag_value<'a>(value: &'a mut f64) -> egui::DragValue<'a> {
    let speed = duration_delta_drag_speed(*value);
    egui::DragValue::new(value)
        .speed(speed)
        .max_decimals(3)
        .custom_formatter(|value, _| format_duration_compact(value))
        .custom_parser(parse_duration)
}

/// Drag speed in seconds per logical pixel for a signed duration delta.
pub fn duration_delta_drag_speed(delta: f64) -> f64 {
    duration_unit_scale(delta.abs()) * DURATION_DRAG_UNIT_FRACTION
}

pub fn paint_elided_text(
    painter: &egui::Painter,
    rect: egui::Rect,
    text: &str,
    font_id: egui::FontId,
    color: egui::Color32,
    centered: bool,
    rotated: bool,
) {
    let rect_width = if rotated { rect.height() } else { rect.width() };

    let galley = painter.layout_no_wrap(text.to_owned(), font_id.clone(), color);
    let text_width = galley.rect.width();

    let galley = if text_width > rect_width {
        let ellipsis = painter.layout_no_wrap("...".to_string(), font_id.clone(), color);
        let ellipsis_width = ellipsis.rect.width();
        let available_width = rect_width - ellipsis_width;

        if available_width > 0.0 {
            // Width grows with prefix length, so binary-search the longest
            // prefix that fits instead of re-laying out every character count.
            let boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
            let mut low = 0usize;
            let mut high = boundaries.len();
            while low < high {
                let mid = (low + high).div_ceil(2);
                let end = if mid == boundaries.len() {
                    text.len()
                } else {
                    boundaries[mid]
                };
                let width = painter
                    .layout_no_wrap(text[..end].to_owned(), font_id.clone(), color)
                    .rect
                    .width();
                if width <= available_width {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            let end = if low == boundaries.len() {
                text.len()
            } else {
                boundaries[low]
            };
            let combined = format!("{}...", &text[..end]);
            let final_galley = painter.layout_no_wrap(combined, font_id, color);
            Some(final_galley)
        } else {
            None
        }
    } else {
        Some(galley)
    };

    let Some(galley) = galley else {
        return;
    };

    let galley_anchor = match (centered, rotated) {
        (false, false) => egui::vec2(0., galley.rect.height() / 2.0),
        (false, true) => todo!(),
        (true, false) => egui::vec2(galley.rect.width() / 2.0, galley.rect.height() / 2.0),
        (true, true) => egui::vec2(galley.rect.height() / 2.0, -galley.rect.width() / 2.0),
    };

    let rect_anchor = match centered {
        false => rect.left_center(),
        true => rect.center(),
    };

    let angle = if rotated {
        -0.25 * std::f32::consts::TAU
    } else {
        0.
    };

    let shape = egui::epaint::TextShape {
        pos: rect_anchor - galley_anchor,
        galley,
        underline: egui::Stroke::NONE,
        fallback_color: color,
        override_text_color: None,
        opacity_factor: 1.,
        angle,
    };
    painter.add(shape);
}

/// Play state for the transmission inspector
#[derive(Clone, Debug, PartialEq)]
pub enum PlayState {
    Paused,
    PlayTemp { seek_on_release: f64 }, // Temporary play mode, with time to seek to on release
    Play,                              // Locked play mode
}

/// Inspector state that can be stored in processor history to share across transmissions
#[derive(Clone)]
pub struct TransmissionInspectorState {
    pub transmission_id: usize,
    pub time: f64,
    pub play_state: PlayState,
}

/// Response from stream_transmission_ui
pub struct StreamTransmissionResponse {
    pub response: egui::Response,
    pub pressed_at: Option<f64>,
}

/// Draw a transmission rectangle on a stream.
///
/// Returns a response containing the egui response and optionally the time where the transmission was pressed.
pub fn stream_transmission_ui(
    start_time: f64,
    end_time: f64,
    freq_min: f64,
    freq_max: f64,
    playhead: Option<f64>,
    ui: &mut egui::Ui,
    figure_painter: &egui::Painter,
    figure_rect: egui::Rect,
    viewport: &Viewport,
) -> StreamTransmissionResponse {
    // Convert to screen coordinates (X=time, Y=frequency)
    // Y axis is flipped: max freq (larger value) has smaller Y pixel coordinate
    let left = figure_rect.left() + viewport.screen_space_x(start_time);
    let right = figure_rect.left() + viewport.screen_space_x(end_time);
    let top = figure_rect.top() + viewport.screen_space_y(freq_max);
    let bottom = figure_rect.top() + viewport.screen_space_y(freq_min);

    // Draw a rectangle around the channel
    let rect = egui::Rect {
        min: egui::pos2(left, top),
        max: egui::pos2(right, bottom),
    };

    let interact_id = ui.scope_id().with("transmission_interact");
    let response = ui.interact(
        rect.intersect(figure_rect),
        interact_id,
        egui::Sense::click_and_drag(),
    );

    let visuals = ui.visuals().widgets.style(&response);

    figure_painter.rect_stroke(
        rect,
        visuals.corner_radius,
        visuals.fg_stroke,
        egui::StrokeKind::Outside,
    );

    // Check if the transmission was pressed and calculate the time
    let pressed_at = if let Some(pointer_pos) = ui.ctx().pointer_interact_pos()
        && response.hovered()
        && ui.ctx().input(|i| i.pointer.primary_pressed())
    {
        let x = pointer_pos.x - figure_rect.left();
        Some(viewport.canvas_x(x))
    } else {
        None
    };

    // Draw vertical playhead line if provided
    if let Some(playhead_time) = playhead {
        let x = figure_rect.left() + viewport.screen_space_x(playhead_time);
        figure_painter.line_segment(
            [egui::pos2(x, top), egui::pos2(x, bottom)],
            egui::Stroke::new(2.0, visuals.fg_stroke.color),
        );
    }

    StreamTransmissionResponse {
        response,
        pressed_at,
    }
}

#[derive(Clone, Debug)]
pub struct Viewport {
    pub translation_x: f64,
    pub translation_y: f64,
    pub scale_x: f64,
    pub scale_y: f64,
}

impl Viewport {
    pub fn new() -> Self {
        Self {
            translation_x: 0.0,
            translation_y: 0.0,
            scale_x: 1e3,  // X is time
            scale_y: 1e-3, // Y is frequency
        }
    }

    // X axis is time
    pub fn screen_space_x(&self, time: f64) -> f32 {
        (time * self.scale_x + self.translation_x) as f32
    }
    // Y axis is frequency (negated so high frequencies are at top)
    pub fn screen_space_y(&self, freq: f64) -> f32 {
        (-freq * self.scale_y + self.translation_y) as f32
    }
    pub fn canvas_x(&self, x: f32) -> f64 {
        (x as f64 - self.translation_x) / self.scale_x
    }
    pub fn canvas_y(&self, y: f32) -> f64 {
        -(y as f64 - self.translation_y) / self.scale_y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_speed_tracks_the_displayed_unit() {
        let hz = frequency_drag_speed(500.0);
        let khz = frequency_drag_speed(20_000.0);
        let mhz = frequency_drag_speed(20_000_000.0);
        let ghz = frequency_drag_speed(20_000_000_000.0);

        assert_eq!(hz, FREQUENCY_DRAG_UNIT_FRACTION);
        assert!((khz / hz - 1e3).abs() < 1e-9);
        assert!((mhz / khz - 1e3).abs() < 1e-9);
        assert!((ghz / mhz - 1e3).abs() < 1e-9);
    }

    #[test]
    fn drag_speed_falls_back_for_invalid_values() {
        assert_eq!(frequency_drag_speed(-1.0), FREQUENCY_DRAG_UNIT_FRACTION);
        assert_eq!(frequency_drag_speed(f64::NAN), FREQUENCY_DRAG_UNIT_FRACTION);
        assert_eq!(frequency_drag_speed(1e12), FREQUENCY_DRAG_UNIT_FRACTION);
    }

    #[test]
    fn delta_drag_speeds_track_the_displayed_magnitude_unit() {
        assert_eq!(
            frequency_delta_drag_speed(-250e3),
            frequency_drag_speed(250e3)
        );
        assert_eq!(
            frequency_delta_drag_speed(-1.09e9),
            frequency_drag_speed(1.09e9)
        );
        assert_eq!(
            duration_delta_drag_speed(-0.5),
            DURATION_DRAG_UNIT_FRACTION * 1e-3
        );
        assert_eq!(duration_delta_drag_speed(1.5), DURATION_DRAG_UNIT_FRACTION);
        assert_eq!(
            duration_delta_drag_speed(f64::NAN),
            DURATION_DRAG_UNIT_FRACTION
        );
    }
}
