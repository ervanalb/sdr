/// Frequency prefix thresholds, all in Hz.
///
/// Prefixes switch at ten times the next unit, so a value stays in the smaller
/// unit until it reaches ten of the next one: `999 kHz` is still kHz, `1000
/// kHz` is displayed as `1 MHz`, and `1090 MHz` stays in MHz until `10 GHz`.
/// Keeping the thresholds in one place stops the gridline formatter and the
/// fixed-decimal helper from drifting.
pub const FREQ_KHZ_THRESHOLD_HZ: f64 = 1e4;
pub const FREQ_MHZ_THRESHOLD_HZ: f64 = 1e7;
pub const FREQ_GHZ_THRESHOLD_HZ: f64 = 1e10;
/// Values at or above this bound are not formatted; the existing behavior is
/// to print `XXX Hz` rather than adding a THz prefix.
pub const FREQ_MAX_EXCLUSIVE_HZ: f64 = 1e12;

/// The prefix used to display a frequency, selected by the shared thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrequencyUnit {
    Hz,
    KHz,
    MHz,
    GHz,
}

impl FrequencyUnit {
    /// Select the display unit for `freq`, or `None` for negative, non-finite,
    /// or out-of-range values (which are displayed as `XXX Hz`).
    pub fn select(freq: f64) -> Option<Self> {
        if !freq.is_finite() || !(0.0..FREQ_MAX_EXCLUSIVE_HZ).contains(&freq) {
            return None;
        }
        Some(if freq < FREQ_KHZ_THRESHOLD_HZ {
            Self::Hz
        } else if freq < FREQ_MHZ_THRESHOLD_HZ {
            Self::KHz
        } else if freq < FREQ_GHZ_THRESHOLD_HZ {
            Self::MHz
        } else {
            Self::GHz
        })
    }

    /// The unit suffix, without a leading space.
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Hz => "Hz",
            Self::KHz => "kHz",
            Self::MHz => "MHz",
            Self::GHz => "GHz",
        }
    }

    /// Hz per one displayed unit.
    pub fn scale(self) -> f64 {
        match self {
            Self::Hz => 1.0,
            Self::KHz => 1e3,
            Self::MHz => 1e6,
            Self::GHz => 1e9,
        }
    }

    /// Power of ten of [`Self::scale`], used by the gridline precision form.
    pub fn exponent(self) -> i32 {
        match self {
            Self::Hz => 0,
            Self::KHz => 3,
            Self::MHz => 6,
            Self::GHz => 9,
        }
    }
}

/// Display scale (Hz per displayed unit) for `freq`, defaulting to 1 Hz for
/// invalid or out-of-range values.
pub fn frequency_unit_scale(freq: f64) -> f64 {
    FrequencyUnit::select(freq).map_or(1.0, FrequencyUnit::scale)
}

const UNSUPPORTED_FREQUENCY: &str = "XXX Hz";

/// Format a frequency for a gridline whose period exponent is `precision`.
///
/// `precision` is the base-10 exponent of the gridline period, not a display
/// decimal count: the decimal count is `unit exponent - precision`, so the
/// labels retain the same precision behavior while the unit thresholds follow
/// the ten-times-the-next-unit rule.
pub fn format_freq(freq: f64, precision: i32) -> String {
    match FrequencyUnit::select(freq) {
        Some(unit) => {
            let decimals = (unit.exponent() - precision).max(0) as usize;
            format!("{:.*} {}", decimals, freq / unit.scale(), unit.suffix())
        }
        None => UNSUPPORTED_FREQUENCY.to_string(),
    }
}

/// Format a frequency with a fixed number of decimals in the shared display
/// unit. Used by the hardware sidebar, which previously hard-coded MHz.
pub fn format_freq_fixed(freq: f64, decimals: usize) -> String {
    match FrequencyUnit::select(freq) {
        Some(unit) => format!("{:.*} {}", decimals, freq / unit.scale(), unit.suffix()),
        None => UNSUPPORTED_FREQUENCY.to_string(),
    }
}

/// Compact frequency display: shared unit thresholds, at most three decimals,
/// trailing zeros trimmed. Used by the frequency entry widget and menu labels.
pub fn format_freq_compact(freq: f64) -> String {
    match FrequencyUnit::select(freq) {
        Some(unit) => {
            let text = trim_trailing_zeros(&format!("{:.3}", freq / unit.scale()));
            format!("{} {}", text, unit.suffix())
        }
        None => UNSUPPORTED_FREQUENCY.to_string(),
    }
}

fn trim_trailing_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

/// Parse a user-entered frequency into Hz.
///
/// Accepts a bare number in Hz or a case-insensitive unit suffix with optional
/// whitespace and optional `Hz`: `Hz`, `k`/`kHz`, `M`/`MHz`, `G`/`GHz`.
/// Decimals and scientific notation are accepted when the numeric parser
/// supports them (`1.09e9`). Empty, malformed, negative, NaN, and infinite
/// inputs are rejected.
pub fn parse_frequency(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase();

    // Longest suffixes first so `khz` is not mistaken for a bare `k`.
    let (number, multiplier) = if let Some(number) = lowered.strip_suffix("ghz") {
        (number, 1e9)
    } else if let Some(number) = lowered.strip_suffix("khz") {
        (number, 1e3)
    } else if let Some(number) = lowered.strip_suffix("mhz") {
        (number, 1e6)
    } else if let Some(number) = lowered.strip_suffix("hz") {
        (number, 1.0)
    } else if let Some(number) = lowered.strip_suffix('g') {
        (number, 1e9)
    } else if let Some(number) = lowered.strip_suffix('m') {
        (number, 1e6)
    } else if let Some(number) = lowered.strip_suffix('k') {
        (number, 1e3)
    } else {
        (lowered.as_str(), 1.0)
    };

    let number = number.trim();
    if number.is_empty() {
        return None;
    }
    let value = number.parse::<f64>().ok()? * multiplier;
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    Some(value)
}

pub fn format_time(time: f64, precision: i32) -> String {
    format!("{:.*} s", (-precision).max(0) as usize, time)
}

/// Strip one leading sign from a delta and report the sign separately. The
/// unit parsers reject negative magnitudes, so signed fields peel the sign
/// first and then reuse the unsigned parser.
fn split_sign(text: &str) -> (f64, &str) {
    if let Some(rest) = text.strip_prefix('-') {
        (-1.0, rest)
    } else if let Some(rest) = text.strip_prefix('+') {
        (1.0, rest)
    } else {
        (1.0, text)
    }
}

/// Smallest increment represented by `sig_figs` significant figures at
/// `value`'s magnitude (for example 10 Hz at 500 Hz with two significant
/// figures, and 1 Hz at 99 Hz).
pub fn significant_figure_step(value: f64, sig_figs: u8) -> f64 {
    let sig_figs = sig_figs.clamp(1, 15) as i32;
    let magnitude = value.abs();
    if !magnitude.is_finite() || magnitude == 0.0 {
        return 1.0;
    }
    let exponent = magnitude.log10().floor() as i32;
    10f64.powi(exponent - (sig_figs - 1))
}

/// Round a value to `sig_figs` significant figures.
pub fn round_to_significant_figures(value: f64, sig_figs: u8) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let step = significant_figure_step(value, sig_figs);
    let step_exponent = step.log10().round() as i32;
    let rounded = (value / step).round() * step;
    let decimals = (-step_exponent).max(0);
    let rounded = if decimals > 0 {
        let scale = 10f64.powi(decimals);
        (rounded * scale).round() / scale
    } else {
        rounded
    };
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Compact frequency display rounded to `sig_figs` significant figures, using
/// the shared unit thresholds.
pub fn format_freq_significant(freq: f64, sig_figs: u8) -> String {
    let rounded = round_to_significant_figures(freq, sig_figs);
    let Some(unit) = FrequencyUnit::select(rounded) else {
        return UNSUPPORTED_FREQUENCY.to_string();
    };
    let text = format_significant_scaled(rounded / unit.scale(), sig_figs);
    format!("{text} {}", unit.suffix())
}

fn format_significant_scaled(scaled: f64, sig_figs: u8) -> String {
    let decimals = if scaled == 0.0 || !scaled.is_finite() {
        0
    } else {
        let exponent = scaled.abs().log10().floor() as i32;
        (sig_figs.clamp(1, 15) as i32 - 1 - exponent).max(0) as usize
    };
    trim_trailing_zeros(&format!("{:.*}", decimals, scaled.abs()))
}

/// Parse a signed frequency delta, in Hz. Accepts the same unit suffixes as
/// [`parse_frequency`] with an optional leading `+` or `-`, so `-250k` is
/// -250 kHz while the unsigned frequency widget still rejects negatives.
pub fn parse_frequency_delta(input: &str) -> Option<f64> {
    let (sign, magnitude) = split_sign(input.trim());
    Some(sign * parse_frequency(magnitude.trim())?)
}

/// Compact signed frequency delta using the shared unit thresholds.
pub fn format_frequency_delta(delta: f64) -> String {
    if !delta.is_finite() {
        return UNSUPPORTED_FREQUENCY.to_string();
    }
    let sign = if delta.is_sign_negative() && delta != 0.0 {
        "-"
    } else {
        ""
    };
    format!("{sign}{}", format_freq_compact(delta.abs()))
}

/// Display unit for a time delta stored in seconds. Deltas below one second
/// use milliseconds, larger ones seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DurationUnit {
    Milliseconds,
    Seconds,
}

impl DurationUnit {
    pub fn select(delta: f64) -> Option<Self> {
        if !delta.is_finite() {
            return None;
        }
        Some(if delta.abs() < 1.0 {
            Self::Milliseconds
        } else {
            Self::Seconds
        })
    }

    pub fn suffix(self) -> &'static str {
        match self {
            Self::Milliseconds => "ms",
            Self::Seconds => "s",
        }
    }

    /// Seconds per one displayed unit.
    pub fn scale(self) -> f64 {
        match self {
            Self::Milliseconds => 1e-3,
            Self::Seconds => 1.0,
        }
    }
}

/// Seconds per displayed unit for `delta`, defaulting to seconds for invalid
/// values.
pub fn duration_unit_scale(delta: f64) -> f64 {
    DurationUnit::select(delta).map_or(1.0, DurationUnit::scale)
}

const UNSUPPORTED_DURATION: &str = "XXX s";

/// Compact signed duration using milliseconds or seconds.
pub fn format_duration_compact(delta: f64) -> String {
    let Some(unit) = DurationUnit::select(delta) else {
        return UNSUPPORTED_DURATION.to_string();
    };
    let sign = if delta.is_sign_negative() && delta != 0.0 {
        "-"
    } else {
        ""
    };
    let text = trim_trailing_zeros(&format!("{:.3}", delta.abs() / unit.scale()));
    format!("{sign}{text} {}", unit.suffix())
}

/// Compact duration display rounded to `sig_figs` significant figures, using
/// milliseconds or seconds.
pub fn format_duration_significant(seconds: f64, sig_figs: u8) -> String {
    let rounded = round_to_significant_figures(seconds, sig_figs);
    let Some(unit) = DurationUnit::select(rounded) else {
        return UNSUPPORTED_DURATION.to_string();
    };
    let sign = if rounded.is_sign_negative() && rounded != 0.0 {
        "-"
    } else {
        ""
    };
    let text = format_significant_scaled(rounded.abs() / unit.scale(), sig_figs);
    format!("{sign}{text} {}", unit.suffix())
}

/// Parse a signed duration into seconds. Accepts a bare number in seconds or
/// a case-insensitive `s`/`sec`/`ms`/`msec` suffix: `1.5`, `1500 ms`,
/// `-0.25s`. Empty, malformed, negative-magnitude, and non-finite inputs are
/// rejected; the sign is handled separately so deltas may be negative.
pub fn parse_duration(input: &str) -> Option<f64> {
    let (sign, rest) = split_sign(input.trim());
    let rest = rest.trim();
    if rest.is_empty() {
        return None;
    }
    let lowered = rest.to_ascii_lowercase();
    let (number, multiplier) = if let Some(number) = lowered.strip_suffix("msec") {
        (number, 1e-3)
    } else if let Some(number) = lowered.strip_suffix("ms") {
        (number, 1e-3)
    } else if let Some(number) = lowered.strip_suffix("sec") {
        (number, 1.0)
    } else if let Some(number) = lowered.strip_suffix('s') {
        (number, 1.0)
    } else {
        (lowered.as_str(), 1.0)
    };
    let number = number.trim();
    if number.is_empty() {
        return None;
    }
    let magnitude = number.parse::<f64>().ok()? * multiplier;
    if !magnitude.is_finite() || magnitude < 0.0 {
        return None;
    }
    Some(sign * magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_thresholds_switch_at_ten_times_the_next_unit() {
        // Hz / kHz boundary at 10 kHz.
        assert_eq!(FrequencyUnit::select(9_999.0), Some(FrequencyUnit::Hz));
        assert_eq!(FrequencyUnit::select(10_000.0), Some(FrequencyUnit::KHz));
        // kHz / MHz boundary at 10 MHz.
        assert_eq!(FrequencyUnit::select(9_999_999.0), Some(FrequencyUnit::KHz));
        assert_eq!(
            FrequencyUnit::select(10_000_000.0),
            Some(FrequencyUnit::MHz)
        );
        // MHz / GHz boundary at 10 GHz.
        assert_eq!(
            FrequencyUnit::select(9_999_999_999.0),
            Some(FrequencyUnit::MHz)
        );
        assert_eq!(
            FrequencyUnit::select(10_000_000_000.0),
            Some(FrequencyUnit::GHz)
        );
    }

    #[test]
    fn format_freq_keeps_mhz_until_ten_ghz() {
        assert_eq!(format_freq(1090e6, 6), "1090 MHz");
        assert_eq!(format_freq(1.09e9, 6), "1090 MHz");
        assert_eq!(format_freq(6e9, 6), "6000 MHz");
        assert_eq!(format_freq(10e9, 9), "10 GHz");
        assert_eq!(format_freq(10e9, 6), "10.000 GHz");
    }

    #[test]
    fn format_freq_preserves_gridline_precision_behavior() {
        assert_eq!(format_freq(13_000.0, 3), "13 kHz");
        assert_eq!(format_freq(12_500.0, 2), "12.5 kHz");
        assert_eq!(format_freq(2.4e6, 6), "2400 kHz");
        assert_eq!(format_freq(2.4e6, 3), "2400 kHz");
        assert_eq!(format_freq(2.4e6, 0), "2400.000 kHz");
        assert_eq!(format_freq(12.4e6, 6), "12 MHz");
        assert_eq!(format_freq(500.0, 0), "500 Hz");
        assert_eq!(format_freq(15_000.0, 2), "15.0 kHz");
    }

    #[test]
    fn format_freq_rejects_negative_and_out_of_range_values() {
        assert_eq!(format_freq(-1.0, 0), "XXX Hz");
        assert_eq!(format_freq(f64::NAN, 0), "XXX Hz");
        assert_eq!(format_freq(f64::INFINITY, 0), "XXX Hz");
        assert_eq!(format_freq(1e12, 0), "XXX Hz");
        assert_eq!(format_freq(f64::MAX, 0), "XXX Hz");
        assert_eq!(format_freq(0.0, 0), "0 Hz");
    }

    #[test]
    fn fixed_formatter_uses_shared_unit_selection() {
        assert_eq!(format_freq_fixed(1090e6, 3), "1090.000 MHz");
        assert_eq!(format_freq_fixed(10e9, 3), "10.000 GHz");
        assert_eq!(format_freq_fixed(500e3, 3), "500.000 kHz");
        assert_eq!(format_freq_fixed(5e3, 3), "5000.000 Hz");
        assert_eq!(format_freq_fixed(-1.0, 3), "XXX Hz");
    }

    #[test]
    fn compact_formatter_trims_trailing_zeros() {
        assert_eq!(format_freq_compact(1090e6), "1090 MHz");
        assert_eq!(format_freq_compact(1090.5e6), "1090.5 MHz");
        assert_eq!(format_freq_compact(2.4e6), "2400 kHz");
        assert_eq!(format_freq_compact(12.4e6), "12.4 MHz");
        assert_eq!(format_freq_compact(500e3), "500 kHz");
        assert_eq!(format_freq_compact(500.0), "500 Hz");
        assert_eq!(format_freq_compact(0.0), "0 Hz");
        assert_eq!(format_freq_compact(10e9), "10 GHz");
        assert_eq!(format_freq_compact(-5.0), "XXX Hz");
    }

    #[test]
    fn parser_accepts_suffix_aliases_and_whitespace() {
        assert_eq!(parse_frequency("1090M"), Some(1.09e9));
        assert_eq!(parse_frequency("1090 MHz"), Some(1.09e9));
        assert_eq!(parse_frequency("1090mhz"), Some(1.09e9));
        assert_eq!(parse_frequency("1.09 GHz"), Some(1.09e9));
        assert_eq!(parse_frequency("500k"), Some(500e3));
        assert_eq!(parse_frequency("500 kHz"), Some(500e3));
        assert_eq!(parse_frequency("2.4G"), Some(2.4e9));
        assert_eq!(parse_frequency("1000 Hz"), Some(1000.0));
        assert_eq!(parse_frequency("1000hz"), Some(1000.0));
        assert_eq!(parse_frequency("1000"), Some(1000.0));
        assert_eq!(parse_frequency(" 1.5 k "), Some(1_500.0));
        assert_eq!(parse_frequency("1.09e9"), Some(1.09e9));
    }

    #[test]
    fn parser_rejects_invalid_negative_and_non_finite() {
        for input in [
            "", "   ", "Hz", "k", "abc", "1.2.3", "-500k", "-1", "NaN", "inf", "-inf", "1e", "+",
        ] {
            assert_eq!(parse_frequency(input), None, "input {input:?}");
        }
    }

    #[test]
    fn parser_accepts_zero() {
        assert_eq!(parse_frequency("0"), Some(0.0));
        assert_eq!(parse_frequency("0 Hz"), Some(0.0));
    }

    #[test]
    fn signed_frequency_deltas_accept_units_and_negative_values() {
        assert_eq!(parse_frequency_delta("-250k"), Some(-250e3));
        assert_eq!(parse_frequency_delta("+1.09 GHz"), Some(1.09e9));
        assert_eq!(parse_frequency_delta("500 kHz"), Some(500e3));
        assert_eq!(parse_frequency_delta("0"), Some(0.0));
        assert_eq!(parse_frequency_delta("-1.5e6"), Some(-1.5e6));
        // The unsigned parser still rejects negatives.
        assert_eq!(parse_frequency("-250k"), None);
        for input in ["", "-", "+", "--1k", "nan", "-inf", "abc"] {
            assert_eq!(parse_frequency_delta(input), None, "input {input:?}");
        }

        assert_eq!(format_frequency_delta(-250e3), "-250 kHz");
        assert_eq!(format_frequency_delta(1.09e9), "1090 MHz");
        assert_eq!(format_frequency_delta(0.0), "0 Hz");
        // Negative zero must not print a sign.
        assert_eq!(format_frequency_delta(-0.0), "0 Hz");
        assert_eq!(format_frequency_delta(f64::NAN), "XXX Hz");
    }

    #[test]
    fn significant_figure_formatting_tracks_magnitude() {
        assert_eq!(format_freq_significant(500.0, 2), "500 Hz");
        assert_eq!(format_freq_significant(490.0, 2), "490 Hz");
        assert_eq!(format_freq_significant(100.0, 2), "100 Hz");
        assert_eq!(format_freq_significant(99.0, 2), "99 Hz");
        assert_eq!(format_freq_significant(98.0, 2), "98 Hz");
        assert_eq!(format_freq_significant(12_345.0, 2), "12 kHz");
        assert_eq!(format_duration_significant(0.015, 2), "15 ms");
        assert_eq!(round_to_significant_figures(494.0, 2), 490.0);
        assert_eq!(round_to_significant_figures(99.4, 2), 99.0);
        assert_eq!(round_to_significant_figures(0.015, 2), 0.015);
        assert_eq!(significant_figure_step(500.0, 2), 10.0);
        assert_eq!(significant_figure_step(99.0, 2), 1.0);
    }

    #[test]
    fn duration_deltas_use_milliseconds_and_seconds() {
        assert_eq!(parse_duration("1.5"), Some(1.5));
        assert_eq!(parse_duration("1.5 s"), Some(1.5));
        assert_eq!(parse_duration("1500ms"), Some(1.5));
        assert_eq!(parse_duration(" 250 msec "), Some(0.25));
        assert_eq!(parse_duration("-0.5s"), Some(-0.5));
        assert_eq!(parse_duration("-500 ms"), Some(-0.5));
        assert_eq!(parse_duration("0"), Some(0.0));
        for input in ["", "-", "+", "s", "ms", "--1s", "nan", "inf", "-inf", "abc"] {
            assert_eq!(parse_duration(input), None, "input {input:?}");
        }

        assert_eq!(format_duration_compact(0.5), "500 ms");
        assert_eq!(format_duration_compact(1.5), "1.5 s");
        assert_eq!(format_duration_compact(-0.5), "-500 ms");
        assert_eq!(format_duration_compact(0.0), "0 ms");
        assert_eq!(format_duration_compact(-0.0), "0 ms");
        assert_eq!(format_duration_compact(f64::NAN), "XXX s");
        assert_eq!(duration_unit_scale(-0.5), 1e-3);
        assert_eq!(duration_unit_scale(1.5), 1.0);
        assert_eq!(duration_unit_scale(f64::NAN), 1.0);
    }
}
