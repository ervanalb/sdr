//! System-wide channel plans used by the canvas context menu.
//!
//! The catalog is read from `channels.json` in the same `.../sdr/` config
//! directory as `preferences.json`. It is never stored in `.sdr` documents; a
//! plan only affects processors created after it is loaded.
//!
//! Matching rule: every center on the plan's grid
//! (`frequency_min + k * spacing`) whose passband (`center ± bandwidth / 2`)
//! strictly contains the click becomes a candidate, so overlapping channels
//! are all offered. When no passband contains the click but the click is
//! inside `frequency_min..=frequency_max` (for example in a gap between
//! narrower channels), it falls back to the nearest grid center with ties
//! rounding up. A single-center plan covers its passband: the 1090 MHz /
//! 2 MHz ADS-B plan offers its center for clicks within ±1 MHz, and a
//! 88.1-107.9 MHz / 200 kHz / 200 kHz plan offers 100.3 MHz but not
//! 100.2 MHz.

use crate::{format::format_freq_compact, preferences::CONFIG_DIR_NAME};
use serde::Deserialize;
use std::path::Path;

pub const CHANNEL_PLAN_FILE_NAME: &str = "channels.json";
pub const CURRENT_VERSION: u32 = 1;

/// One validated creation option for a clicked frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelCandidate {
    pub plan_name: String,
    pub processor_key: String,
    pub frequency: f64,
    pub bandwidth: f64,
    pub settings: serde_json::Value,
}

impl ChannelCandidate {
    /// Build the processor parameters this candidate describes.
    ///
    /// Returns `None` if the plan's type key or settings are not accepted by
    /// the processor type (the loader normally filters those entries out).
    pub fn specific_parameters(&self) -> Option<crate::processor::SpecificProcessorParameters> {
        let mut parameters =
            crate::processor::SpecificProcessorParameters::from_type_key(&self.processor_key)?;
        parameters
            .apply_channel_preset(self.frequency, self.bandwidth, &self.settings)
            .ok()?;
        Some(parameters)
    }

    /// Explicit processor title from the channel plan and center frequency.
    pub fn title(&self) -> String {
        format!(
            "{} - {}",
            self.plan_name,
            format_freq_compact(self.frequency)
        )
    }

    /// Menu label, using the candidate's explicit processor title.
    pub fn menu_label(&self) -> String {
        format!("Add Processor: {}", self.title())
    }
}

#[derive(Clone, Debug)]
struct ChannelPlan {
    name: String,
    processor_key: String,
    frequency_min: f64,
    frequency_max: f64,
    spacing: f64,
    bandwidth: f64,
    settings: serde_json::Value,
}

/// Validated channel plans loaded from a system-wide file.
#[derive(Clone, Debug, Default)]
pub struct ChannelPlanCatalog {
    channels: Vec<ChannelPlan>,
}

impl ChannelPlanCatalog {
    /// Load the system catalog at `dirs::config_dir()/sdr/channels.json`.
    ///
    /// A missing or unreadable file is not an error: it produces an empty
    /// catalog (no menu options) with a logged warning. The file is edited
    /// externally for now, so no built-in plans are created implicitly.
    pub fn system() -> Self {
        let Some(path) =
            dirs::config_dir().map(|dir| dir.join(CONFIG_DIR_NAME).join(CHANNEL_PLAN_FILE_NAME))
        else {
            log::warn!("no config directory; no channel plans loaded");
            return Self::default();
        };
        Self::load_from_path(&path)
    }

    /// Load a catalog from an explicit path. Missing/corrupt whole-file state
    /// yields an empty catalog; individual invalid entries are skipped.
    pub fn load_from_path(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(data) => Self::from_json_str(&data, &path.display().to_string()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                log::warn!(
                    "channel plan file {} not found; no channel plans loaded",
                    path.display()
                );
                Self::default()
            }
            Err(error) => {
                log::warn!(
                    "could not read channel plan file {}: {}; no channel plans loaded",
                    path.display(),
                    error
                );
                Self::default()
            }
        }
    }

    /// Parse and validate a catalog. Invalid entries are skipped with a
    /// warning; the returned catalog only contains usable plans.
    pub fn from_json_str(data: &str, source: &str) -> Self {
        let raw: RawFile = match serde_json::from_str(data) {
            Ok(raw) => raw,
            Err(error) => {
                log::warn!("could not parse channel plan file {source}: {error}");
                return Self::default();
            }
        };

        if raw.version > CURRENT_VERSION {
            log::warn!(
                "channel plan file {source} has unsupported version {} (supported {CURRENT_VERSION}); \
                 no channel plans loaded",
                raw.version
            );
            return Self::default();
        }

        let mut channels = Vec::new();
        for (index, entry) in raw.channels.into_iter().enumerate() {
            match validate_entry(entry) {
                Ok(plan) => channels.push(plan),
                Err(reason) => {
                    log::warn!("skipping channel plan {} in {source}: {reason}", index + 1)
                }
            }
        }
        Self { channels }
    }

    /// Every channel whose passband contains `frequency`. Each matching plan
    /// contributes one candidate per covered grid center; a plan with no covered
    /// center falls back to its nearest grid center. Candidates are ordered by
    /// frequency, then plan name, then processor key.
    pub fn candidates(&self, frequency: f64) -> Vec<ChannelCandidate> {
        if !frequency.is_finite() {
            return Vec::new();
        }
        let mut candidates = Vec::new();
        for plan in &self.channels {
            let centers = channel_centers_covering(
                frequency,
                plan.frequency_min,
                plan.frequency_max,
                plan.spacing,
                plan.bandwidth,
            );
            let centers = if centers.is_empty() {
                snap_to_channel_center(
                    frequency,
                    plan.frequency_min,
                    plan.frequency_max,
                    plan.spacing,
                )
                .into_iter()
                .collect()
            } else {
                centers
            };
            for frequency in centers {
                candidates.push(ChannelCandidate {
                    plan_name: plan.name.clone(),
                    processor_key: plan.processor_key.clone(),
                    frequency,
                    bandwidth: plan.bandwidth,
                    settings: plan.settings.clone(),
                });
            }
        }
        candidates.sort_by(|a, b| {
            a.frequency
                .partial_cmp(&b.frequency)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.plan_name.cmp(&b.plan_name))
                .then_with(|| a.processor_key.cmp(&b.processor_key))
        });
        candidates
    }

    /// Every channel whose center frequency lies inside `frequency_low..=frequency_high`.
    /// Each matching plan contributes one candidate per grid center inside the
    /// range, ordered by frequency, then plan name, then processor key.
    pub fn candidates_in_range(
        &self,
        frequency_low: f64,
        frequency_high: f64,
    ) -> Vec<ChannelCandidate> {
        if !frequency_low.is_finite() || !frequency_high.is_finite() {
            return Vec::new();
        }
        let low = frequency_low.min(frequency_high);
        let high = frequency_low.max(frequency_high);
        let mut candidates = Vec::new();
        for plan in &self.channels {
            if !plan.frequency_min.is_finite()
                || !plan.frequency_max.is_finite()
                || !plan.spacing.is_finite()
                || plan.spacing <= 0.0
                || plan.frequency_min > plan.frequency_max
            {
                continue;
            }
            let range_low = low.max(plan.frequency_min);
            let range_high = high.min(plan.frequency_max);
            if range_low > range_high {
                continue;
            }
            let max_k = ((plan.frequency_max - plan.frequency_min) / plan.spacing + 1e-9).floor();
            if !max_k.is_finite() || max_k < 0.0 {
                continue;
            }
            let max_k = max_k.min(i64::MAX as f64) as i64;
            let k_min = (((range_low - plan.frequency_min) / plan.spacing) - 1e-9)
                .ceil()
                .max(0.0) as i64;
            let k_max = (((range_high - plan.frequency_min) / plan.spacing) + 1e-9)
                .floor()
                .min(max_k as f64) as i64;
            for k in k_min..=k_max {
                let frequency = plan.frequency_min + k as f64 * plan.spacing;
                if frequency < low || frequency > high {
                    continue;
                }
                candidates.push(ChannelCandidate {
                    plan_name: plan.name.clone(),
                    processor_key: plan.processor_key.clone(),
                    frequency,
                    bandwidth: plan.bandwidth,
                    settings: plan.settings.clone(),
                });
            }
        }
        candidates.sort_by(|a, b| {
            a.frequency
                .partial_cmp(&b.frequency)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.plan_name.cmp(&b.plan_name))
                .then_with(|| a.processor_key.cmp(&b.processor_key))
        });
        candidates
    }

    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }
}

/// Grid centers whose channel passband (`center ± bandwidth / 2`) strictly
/// contains `frequency`. Returns an empty list when the click is in a gap
/// between channels or outside every channel passband. Strict containment
/// keeps channels that only touch at a boundary, and the channel centered on
/// an exact center, from adding neighbors.
pub fn channel_centers_covering(
    frequency: f64,
    frequency_min: f64,
    frequency_max: f64,
    spacing: f64,
    bandwidth: f64,
) -> Vec<f64> {
    if !frequency.is_finite()
        || !frequency_min.is_finite()
        || !frequency_max.is_finite()
        || !spacing.is_finite()
        || spacing <= 0.0
        || !bandwidth.is_finite()
        || bandwidth <= 0.0
        || frequency_min > frequency_max
    {
        return Vec::new();
    }

    let max_k = ((frequency_max - frequency_min) / spacing + 1e-9).floor();
    if !max_k.is_finite() || max_k < 0.0 {
        return Vec::new();
    }
    let max_k = max_k.min(i64::MAX as f64) as i64;

    let half = 0.5 * bandwidth;
    // Widen the integer bounds by one on each side and filter by the exact
    // distance below, so floating-point division cannot drop a boundary center.
    let k_min = (((frequency - half - frequency_min) / spacing).floor() - 1.0).max(0.0) as i64;
    let k_max =
        (((frequency + half - frequency_min) / spacing).ceil() + 1.0).min(max_k as f64) as i64;

    let mut centers = Vec::new();
    for k in k_min..=k_max {
        let center = frequency_min + k as f64 * spacing;
        if (frequency - center).abs() < half {
            centers.push(center);
        }
    }
    centers
}

/// Snap `frequency` to the nearest center on the `frequency_min + k * spacing`
/// grid inside `frequency_min..=frequency_max`.
///
/// Returns `None` when the frequency is outside the plan range or the grid is
/// invalid. Ties round toward the higher center.
pub fn snap_to_channel_center(
    frequency: f64,
    frequency_min: f64,
    frequency_max: f64,
    spacing: f64,
) -> Option<f64> {
    if !frequency.is_finite()
        || !frequency_min.is_finite()
        || !frequency_max.is_finite()
        || !spacing.is_finite()
        || spacing <= 0.0
        || frequency_min > frequency_max
    {
        return None;
    }
    if frequency < frequency_min || frequency > frequency_max {
        return None;
    }

    // The epsilon keeps an exact upper grid point (for example 107.9 MHz from
    // 88.1 MHz + 198 * 100 kHz) from slipping to the previous center because
    // of floating-point division.
    let max_k = ((frequency_max - frequency_min) / spacing + 1e-9).floor();
    let k = ((frequency - frequency_min) / spacing)
        .round()
        .clamp(0.0, max_k);
    Some(frequency_min + k * spacing)
}

fn validate_entry(entry: RawEntry) -> Result<ChannelPlan, String> {
    if !entry.frequency_min.is_finite()
        || !entry.frequency_max.is_finite()
        || entry.frequency_min > entry.frequency_max
    {
        return Err("frequency range must be finite with min <= max".to_string());
    }
    if !entry.spacing.is_finite() || entry.spacing <= 0.0 {
        return Err("spacing must be finite and positive".to_string());
    }
    if !entry.bandwidth.is_finite() || entry.bandwidth <= 0.0 {
        return Err("bandwidth must be finite and positive".to_string());
    }

    let mut parameters =
        crate::processor::SpecificProcessorParameters::from_type_key(&entry.processor)
            .ok_or_else(|| format!("unknown processor type {:?}", entry.processor))?;

    // The center grid must contain at least one point in the range.
    if snap_to_channel_center(
        entry.frequency_min,
        entry.frequency_min,
        entry.frequency_max,
        entry.spacing,
    )
    .is_none()
    {
        return Err("frequency range has no valid channel centers".to_string());
    }

    parameters
        .apply_channel_preset(entry.frequency_min, entry.bandwidth, &entry.settings)
        .map_err(|error| format!("invalid processor settings: {error}"))?;

    Ok(ChannelPlan {
        name: entry.name,
        processor_key: entry.processor,
        frequency_min: entry.frequency_min,
        frequency_max: entry.frequency_max,
        spacing: entry.spacing,
        bandwidth: entry.bandwidth,
        settings: entry.settings,
    })
}

fn default_version() -> u32 {
    CURRENT_VERSION
}

#[derive(Deserialize)]
struct RawFile {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    channels: Vec<RawEntry>,
}

#[derive(Deserialize)]
struct RawEntry {
    processor: String,
    name: String,
    frequency_min: f64,
    frequency_max: f64,
    spacing: f64,
    bandwidth: f64,
    #[serde(default)]
    settings: serde_json::Value,
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = r#"
    {
      "version": 1,
      "channels": [
        {
          "processor": "fm",
          "name": "Broadcast FM",
          "frequency_min": 88.1e6,
          "frequency_max": 107.9e6,
          "spacing": 100e3,
          "bandwidth": 200e3,
          "settings": { "squelch_db": -100.0, "squelch_hysteresis_db": 3.0 }
        }
      ]
    }
    "#;

    #[test]
    fn example_plan_offers_every_channel_whose_passband_contains_the_click() {
        let catalog = ChannelPlanCatalog::from_json_str(EXAMPLE, "test");
        assert!(!catalog.is_empty());

        // 100.75 MHz lies in the overlap of the 100.7 and 100.8 MHz channels.
        let candidates = catalog.candidates(100.75e6);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].frequency, 100.7e6);
        assert_eq!(candidates[1].frequency, 100.8e6);
        assert_eq!(candidates[0].bandwidth, 200e3);
        assert_eq!(candidates[0].plan_name, "Broadcast FM");
        assert_eq!(
            candidates[0].menu_label(),
            "Add Processor: Broadcast FM - 100.7 MHz"
        );
        assert_eq!(
            candidates[1].menu_label(),
            "Add Processor: Broadcast FM - 100.8 MHz"
        );

        let parameters = candidates[1].specific_parameters().expect("preset applies");
        let (frequency, bandwidth) = parameters.band_center_bandwidth();
        assert_eq!(frequency, 100.8e6);
        assert_eq!(bandwidth, 200e3);

        // At an exact center the neighboring channels touch its band edge
        // only, so only that channel is offered.
        let at_center = catalog.candidates(100.8e6);
        assert_eq!(at_center.len(), 1);
        assert_eq!(at_center[0].frequency, 100.8e6);
    }

    #[test]
    fn non_overlapping_plan_falls_back_to_the_nearest_center() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "fm", "name": "Narrow", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 50e3 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");

        let candidates = catalog.candidates(100.04e6);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].frequency, 100.0e6);

        let tie = catalog.candidates(100.05e6);
        assert_eq!(tie.len(), 1);
        assert_eq!(tie[0].frequency, 100.1e6);
    }

    #[test]
    fn matching_uses_the_whole_range_and_ties_round_up() {
        // Inside the plan range but between centers.
        assert_eq!(
            snap_to_channel_center(102.84e6, 88.1e6, 107.9e6, 100e3),
            Some(102.8e6)
        );
        assert_eq!(
            snap_to_channel_center(102.85e6, 88.1e6, 107.9e6, 100e3),
            Some(102.9e6)
        );
        // Exact range endpoints are valid centers.
        assert_eq!(
            snap_to_channel_center(88.1e6, 88.1e6, 107.9e6, 100e3),
            Some(88.1e6)
        );
        assert_eq!(
            snap_to_channel_center(107.9e6, 88.1e6, 107.9e6, 100e3),
            Some(107.9e6)
        );
        // Outside the range or invalid grids produce no candidate.
        assert_eq!(snap_to_channel_center(88.0e6, 88.1e6, 107.9e6, 100e3), None);
        assert_eq!(snap_to_channel_center(100e6, 107.9e6, 88.1e6, 100e3), None);
        assert_eq!(snap_to_channel_center(100e6, 90e6, 110e6, 0.0), None);
        assert_eq!(snap_to_channel_center(f64::NAN, 90e6, 110e6, 1e3), None);
    }

    #[test]
    fn multiple_plans_produce_ordered_candidates() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "fm", "name": "Later", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 200e3, "bandwidth": 180e3 },
            { "processor": "fm", "name": "Earlier", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 200e3 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");
        let candidates = catalog.candidates(100.04e6);
        assert_eq!(candidates.len(), 3);
        // Both plans cover 100.0; Earlier's overlapping 100 kHz grid also
        // covers 100.1. Equal frequencies order by plan name.
        assert_eq!(candidates[0].frequency, 100.0e6);
        assert_eq!(candidates[0].plan_name, "Earlier");
        assert_eq!(candidates[1].frequency, 100.0e6);
        assert_eq!(candidates[1].plan_name, "Later");
        assert_eq!(candidates[2].frequency, 100.1e6);
        assert_eq!(candidates[2].plan_name, "Earlier");
    }

    #[test]
    fn invalid_entries_are_skipped_without_losing_valid_ones() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "nope", "name": "Unknown", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 200e3 },
            { "processor": "fm", "name": "Bad range", "frequency_min": 110e6, "frequency_max": 90e6,
              "spacing": 100e3, "bandwidth": 200e3 },
            { "processor": "fm", "name": "Bad spacing", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 0, "bandwidth": 200e3 },
            { "processor": "fm", "name": "Bad settings", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 200e3, "settings": { "nope": 1 } },
            { "processor": "fm", "name": "Good", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 200e3 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");
        let candidates = catalog.candidates(100e6);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].plan_name, "Good");
    }

    #[test]
    fn whole_file_failure_produces_no_options() {
        assert!(ChannelPlanCatalog::from_json_str("not json", "test").is_empty());
        assert!(
            ChannelPlanCatalog::from_json_str(r#"{"version": 2, "channels": []}"#, "test")
                .is_empty()
        );
        assert!(ChannelPlanCatalog::default().candidates(100e6).is_empty());
    }

    #[test]
    fn am_plan_applies_agc_preset_and_rejects_bad_settings() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "am", "name": "Airband AM", "frequency_min": 118e6, "frequency_max": 137e6,
              "spacing": 8.33e3, "bandwidth": 8.33e3,
              "settings": { "gain_up_time_constant": 0.2, "gain_down_time_constant": 0.02,
                            "dc_time_constant": 0.4, "target_max_amplitude": 0.9 } },
            { "processor": "am", "name": "Bad target", "frequency_min": 118e6, "frequency_max": 137e6,
              "spacing": 8.33e3, "bandwidth": 8.33e3, "settings": { "target_max_amplitude": 0.0 } },
            { "processor": "am", "name": "Bad time", "frequency_min": 118e6, "frequency_max": 137e6,
              "spacing": 8.33e3, "bandwidth": 8.33e3, "settings": { "dc_time_constant": -1.0 } },
            { "processor": "am", "name": "Bad key", "frequency_min": 118e6, "frequency_max": 137e6,
              "spacing": 8.33e3, "bandwidth": 8.33e3, "settings": { "gain": 2.0 } },
            { "processor": "am", "name": "Defaults", "frequency_min": 118e6, "frequency_max": 137e6,
              "spacing": 8.33e3, "bandwidth": 8.33e3 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");
        let candidates = catalog.candidates(118e6);
        assert_eq!(candidates.len(), 2);

        let configured = candidates
            .iter()
            .find(|candidate| candidate.plan_name == "Airband AM")
            .unwrap()
            .specific_parameters()
            .expect("preset applies");
        match configured {
            crate::processor::SpecificProcessorParameters::Am(am) => {
                assert_eq!(am.frequency, 118e6);
                assert_eq!(am.bandwidth, 8.33e3);
                assert_eq!(am.gain_up_time_constant, 0.2);
                assert_eq!(am.gain_down_time_constant, 0.02);
                assert_eq!(am.dc_time_constant, 0.4);
                assert_eq!(am.target_max_amplitude, 0.9);
            }
            _ => panic!("expected AM"),
        }

        let defaults = candidates
            .iter()
            .find(|candidate| candidate.plan_name == "Defaults")
            .unwrap()
            .specific_parameters()
            .expect("preset applies");
        match defaults {
            crate::processor::SpecificProcessorParameters::Am(am) => {
                assert_eq!(am.gain_up_time_constant, 0.1);
                assert_eq!(am.gain_down_time_constant, 0.01);
                assert_eq!(am.dc_time_constant, 0.5);
                assert_eq!(am.target_max_amplitude, 0.8);
            }
            _ => panic!("expected AM"),
        }
    }

    #[test]
    fn single_center_plan_covers_its_passband() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "adsb", "name": "ADS-B", "frequency_min": 1090e6,
              "frequency_max": 1090e6, "spacing": 1e6, "bandwidth": 2e6 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");

        for clicked in [1089.5e6, 1090e6, 1090.5e6] {
            let candidates = catalog.candidates(clicked);
            assert_eq!(candidates.len(), 1, "clicked {clicked}");
            assert_eq!(candidates[0].frequency, 1090e6);
            assert_eq!(candidates[0].bandwidth, 2e6);
            let parameters = candidates[0].specific_parameters().expect("preset applies");
            match parameters {
                crate::processor::SpecificProcessorParameters::Adsb(adsb) => {
                    assert_eq!(adsb.frequency, 1090e6);
                    assert_eq!(adsb.bandwidth(), 2e6);
                }
                _ => panic!("expected ADSB"),
            }
        }
        assert!(catalog.candidates(1088.9e6).is_empty());
        assert!(catalog.candidates(1091.1e6).is_empty());
    }

    #[test]
    fn missing_settings_keep_processor_defaults() {
        let json = r#"
        {
          "version": 1,
          "channels": [
            { "processor": "fm", "name": "Defaults", "frequency_min": 90e6, "frequency_max": 110e6,
              "spacing": 100e3, "bandwidth": 200e3 }
          ]
        }
        "#;
        let catalog = ChannelPlanCatalog::from_json_str(json, "test");
        let parameters = catalog.candidates(100e6)[0]
            .specific_parameters()
            .expect("preset applies");
        match parameters {
            crate::processor::SpecificProcessorParameters::Fm(fm) => {
                assert_eq!(fm.frequency, 100e6);
                assert_eq!(fm.bandwidth, 200e3);
                assert_eq!(fm.squelch_db, -60.0);
                assert_eq!(fm.squelch_hysteresis_db, 3.0);
            }
            crate::processor::SpecificProcessorParameters::Am(_)
            | crate::processor::SpecificProcessorParameters::Adsb(_) => panic!("expected FM"),
        }
    }
}
