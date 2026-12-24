//! ADS-B receiver processor parameters and entry points.

use std::sync::mpsc::{Receiver, Sender, channel};

use serde::{Deserialize, Serialize};

use crate::processor::{Processor, ProcessorHistory};

/// Fixed ADS-B receiver bandwidth, in Hz.
pub const ADSB_BANDWIDTH_HZ: f64 = 2_000_000.0;
/// Default ADS-B receiver center frequency, in Hz.
pub const ADSB_DEFAULT_FREQUENCY_HZ: f64 = 1_090_000_000.0;
/// Default frequency-domain upsampling factor.
pub const ADSB_DEFAULT_UPSAMPLING_FACTOR: u32 = 8;
/// Default preamble correlation threshold.
pub const ADSB_DEFAULT_THRESHOLD: f32 = 1.0;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AdsbProcessorParameters {
    /// Target center frequency, in Hz.
    pub frequency: f64,
    /// Frequency-domain upsampling factor applied before the inverse STFT.
    pub upsampling_factor: u32,
    /// Threshold applied to the normalized preamble correlation.
    pub threshold: f32,
}

impl Default for AdsbProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: ADSB_DEFAULT_FREQUENCY_HZ,
            upsampling_factor: ADSB_DEFAULT_UPSAMPLING_FACTOR,
            threshold: ADSB_DEFAULT_THRESHOLD,
        }
    }
}

impl AdsbProcessorParameters {
    /// The fixed target bandwidth, in Hz.
    pub fn bandwidth(&self) -> f64 {
        ADSB_BANDWIDTH_HZ
    }

    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        let (sender, receiver) = channel();
        let processor = Box::new(AdsbProcessor::new(
            self.clone(),
            sender,
            device,
            queue,
            group,
        ));
        let history = Box::new(AdsbHistory::new(receiver));
        (processor, history)
    }

    #[cfg(feature = "ui")]
    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        use crate::ui::frequency_drag_value;

        let mut changed = false;

        ui.label("Frequency:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.frequency,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Upsampling Factor:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.upsampling_factor)
                    .speed(1)
                    .range(1..=32),
            )
            .changed();

        ui.label("Threshold:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.threshold)
                    .speed(0.01)
                    .range(0.0..=f32::MAX as f64),
            )
            .changed();

        changed
    }

    /// Apply a channel-plan preset to these parameters.
    ///
    /// `settings` is the plan's type-specific object. Missing fields keep the
    /// ADSB defaults; unknown fields are rejected so a typo is reported instead
    /// of silently ignored. ADS-B has a fixed 2 MHz channel bandwidth.
    pub fn apply_channel_preset(
        &mut self,
        frequency: f64,
        bandwidth: f64,
        settings: &serde_json::Value,
    ) -> Result<(), String> {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err("frequency must be finite and non-negative".to_string());
        }
        if !bandwidth.is_finite() || bandwidth <= 0.0 {
            return Err("bandwidth must be finite and positive".to_string());
        }
        if (bandwidth - ADSB_BANDWIDTH_HZ).abs() > 1e-6 {
            return Err("ADSB bandwidth is fixed at 2 MHz".to_string());
        }

        let settings: AdsbChannelPresetSettings = if settings.is_null() {
            AdsbChannelPresetSettings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|error| format!("invalid ADSB channel settings: {error}"))?
        };
        if !(1..=32).contains(&settings.upsampling_factor) {
            return Err("ADSB upsampling_factor must be between 1 and 32".to_string());
        }
        if !settings.threshold.is_finite() || settings.threshold < 0.0 {
            return Err("ADSB threshold must be finite and non-negative".to_string());
        }

        self.frequency = frequency;
        self.upsampling_factor = settings.upsampling_factor;
        self.threshold = settings.threshold;
        Ok(())
    }
}

/// Type-specific `channels.json` settings for the ADSB processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AdsbChannelPresetSettings {
    upsampling_factor: u32,
    threshold: f32,
}

impl Default for AdsbChannelPresetSettings {
    fn default() -> Self {
        let defaults = AdsbProcessorParameters::default();
        Self {
            upsampling_factor: defaults.upsampling_factor,
            threshold: defaults.threshold,
        }
    }
}

/// Placeholder processor body; filled in by the staged ADS-B pipeline.
pub struct AdsbProcessor {
    _parameters: AdsbProcessorParameters,
    _sender: Sender<AdsbMessage>,
    _device: wgpu::Device,
    _queue: wgpu::Queue,
    _group: crate::processor::ProcessorGroup,
}

impl AdsbProcessor {
    fn new(
        parameters: AdsbProcessorParameters,
        sender: Sender<AdsbMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> Self {
        Self {
            _parameters: parameters,
            _sender: sender,
            _device: device.clone(),
            _queue: queue.clone(),
            _group: group,
        }
    }
}

impl Processor for AdsbProcessor {
    fn reset(&mut self) {}

    fn reset_clip(&mut self, _clip_id: crate::document::ClipId) {}

    fn start_clip(
        &mut self,
        _clip_id: crate::document::ClipId,
        _descriptor: &crate::document::ClipDescriptor,
    ) {
    }

    fn begin_batch(
        &mut self,
        _clip_id: crate::document::ClipId,
        _batch: &crate::processor::BatchInput<'_>,
    ) {
    }

    fn flush_clip(&mut self, _clip_id: crate::document::ClipId) {}

    fn end_clip(&mut self, _clip_id: crate::document::ClipId) {}
}

enum AdsbMessage {}

pub struct AdsbHistory {
    _receiver: Receiver<AdsbMessage>,
}

impl AdsbHistory {
    fn new(receiver: Receiver<AdsbMessage>) -> Self {
        Self {
            _receiver: receiver,
        }
    }
}

impl ProcessorHistory for AdsbHistory {
    fn update(&mut self) {}

    fn expire(&mut self, _retain_time: f64) {}

    #[cfg(feature = "ui")]
    fn new_ui(&self) -> Box<dyn crate::processor::ProcessorUi> {
        Box::new(AdsbUi)
    }

    fn name(&self) -> &str {
        "ADSB Receiver"
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(feature = "ui")]
struct AdsbUi;

#[cfg(feature = "ui")]
impl crate::processor::ProcessorUi for AdsbUi {
    fn draw_clip(
        &mut self,
        _history: &mut Box<dyn ProcessorHistory>,
        _ui: &mut egui::Ui,
        _figure_painter: &egui::Painter,
        _figure_rect: egui::Rect,
        _viewport: &crate::viewport::Viewport,
        _dt: f64,
        _clip_id: crate::document::ClipId,
        _clip_response: &mut egui::Response,
        _region_menu: &mut dyn FnMut(&mut egui::Ui, Option<f64>),
    ) {
    }

    fn draw(
        &mut self,
        _history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        _id: egui::Id,
        _dt: f64,
    ) {
        ui.label("No ADSB packets received.");
    }
}
