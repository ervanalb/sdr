//! FM demodulator processor parameters and entry points.

use std::sync::mpsc::{Sender, channel};

use serde::{Deserialize, Serialize};

use crate::{
    document::{ClipDescriptor, ClipId},
    processor::{
        BatchInput, Processor, ProcessorHistory,
        demod::{
            DEFAULT_SQUELCH_DB, DEFAULT_SQUELCH_HYSTERESIS_DB, DemodChannelParameters,
            DemodHistory, DemodKind, DemodProcessor, DemodulatorSpec,
        },
    },
    ui::frequency_drag_value,
};

pub use super::demod::{
    CHANNEL_MARGIN, DemodHistory as FmHistory, DemodMessage as FmMessage,
    DemodTransmission as FmTransmission, DemodTransmissionChunk as FmTransmissionChunk,
    DemodUi as FmUi, processing_batch_target_ms, set_processing_batch_target_ms,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FmProcessorParameters {
    pub frequency: f64,
    pub bandwidth: f64,
    pub squelch_db: f64,
    pub squelch_hysteresis_db: f64,
}

impl Default for FmProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: 100.0e6,
            bandwidth: 200e3,
            squelch_db: DEFAULT_SQUELCH_DB,
            squelch_hysteresis_db: DEFAULT_SQUELCH_HYSTERESIS_DB,
        }
    }
}

impl FmProcessorParameters {
    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        let (sender, receiver) = channel();
        let processor = FmProcessor::new(self, sender, device, queue, group);
        let history = DemodHistory::new(DemodKind::Fm, self.frequency, self.bandwidth, receiver);
        (Box::new(processor), Box::new(history))
    }

    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        ui.label("Frequency:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.frequency,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Bandwidth:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.bandwidth,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Squelch (dB):");
        changed |= ui
            .add(egui::DragValue::new(&mut self.squelch_db).suffix(" dB"))
            .changed();

        ui.label("Squelch Hysteresis (dB):");
        changed |= ui
            .add(egui::DragValue::new(&mut self.squelch_hysteresis_db).suffix(" dB"))
            .changed();

        changed
    }

    /// Apply a channel-plan preset to these parameters.
    ///
    /// `settings` is the plan's type-specific object. Missing fields keep the
    /// FM defaults; unknown fields are rejected so a typo is reported instead
    /// of silently ignored.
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

        let settings: FmChannelPresetSettings = if settings.is_null() {
            FmChannelPresetSettings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|error| format!("invalid FM channel settings: {error}"))?
        };
        if !settings.squelch_db.is_finite() || !settings.squelch_hysteresis_db.is_finite() {
            return Err("FM squelch settings must be finite".to_string());
        }

        self.frequency = frequency;
        self.bandwidth = bandwidth;
        self.squelch_db = settings.squelch_db;
        self.squelch_hysteresis_db = settings.squelch_hysteresis_db;
        Ok(())
    }

    fn channel_parameters(&self) -> DemodChannelParameters {
        DemodChannelParameters {
            frequency: self.frequency,
            bandwidth: self.bandwidth,
            squelch_db: self.squelch_db,
            squelch_hysteresis_db: self.squelch_hysteresis_db,
            demodulator: DemodulatorSpec::Fm {
                omega_max: std::f32::consts::PI,
            },
            gain: None,
        }
    }
}

/// Type-specific `channels.json` settings for the FM processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FmChannelPresetSettings {
    squelch_db: f64,
    squelch_hysteresis_db: f64,
}

impl Default for FmChannelPresetSettings {
    fn default() -> Self {
        let defaults = FmProcessorParameters::default();
        Self {
            squelch_db: defaults.squelch_db,
            squelch_hysteresis_db: defaults.squelch_hysteresis_db,
        }
    }
}

/// FM processor driving the shared demodulation engine.
pub struct FmProcessor {
    inner: DemodProcessor,
}

impl FmProcessor {
    pub fn new(
        parameters: &FmProcessorParameters,
        sender: Sender<FmMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> FmProcessor {
        FmProcessor {
            inner: DemodProcessor::new(
                &parameters.channel_parameters(),
                sender,
                device,
                queue,
                group,
            ),
        }
    }
}

impl Processor for FmProcessor {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn reset_clip(&mut self, clip_id: ClipId) {
        self.inner.reset_clip(clip_id);
    }

    fn start_clip(&mut self, clip_id: ClipId, descriptor: &ClipDescriptor) {
        self.inner.start_clip(clip_id, descriptor);
    }

    fn begin_batch(&mut self, clip_id: ClipId, batch: &BatchInput<'_>) {
        self.inner.begin_batch(clip_id, batch);
    }

    fn flush_clip(&mut self, clip_id: ClipId) {
        self.inner.flush_clip(clip_id);
    }

    fn end_clip(&mut self, clip_id: ClipId) {
        self.inner.end_clip(clip_id);
    }
}
