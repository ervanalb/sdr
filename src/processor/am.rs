//! AM demodulator processor parameters and entry points.

use std::sync::mpsc::{Sender, channel};

use serde::{Deserialize, Serialize};

use crate::{
    audio,
    document::{ClipDescriptor, ClipId},
    processor::{
        BatchInput, Processor, ProcessorHistory,
        demod::{
            DEFAULT_SQUELCH_DB, DEFAULT_SQUELCH_HYSTERESIS_DB, DemodChannelParameters,
            DemodHistory, DemodKind, DemodProcessor, DemodulatorSpec, GainParameters,
        },
    },
    ui::{duration_drag_value, frequency_drag_value},
    ui_glyphs,
};

pub use super::demod::{
    DemodHistory as AmHistory, DemodMessage as AmMessage, DemodTransmission as AmTransmission,
    DemodTransmissionChunk as AmTransmissionChunk, DemodUi as AmUi,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AmProcessorParameters {
    pub frequency: f64,
    pub bandwidth: f64,
    /// Time constant for automatic gain increases, in seconds.
    pub gain_up_time_constant: f64,
    /// Time constant for automatic gain decreases, in seconds.
    pub gain_down_time_constant: f64,
    /// Time constant for DC tracking, in seconds.
    pub dc_time_constant: f64,
    /// Target peak audio amplitude, in the range `(0, 1]`.
    pub target_max_amplitude: f64,
}

impl Default for AmProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: 100.0e6,
            bandwidth: 200e3,
            gain_up_time_constant: 0.1,
            gain_down_time_constant: 0.01,
            dc_time_constant: 0.5,
            target_max_amplitude: 0.8,
        }
    }
}

impl AmProcessorParameters {
    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        let (sender, receiver) = channel();
        let processor = AmProcessor::new(self, sender, device, queue, group);
        let history = DemodHistory::new(DemodKind::Am, self.frequency, self.bandwidth, receiver);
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

        ui.label(format!("AGC {}:", ui_glyphs::TAU_UP));
        changed |= ui
            .add(duration_drag_value(
                &mut self.gain_up_time_constant,
                1e-4..=10.0,
                None,
            ))
            .changed();

        ui.label(format!("AGC {}:", ui_glyphs::TAU_DOWN));
        changed |= ui
            .add(duration_drag_value(
                &mut self.gain_down_time_constant,
                1e-4..=10.0,
                None,
            ))
            .changed();

        ui.label(format!("DC block {}:", ui_glyphs::TAU));
        changed |= ui
            .add(duration_drag_value(
                &mut self.dc_time_constant,
                1e-4..=10.0,
                None,
            ))
            .changed();

        ui.label("Target Max Amplitude:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.target_max_amplitude)
                    .speed(0.01)
                    .range(1e-6..=1.0)
                    .max_decimals(3),
            )
            .changed();

        changed
    }

    /// Apply a channel-plan preset to these parameters.
    ///
    /// `settings` is the plan's type-specific object. Missing fields keep the
    /// AM defaults; unknown fields are rejected so a typo is reported instead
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

        let settings: AmChannelPresetSettings = if settings.is_null() {
            AmChannelPresetSettings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|error| format!("invalid AM channel settings: {error}"))?
        };
        if !validate_time_constant(settings.gain_up_time_constant)
            || !validate_time_constant(settings.gain_down_time_constant)
            || !validate_time_constant(settings.dc_time_constant)
        {
            return Err(
                "AM time constants must be finite, positive, and within f32 sample range"
                    .to_string(),
            );
        }
        if !validate_target_amplitude(settings.target_max_amplitude) {
            return Err("AM target max amplitude must be finite and in (0, 1]".to_string());
        }

        self.frequency = frequency;
        self.bandwidth = bandwidth;
        self.gain_up_time_constant = settings.gain_up_time_constant;
        self.gain_down_time_constant = settings.gain_down_time_constant;
        self.dc_time_constant = settings.dc_time_constant;
        self.target_max_amplitude = settings.target_max_amplitude;
        Ok(())
    }

    fn channel_parameters(&self) -> DemodChannelParameters {
        let samples = |seconds: f64| (seconds * audio::SAMPLE_RATE) as f32;
        DemodChannelParameters {
            frequency: self.frequency,
            bandwidth: self.bandwidth,
            squelch_db: DEFAULT_SQUELCH_DB,
            squelch_hysteresis_db: DEFAULT_SQUELCH_HYSTERESIS_DB,
            demodulator: DemodulatorSpec::Am,
            gain: Some(GainParameters {
                gain_up_time_constant: samples(self.gain_up_time_constant),
                gain_down_time_constant: samples(self.gain_down_time_constant),
                dc_time_constant: samples(self.dc_time_constant),
                target_max_amplitude: self.target_max_amplitude as f32,
            }),
        }
    }
}

fn validate_time_constant(seconds: f64) -> bool {
    seconds.is_finite() && seconds > 0.0 && seconds * audio::SAMPLE_RATE <= f32::MAX as f64
}

fn validate_target_amplitude(amplitude: f64) -> bool {
    amplitude.is_finite() && amplitude > 0.0 && amplitude <= 1.0
}

/// Type-specific `channels.json` settings for the AM processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AmChannelPresetSettings {
    gain_up_time_constant: f64,
    gain_down_time_constant: f64,
    dc_time_constant: f64,
    target_max_amplitude: f64,
}

impl Default for AmChannelPresetSettings {
    fn default() -> Self {
        let defaults = AmProcessorParameters::default();
        Self {
            gain_up_time_constant: defaults.gain_up_time_constant,
            gain_down_time_constant: defaults.gain_down_time_constant,
            dc_time_constant: defaults.dc_time_constant,
            target_max_amplitude: defaults.target_max_amplitude,
        }
    }
}

/// AM processor driving the shared demodulation engine.
pub struct AmProcessor {
    inner: DemodProcessor,
}

impl AmProcessor {
    pub fn new(
        parameters: &AmProcessorParameters,
        sender: Sender<AmMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> AmProcessor {
        AmProcessor {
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

impl Processor for AmProcessor {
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
