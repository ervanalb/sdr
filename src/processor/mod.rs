pub mod fm;
use fm::FmProcessorParameters;

use crate::{
    document::{ClipDescriptor, ClipId},
    hardware::RawIqSamples,
    ui::Viewport,
};
use serde::{Deserialize, Serialize};
use std::{
    any::Any,
    sync::atomic::{AtomicU64, Ordering},
};

/// Identifies one analysis-owned group of processor instances.
///
/// Instances created for the same group share clip-level GPU state (the
/// front-end STFT and the composite submission). The analysis worker assigns
/// one group per processing device; separate devices and documents get
/// distinct groups.
pub type ProcessorGroup = u64;

static NEXT_PROCESSOR_GROUP: AtomicU64 = AtomicU64::new(1);

/// Allocate a fresh processor group.
pub fn new_processor_group() -> ProcessorGroup {
    NEXT_PROCESSOR_GROUP.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SpecificProcessorParameters {
    Fm(FmProcessorParameters),
}

impl SpecificProcessorParameters {
    pub fn create_instance(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        match self {
            SpecificProcessorParameters::Fm(p) => p.create_processor(device, queue, group),
        }
    }

    /// Draw the per-type setup controls, returning whether any value changed.
    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        match self {
            SpecificProcessorParameters::Fm(p) => p.draw_setup(ui),
        }
    }

    /// Get a list of available processor types
    pub fn available_types() -> Vec<(&'static str, fn() -> Self)> {
        vec![("FM Demodulator", || {
            SpecificProcessorParameters::Fm(FmProcessorParameters::default())
        })]
    }

    /// Get the display name for this processor type
    pub fn type_name(&self) -> &'static str {
        match self {
            SpecificProcessorParameters::Fm(_) => "FM Demodulator",
        }
    }

    /// The frequency range this processor wants to process, as
    /// `(minimum, maximum)` in Hz.
    pub fn target_frequency_band(&self) -> (f64, f64) {
        match self {
            SpecificProcessorParameters::Fm(p) => {
                let half_bandwidth = 0.5 * p.bandwidth;
                (p.frequency - half_bandwidth, p.frequency + half_bandwidth)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProcessorParameters {
    pub name: String,
    pub enabled: bool,
    pub specific_parameters: SpecificProcessorParameters,
    /// Optional document-scoped clip this processor is bound to. `None` runs
    /// the processor on every clip whose frequency range contains its target
    /// region; `Some(clip_id)` restricts it to that clip.
    #[serde(default)]
    pub associated_clip: Option<ClipId>,
}

impl ProcessorParameters {
    /// Whether this processor should receive events for `clip_id`.
    ///
    /// An association narrows the candidate set; the processor's own
    /// frequency-containment check still applies when it starts the clip.
    pub fn processes_clip(&self, clip_id: ClipId) -> bool {
        self.associated_clip
            .map_or(true, |associated| associated == clip_id)
    }

    /// Whether the clip covers this processor's target frequency band. Only
    /// meaningful when `associated_clip` names an existing clip. An
    /// out-of-band association is valid but produces no processor output.
    pub fn associated_clip_covers_target(&self, descriptor: &ClipDescriptor) -> bool {
        let (min, max) = self.specific_parameters.target_frequency_band();
        descriptor.freq_min() <= min && max <= descriptor.freq_max()
    }
}

pub trait Processor: Send {
    fn reset(&mut self);
    fn start_clip(&mut self, clip_id: ClipId, descriptor: &ClipDescriptor);
    fn process_chunk(&mut self, clip_id: ClipId, index: isize, data: &RawIqSamples);

    /// Submit and read back any work queued by `process_chunk`.
    ///
    /// The analysis loop calls this when it has caught up with the document.
    /// Implementations that do all their work synchronously can leave the
    /// default empty implementation.
    fn flush(&mut self) {}

    fn end_clip(&mut self, clip_id: ClipId);
}

pub trait ProcessorHistory {
    fn update(&mut self);
    fn expire(&mut self, retain_time: f64);

    /// Create a new UI instance for this processor type
    fn new_ui(&self) -> Box<dyn ProcessorUi>;

    /// Get a human-readable name for this processor type
    fn name(&self) -> &str;

    /// Downcast this trait object to Any for type-specific operations
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

pub trait ProcessorUi {
    /// Draw UI for a given clip onto the canvas
    fn draw_clip(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        dt: f64,
        clip_id: ClipId,
        clip_response: &mut egui::Response,
    );

    /// Draw the sidebar UI for this processor (e.g., inspector panels, controls)
    fn draw(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        id: egui::Id,
        dt: f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parameters(associated_clip: Option<ClipId>) -> ProcessorParameters {
        ProcessorParameters {
            name: "FM Demodulator 1".to_string(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(FmProcessorParameters::default()),
            associated_clip,
        }
    }

    fn descriptor(frequency: f64, sample_rate: f64) -> ClipDescriptor {
        ClipDescriptor {
            name: "Clip".to_string(),
            frequency,
            sample_rate,
            reference_time: 0.0,
            chunk_size: 1024,
            fft_size: 8192,
            averaging_count: 1,
        }
    }

    #[test]
    fn processes_clip_honors_the_association() {
        let all = parameters(None);
        assert!(all.processes_clip(1));
        assert!(all.processes_clip(2));

        let associated = parameters(Some(2));
        assert!(!associated.processes_clip(1));
        assert!(associated.processes_clip(2));
        assert!(!associated.processes_clip(99));
    }

    #[test]
    fn association_coverage_checks_the_target_band() {
        let parameters = parameters(Some(1));
        // 100 MHz clip at 2.4 MSPS covers 98.8-101.2 MHz; the default FM
        // target band (100 MHz +/- 100 kHz) fits.
        assert!(parameters.associated_clip_covers_target(&descriptor(100e6, 2.4e6)));
        // A clip centered at 120 MHz does not cover the target band.
        assert!(!parameters.associated_clip_covers_target(&descriptor(120e6, 2.4e6)));
    }
}
