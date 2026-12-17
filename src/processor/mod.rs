pub mod am;
mod demod;
pub mod fm;
use am::AmProcessorParameters;
use fm::FmProcessorParameters;

use crate::{
    batch::IqFormat,
    document::{ClipDescriptor, ClipId},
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

/// Whether a processor's output is scoped to each clip or spans the timeline.
///
/// This is an immutable property of the processor type, not a user-editable
/// document field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessorScope {
    /// Output is produced independently per clip. Unrelated clip changes do
    /// not invalidate this processor's output for other clips.
    PerClip,
    /// Output spans the timeline. Any timeline edit re-runs the processor over
    /// all data from the oldest edit onward.
    Global,
}

impl ProcessorScope {
    pub fn as_str(self) -> &'static str {
        match self {
            ProcessorScope::PerClip => "per-clip",
            ProcessorScope::Global => "global",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SpecificProcessorParameters {
    Fm(FmProcessorParameters),
    Am(AmProcessorParameters),
}

impl SpecificProcessorParameters {
    /// Scope of this processor type. Immutable per processor type.
    pub fn scope(&self) -> ProcessorScope {
        match self {
            SpecificProcessorParameters::Fm(_) => ProcessorScope::PerClip,
            SpecificProcessorParameters::Am(_) => ProcessorScope::PerClip,
        }
    }

    pub fn create_instance(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        match self {
            SpecificProcessorParameters::Fm(p) => p.create_processor(device, queue, group),
            SpecificProcessorParameters::Am(p) => p.create_processor(device, queue, group),
        }
    }

    /// Draw the per-type setup controls, returning whether any value changed.
    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        match self {
            SpecificProcessorParameters::Fm(p) => p.draw_setup(ui),
            SpecificProcessorParameters::Am(p) => p.draw_setup(ui),
        }
    }

    /// Get a list of available processor types
    pub fn available_types() -> Vec<(&'static str, fn() -> Self)> {
        vec![
            ("FM Demodulator", || {
                SpecificProcessorParameters::Fm(FmProcessorParameters::default())
            }),
            ("AM Demodulator", || {
                SpecificProcessorParameters::Am(AmProcessorParameters::default())
            }),
        ]
    }

    /// Get the display name for this processor type
    pub fn type_name(&self) -> &'static str {
        match self {
            SpecificProcessorParameters::Fm(_) => "FM Demodulator",
            SpecificProcessorParameters::Am(_) => "AM Demodulator",
        }
    }

    /// Stable shorthand used by the system-wide channel plan file.
    pub fn type_key(&self) -> &'static str {
        match self {
            SpecificProcessorParameters::Fm(_) => "fm",
            SpecificProcessorParameters::Am(_) => "am",
        }
    }

    /// Construct default parameters for a stable channel-plan type key.
    pub fn from_type_key(key: &str) -> Option<Self> {
        match key {
            "fm" => Some(SpecificProcessorParameters::Fm(
                FmProcessorParameters::default(),
            )),
            "am" => Some(SpecificProcessorParameters::Am(
                AmProcessorParameters::default(),
            )),
            _ => None,
        }
    }

    /// Apply a channel plan's frequency, bandwidth, and type-specific settings.
    ///
    /// The processor type validates the settings object; invalid presets are
    /// rejected so the channel-plan loader can skip them.
    pub fn apply_channel_preset(
        &mut self,
        frequency: f64,
        bandwidth: f64,
        settings: &serde_json::Value,
    ) -> Result<(), String> {
        match self {
            SpecificProcessorParameters::Fm(p) => {
                p.apply_channel_preset(frequency, bandwidth, settings)
            }
            SpecificProcessorParameters::Am(p) => {
                p.apply_channel_preset(frequency, bandwidth, settings)
            }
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
            SpecificProcessorParameters::Am(p) => {
                let half_bandwidth = 0.5 * p.bandwidth;
                (p.frequency - half_bandwidth, p.frequency + half_bandwidth)
            }
        }
    }

    /// The target band's center frequency and total bandwidth, in Hz.
    ///
    /// Canvas band editing reads and writes the same two fields as the
    /// sidebar's numeric setup controls.
    pub fn band_center_bandwidth(&self) -> (f64, f64) {
        match self {
            SpecificProcessorParameters::Fm(p) => (p.frequency, p.bandwidth),
            SpecificProcessorParameters::Am(p) => (p.frequency, p.bandwidth),
        }
    }

    /// Replace the target band's center frequency and total bandwidth.
    ///
    /// Callers validate/clamp before committing; see the canvas band-drag
    /// preview helpers.
    pub fn set_band_center_bandwidth(&mut self, frequency: f64, bandwidth: f64) {
        match self {
            SpecificProcessorParameters::Fm(p) => {
                p.frequency = frequency;
                p.bandwidth = bandwidth;
            }
            SpecificProcessorParameters::Am(p) => {
                p.frequency = frequency;
                p.bandwidth = bandwidth;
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
    /// the processor on every clip; `Some(clip_id)` restricts it to that clip.
    /// A clip outside the target band is valid: the processor zero-pads the
    /// missing FFT bins instead of skipping the clip.
    #[serde(default)]
    pub associated_clip: Option<ClipId>,
    /// Optional document time at which this processor's range begins. Samples
    /// before this time are skipped.
    #[serde(default)]
    pub start_time: Option<f64>,
    /// Optional document time at which this processor's range ends. Samples
    /// at or after this time are skipped.
    #[serde(default)]
    pub end_time: Option<f64>,
}

impl ProcessorParameters {
    /// Whether a change from `self` to `other` invalidates this processor's
    /// accumulated state or output. Name and start-time edits are excluded.
    pub fn invalidates_processing_state(&self, other: &Self) -> bool {
        self.enabled != other.enabled
            || self.associated_clip != other.associated_clip
            || self.specific_parameters != other.specific_parameters
    }

    /// Whether this processor should receive events for `clip_id`.
    ///
    /// An association narrows the candidate set; processors run on every
    /// associated clip regardless of whether its range covers the target band.
    pub fn processes_clip(&self, clip_id: ClipId) -> bool {
        self.associated_clip
            .map_or(true, |associated| associated == clip_id)
    }
}

/// One uploaded GPU input batch shared by the clip's processor channels.
///
/// The samples are already in `buffer` at offset zero. A processor reads only
/// the whole FFT chunks that fit in `samples`; bytes past the last complete
/// chunk remain in the pipeline's remainder buffer.
pub struct BatchInput<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub format: IqFormat,
    pub samples: u64,
    pub start_time: f64,
    /// Reset the shared front end before this batch (the first batch of a
    /// late-join replay). Subsequent replay and live batches continue its state.
    pub reset_front_end: bool,
}

pub trait Processor: Send {
    fn reset(&mut self);
    /// Drop state and accumulated output for one clip so it can restart.
    fn reset_clip(&mut self, clip_id: ClipId);
    fn start_clip(&mut self, clip_id: ClipId, descriptor: &ClipDescriptor);

    /// Register this processor's channel as a participant in `batch`.
    ///
    /// The processor stream uploads each batch to its input buffer once,
    /// calls `begin_batch` for every participating processor, then calls
    /// `flush_clip` to submit the shared STFT and all channels together.
    fn begin_batch(&mut self, clip_id: ClipId, batch: &BatchInput<'_>);

    /// Submit and read back the pending clip batch for this processor.
    fn flush_clip(&mut self, clip_id: ClipId);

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

    /// Called when the processor instance backing this UI is replaced, for
    /// example after a parameter edit recreates its DSP pipelines and history.
    /// Implementations can keep view state while dropping history-specific
    /// references.
    fn on_processor_replaced(&mut self) {}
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
            start_time: None,
            end_time: None,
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
    fn association_coverage_does_not_gate_processing() {
        let parameters = parameters(Some(1));
        // The target band of the default FM parameters is 100 MHz +/- 100 kHz.
        // A clip whose range does not cover it is still processed; the clip
        // zero-pads the bins outside its range.
        assert!(parameters.processes_clip(1));
        assert_eq!(
            parameters.specific_parameters.target_frequency_band(),
            (99.9e6, 100.1e6)
        );
    }
    #[test]
    fn processor_scopes_are_per_clip_and_immutable() {
        let fm = SpecificProcessorParameters::Fm(FmProcessorParameters::default());
        let am = SpecificProcessorParameters::Am(AmProcessorParameters::default());
        assert_eq!(fm.scope(), ProcessorScope::PerClip);
        assert_eq!(am.scope(), ProcessorScope::PerClip);
        assert_eq!(fm.type_key(), "fm");
        assert_eq!(am.type_key(), "am");
    }
    #[test]
    fn processing_invalidation_ignores_name_and_start_time() {
        let mut before = parameters(None);
        let mut after = before.clone();
        after.name = "Renamed".into();
        after.start_time = Some(4.0);
        after.end_time = Some(8.0);
        assert!(!before.invalidates_processing_state(&after));
        after.enabled = false;
        assert!(before.invalidates_processing_state(&after));
        after.enabled = true;
        after.associated_clip = Some(2);
        assert!(before.invalidates_processing_state(&after));
        after.associated_clip = None;
        after
            .specific_parameters
            .set_band_center_bandwidth(1.0e6, 100.0e3);
        assert!(before.invalidates_processing_state(&after));
        before.enabled = true;
        assert!(before.invalidates_processing_state(&after));
    }
}
