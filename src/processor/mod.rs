pub mod adsb;
pub(crate) mod adsb_decode;
pub mod am;
mod clip_chain;
mod demod;
pub mod fm;
pub use crate::document::ProcessorId;
use adsb::AdsbProcessorParameters;
use am::AmProcessorParameters;
use fm::FmProcessorParameters;

#[cfg(feature = "ui")]
use crate::viewport::Viewport;
use crate::{
    batch::IqFormat,
    document::{ClipDescriptor, ClipDirection, ClipId},
    format::format_freq_compact,
};
use serde::{Deserialize, Serialize};
use std::{
    any::Any,
    collections::BTreeSet,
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

macro_rules! define_processor_types {
    ($(
        $variant:ident($parameters:ty) => ($name:literal, $key:literal),
    )+) => {
        /// Identifies one processor type for shared metadata and history.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum ProcessorKind {
            $( $variant, )+
        }

        impl ProcessorKind {
            const ALL: &'static [Self] = &[ $( Self::$variant, )+ ];

            fn metadata(self) -> (&'static str, &'static str) {
                match self {
                    $( Self::$variant => ($name, $key), )+
                }
            }

            fn construct(self) -> fn() -> SpecificProcessorParameters {
                match self {
                    $( Self::$variant => {
                        || SpecificProcessorParameters::$variant(<$parameters>::default())
                    } )+
                }
            }

            pub(crate) fn type_name(self) -> &'static str {
                self.metadata().0
            }

            /// Stable channel-plan key and export filename prefix.
            pub(crate) fn file_prefix(self) -> &'static str {
                self.metadata().1
            }
        }

        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        pub enum SpecificProcessorParameters {
            $( $variant($parameters), )+
        }

        impl SpecificProcessorParameters {
            fn kind(&self) -> ProcessorKind {
                match self {
                    $( Self::$variant(_) => ProcessorKind::$variant, )+
                }
            }

            /// Get a list of available processor types
            pub fn available_types() -> Vec<(&'static str, fn() -> Self)> {
                ProcessorKind::ALL
                    .iter()
                    .map(|&kind| (kind.type_name(), kind.construct()))
                    .collect()
            }

            /// Get the display name for this processor type
            pub fn type_name(&self) -> &'static str {
                self.kind().type_name()
            }

            /// Short type label used in generated processor titles.
            pub fn short_type_name(&self) -> String {
                self.kind().metadata().1.to_ascii_uppercase()
            }

            /// Stable shorthand used by the system-wide channel plan file.
            pub fn type_key(&self) -> &'static str {
                self.kind().metadata().1
            }

            /// Construct default parameters for a stable channel-plan type key.
            pub fn from_type_key(key: &str) -> Option<Self> {
                ProcessorKind::ALL
                    .iter()
                    .copied()
                    .find(|kind| kind.metadata().1 == key)
                    .map(|kind| (kind.construct())())
            }

            /// Construct default parameters from a display name or stable type
            /// key, matching ASCII case-insensitively.
            pub fn from_name_or_key(value: &str) -> Option<Self> {
                ProcessorKind::ALL
                    .iter()
                    .copied()
                    .find(|kind| {
                        let (name, key) = kind.metadata();
                        name.eq_ignore_ascii_case(value) || key.eq_ignore_ascii_case(value)
                    })
                    .map(|kind| (kind.construct())())
            }
        }
    };
}

define_processor_types! {
    Fm(FmProcessorParameters) => ("FM Demodulator", "fm"),
    Am(AmProcessorParameters) => ("AM Demodulator", "am"),
    Adsb(AdsbProcessorParameters) => ("ADSB Receiver", "adsb"),
}

impl SpecificProcessorParameters {
    /// Construct an engine-owned processor instance. Processor creation is
    /// deferred to the processor engine thread.
    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: ProcessorGroup,
        target_bin_width_hz: f64,
    ) -> Box<dyn Processor> {
        match self {
            SpecificProcessorParameters::Fm(p) => {
                p.create_processor(device, queue, group, target_bin_width_hz)
            }
            SpecificProcessorParameters::Am(p) => {
                p.create_processor(device, queue, group, target_bin_width_hz)
            }
            SpecificProcessorParameters::Adsb(p) => {
                p.create_processor(device, queue, group, target_bin_width_hz)
            }
        }
    }

    /// Construct the history owned by central state. History creation needs
    /// no GPU device and runs synchronously with state mutations.
    pub fn create_history(&self) -> Box<dyn ProcessorHistory> {
        match self {
            SpecificProcessorParameters::Fm(p) => p.create_history(),
            SpecificProcessorParameters::Am(p) => p.create_history(),
            SpecificProcessorParameters::Adsb(p) => p.create_history(),
        }
    }

    /// Draw the per-type setup controls, returning whether any value changed.
    #[cfg(feature = "ui")]
    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        match self {
            SpecificProcessorParameters::Fm(p) => p.draw_setup(ui),
            SpecificProcessorParameters::Am(p) => p.draw_setup(ui),
            SpecificProcessorParameters::Adsb(p) => p.draw_setup(ui),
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
            SpecificProcessorParameters::Adsb(p) => {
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
            SpecificProcessorParameters::Adsb(p) => {
                let bandwidth = p.bandwidth();
                let half_bandwidth = 0.5 * bandwidth;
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
            SpecificProcessorParameters::Adsb(p) => (p.frequency, p.bandwidth()),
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
            SpecificProcessorParameters::Adsb(p) => {
                p.frequency = frequency;
                let _ = bandwidth;
            }
        }
    }
}

/// Inline document processor entry: parameters plus runtime versions.
///
/// The entry dereferences to [`ProcessorParameters`] for read-only access;
/// state mutation methods bump the corresponding version explicitly.
#[derive(Clone, Debug)]
pub struct ProcessorEntry {
    pub parameters: ProcessorParameters,
    /// Bumps whenever a change requires the engine to rebuild the processor
    /// instance or invalidate its accumulated processing state.
    pub processing_version: u64,
    /// Bumps for display-only changes (currently the processor name).
    pub display_version: u64,
}

impl ProcessorEntry {
    pub fn new(parameters: ProcessorParameters) -> Self {
        ProcessorEntry {
            parameters,
            processing_version: 0,
            display_version: 0,
        }
    }

    /// Bump the processing version so engines rebuild the processor instance
    /// and invalidate accumulated state even though the parameters are
    /// unchanged.
    pub fn bump_processing_version(&mut self) {
        self.processing_version = self.processing_version.wrapping_add(1);
    }

    /// Replace parameters, bumping processing or display versions as needed.
    pub fn set_parameters(&mut self, parameters: ProcessorParameters) -> bool {
        if self.parameters == parameters {
            return false;
        }
        let processing_changed = self.parameters.enabled != parameters.enabled
            || self.parameters.associated_clip != parameters.associated_clip
            || self.parameters.start_time != parameters.start_time
            || self.parameters.end_time != parameters.end_time
            || self.parameters.specific_parameters != parameters.specific_parameters;
        let display_changed = self.parameters.name != parameters.name;
        if processing_changed {
            self.processing_version = self.processing_version.wrapping_add(1);
        }
        if display_changed {
            self.display_version = self.display_version.wrapping_add(1);
        }
        self.parameters = parameters;
        processing_changed || display_changed
    }
}

impl std::ops::Deref for ProcessorEntry {
    type Target = ProcessorParameters;

    fn deref(&self) -> &Self::Target {
        &self.parameters
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProcessorParameters {
    pub name: String,
    pub enabled: bool,
    pub specific_parameters: SpecificProcessorParameters,
    /// Optional document-scoped clip this processor is bound to. `None` runs
    /// the processor on every clip whose frequency range contains the
    /// processor's center frequency; `Some(clip_id)` restricts it to that clip
    /// as well.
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
    /// Title generated from the processor type and center frequency.
    pub fn generated_title(&self) -> String {
        let (frequency, _) = self.specific_parameters.band_center_bandwidth();
        format!(
            "{} - {}",
            self.specific_parameters.short_type_name(),
            format_freq_compact(frequency)
        )
    }

    /// Title shown in the UI: the explicit name when set, otherwise a title
    /// generated from the current parameters.
    pub fn display_title(&self) -> String {
        if self.name.trim().is_empty() {
            self.generated_title()
        } else {
            self.name.clone()
        }
    }

    /// Whether a change from `self` to `other` changes the processor's
    /// signal-processing parameters. Name and start/end time bound edits are
    /// excluded.
    pub fn invalidates_processing_state(&self, other: &Self) -> bool {
        self.enabled != other.enabled
            || self.associated_clip != other.associated_clip
            || self.specific_parameters != other.specific_parameters
    }

    /// Whether this processor should receive events for `clip_id`.
    ///
    /// The clip must be a receive clip in the processor's association, and its
    /// frequency range must contain the processor's center frequency.
    pub fn processes_clip(&self, clip_id: ClipId, clip: &ClipDescriptor) -> bool {
        if clip.direction != ClipDirection::Receive {
            return false;
        }
        let association_matches = self
            .associated_clip
            .map_or(true, |associated| associated == clip_id);
        if !association_matches {
            return false;
        }
        let center_frequency = self.specific_parameters.band_center_bandwidth().0;
        center_in_clip(center_frequency, clip)
    }
}

/// Whether `clip`'s frequency span contains `frequency`.
pub(crate) fn center_in_clip(center_frequency: f64, clip: &ClipDescriptor) -> bool {
    let min = clip.freq_min();
    let max = clip.freq_max();
    center_frequency.is_finite()
        && min.is_finite()
        && max.is_finite()
        && center_frequency >= min
        && center_frequency <= max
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

/// Type-erased output produced by a processor during one work item.
///
/// The engine collects outputs outside the state lock and publishes them into
/// the matching history only after validating the work item against the
/// current document.
pub struct ProcessorOutput(Box<dyn Any + Send>);

impl ProcessorOutput {
    pub fn new<T: Send + 'static>(payload: T) -> Self {
        ProcessorOutput(Box::new(payload))
    }

    pub fn downcast<T: Send + 'static>(self) -> Result<T, Self> {
        match self.0.downcast::<T>() {
            Ok(value) => Ok(*value),
            Err(any) => Err(ProcessorOutput(any)),
        }
    }
}

impl std::fmt::Debug for ProcessorOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProcessorOutput")
    }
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

    /// Drain outputs produced since the previous call.
    fn take_outputs(&mut self) -> Vec<ProcessorOutput> {
        Vec::new()
    }
}

pub trait ProcessorHistory: Send {
    /// Compatibility hook; channel-backed processors publish through
    /// [`apply_output`](Self::apply_output) instead.
    fn update(&mut self) {}

    /// Apply one processor output message to this history.
    fn apply_output(&mut self, output: ProcessorOutput);

    /// Clear all accumulated history (processor removed or replacement).
    fn clear(&mut self);

    /// Clear history belonging to one clip.
    fn clear_clip(&mut self, clip_id: ClipId);

    /// Remove accumulated output older than `retain_time`, a document time
    /// in seconds.
    fn expire(&mut self, retain_time: f64);

    /// Expire history belonging to currently recording clips only.
    fn expire_recording_clips(&mut self, retain_time: f64, active_clips: &BTreeSet<ClipId>) {
        let _ = active_clips;
        self.expire(retain_time);
    }

    /// Create a new UI instance for this processor type
    #[cfg(feature = "ui")]
    fn new_ui(&self) -> Box<dyn ProcessorUi>;

    /// Get a human-readable name for this processor type
    fn name(&self) -> &str;

    /// Downcast this trait object to Any for type-specific operations
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// File export requested by a processor UI while drawing its history. The
/// bytes are built under the state lock; the file dialog and write happen
/// after the lock is released.
#[cfg(feature = "ui")]
#[derive(Debug, Clone)]
pub struct ProcessorExportRequest {
    pub file_name: String,
    pub filter_label: String,
    pub extension: String,
    pub bytes: Vec<u8>,
}

#[cfg(feature = "ui")]
pub trait ProcessorUi {
    /// Draw UI for a given clip onto the canvas. `region_menu` renders the
    /// standard processor-region context menu items for the current processor
    /// band and clip.
    #[allow(clippy::too_many_arguments)]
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
        region_menu: &mut dyn FnMut(&mut egui::Ui, Option<f64>),
    );

    /// Add this processor's export actions to an open region context menu.
    #[allow(unused_variables)]
    fn draw_export_menu_items(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        clip_id: ClipId,
        time: Option<f64>,
    ) {
    }

    /// Draw the sidebar UI for this processor (e.g., inspector panels, controls)
    fn draw(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        id: egui::Id,
        dt: f64,
    );

    /// Select a processor output message by packet reference, returning
    /// whether the message exists in this history and was selected.
    #[allow(unused_variables)]
    fn select_packet(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        clip_id: ClipId,
        packet_id: usize,
    ) -> bool {
        false
    }

    /// Called when the processor instance backing this UI is replaced, for
    /// example after a parameter edit recreates its DSP pipelines and history.
    /// Implementations can keep view state while dropping history-specific
    /// references.
    fn on_processor_replaced(&mut self) {}

    /// Take a file export requested during the most recent draw. The caller
    /// performs the file dialog and write after releasing the state lock.
    fn take_export_request(&mut self) -> Option<ProcessorExportRequest> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunked_deque::ChunkedDeque;
    use crate::document::ClipData;

    fn empty_clip(frequency: f64, sample_rate: f64) -> ClipData {
        ClipData {
            descriptor: ClipDescriptor {
                name: "clip".into(),
                direction: crate::document::ClipDirection::Receive,
                frequency,
                sample_rate,
                reference_time: 0.0,
                chunk_size: 4,
                fft_size: 4,
                averaging_count: 1,
            },
            chunks: ChunkedDeque::new(),
        }
    }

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
        let clip = empty_clip(100e6, 2.4e6);
        let all = parameters(None);
        assert!(all.processes_clip(1, &clip.descriptor));
        assert!(all.processes_clip(2, &clip.descriptor));

        let associated = parameters(Some(2));
        assert!(!associated.processes_clip(1, &clip.descriptor));
        assert!(associated.processes_clip(2, &clip.descriptor));
        assert!(!associated.processes_clip(99, &clip.descriptor));

        let mut transmit = clip;
        transmit.descriptor.direction = ClipDirection::Transmit;
        assert!(!all.processes_clip(1, &transmit.descriptor));
        assert!(!associated.processes_clip(2, &transmit.descriptor));
    }

    #[test]
    fn processes_clip_requires_the_center_inside_the_clip() {
        let parameters = parameters(Some(1));
        let (center_frequency, _) = parameters.specific_parameters.band_center_bandwidth();
        assert!(parameters.processes_clip(1, &empty_clip(center_frequency, 2.4e6).descriptor));
        // The clip's upper edge equals the processor center: inclusive.
        assert!(
            parameters.processes_clip(1, &empty_clip(center_frequency - 1.2e6, 2.4e6).descriptor)
        );
        // The target band overlaps the clip, but the center is outside it.
        assert!(
            !parameters.processes_clip(1, &empty_clip(center_frequency - 1.25e6, 2.4e6).descriptor)
        );
        assert!(!parameters.processes_clip(1, &empty_clip(90e6, 2.4e6).descriptor));
        assert_eq!(
            parameters.specific_parameters.target_frequency_band(),
            (99.9e6, 100.1e6)
        );
    }
    #[test]
    fn processor_type_keys_are_stable() {
        let fm = SpecificProcessorParameters::Fm(FmProcessorParameters::default());
        let am = SpecificProcessorParameters::Am(AmProcessorParameters::default());
        let adsb = SpecificProcessorParameters::Adsb(AdsbProcessorParameters::default());
        assert_eq!(fm.type_key(), "fm");
        assert_eq!(am.type_key(), "am");
        assert_eq!(adsb.type_key(), "adsb");
        assert_eq!(fm.type_name(), "FM Demodulator");
        assert_eq!(am.type_name(), "AM Demodulator");
        assert_eq!(adsb.type_name(), "ADSB Receiver");
        assert_eq!(
            SpecificProcessorParameters::available_types()
                .into_iter()
                .map(|(name, _)| name)
                .collect::<Vec<_>>(),
            vec!["FM Demodulator", "AM Demodulator", "ADSB Receiver"]
        );
        assert_eq!(
            SpecificProcessorParameters::from_type_key("fm"),
            Some(fm.clone())
        );
        assert_eq!(SpecificProcessorParameters::from_type_key("FM"), None);
        assert_eq!(SpecificProcessorParameters::from_type_key("program"), None);
        for (requested, expected) in [
            ("fm", &fm),
            ("FM", &fm),
            ("fm demodulator", &fm),
            ("am", &am),
            ("AM", &am),
            ("AM Demodulator", &am),
        ] {
            assert_eq!(
                SpecificProcessorParameters::from_name_or_key(requested).as_ref(),
                Some(expected),
                "lookup for {requested:?}"
            );
        }
        for requested in ["program", "gamma", "fm-radio", "amx"] {
            assert_eq!(
                SpecificProcessorParameters::from_name_or_key(requested),
                None,
                "lookup for {requested:?}"
            );
        }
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
