//! Frontend-agnostic application core.
//!
//! The core owns the authoritative shared state handle, preferences, its
//! frame snapshot, and the tick clock. Frontends (the eframe GUI, the MCP
//! server, and `sdr-cli`) drive it either by calling methods or by sending
//! [`CoreCommand`]s through a [`CoreHandle`].
//!
//! ## Threading model
//!
//! The core is deliberately *synchronous* and owned by a single thread:
//!
//! * the GUI owns the core on the eframe thread and executes queued commands
//!   once per frame;
//! * `sdr-headless` owns the core on its main thread and executes queued
//!   commands in its tick loop;
//! * `sdr-cli` owns the core on its main thread and executes commands from its
//!   ordered argument stream directly.
//!
//! An MCP server runs on its own thread, but it never touches the core
//! directly. It sends `(command, reply)` jobs over a channel and blocks on the
//! reply, so frontend commands stay serialized on the owning thread.
//!
//! Authoritative document, playback, undo, derived-work, history, and meter
//! state lives in `SharedState` (see `core_state`). When a GPU device is
//! available, capture, coordination, and processor/spectrogram engines run on
//! background threads and mutate that state under short locks, driven by
//! hardware queues, timers, and condition-variable change notifications. A
//! core tick synchronizes hardware/control mirrors and refreshes this core's
//! lock-free frame snapshot; it does not time or drive capture, analysis,
//! spectrogram generation, or metering. GPU-less cores used by tests keep the
//! inline source-polling fallback.

use crate::analysis::{Analysis, AnalysisError};
use crate::clip_convert::{ClipEditKind, ClipEditRequest, ConvertPrefill};
use crate::clipboard::{self, ClipClipboard};
use crate::core_state::{CoreState, SharedState, StateEffects, TransportSettings};
use crate::document::{
    ClipData, ClipDirection, ClipId, Document, DocumentId, ProcessorId, RecordingId,
};
use crate::hardware::{
    HardwareDeviceId, HardwareDeviceParams, HardwareDeviceState, HardwareParams,
    HardwareStreamState, IqSampleFormat, SignalSource, StreamDirection, StreamId,
    effective_full_scale, match_saved_device_ids, minimal_device_names,
};
use crate::history::DocumentHistory;
use crate::preferences::{Preferences, PreferencesStore};
use crate::processor::{ProcessorParameters, SpecificProcessorParameters};
use crate::spectrogram_config::{SpectrogramTargets, retained_row_mb_per_s_per_msps};
use crate::state::{DeviceState, State, StateStore};
use crate::viewport::Viewport;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

/// Default length of the continuous-mode loop window in seconds.
pub const LOOP_LENGTH: f64 = crate::preferences::DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS;

/// Tick cadence while recording (matches the 5 ms hardware chunk period).
pub const RECORDING_TICK: Duration = Duration::from_millis(5);
/// Tick cadence when idle. Processor analysis still runs, but no spectrogram
/// computation happens in the core.
pub const IDLE_TICK: Duration = Duration::from_millis(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AppMode {
    Gui,
    Headless,
}

impl AppMode {
    pub fn as_str(self) -> &'static str {
        match self {
            AppMode::Gui => "gui",
            AppMode::Headless => "headless",
        }
    }
}

pub use crate::core_state::{PlaybackAction, PlaybackState};

/// One frame's snapshot of the shared document and derived resources.
///
/// Frontends read this without holding the global state lock. It is refreshed
/// under a brief lock at mutation and tick boundaries. Processor histories are
/// not copied into the snapshot; UI drawing accesses them through
/// [`SharedState::with_history`] under the shared-state lock.
#[derive(Clone, Default)]
pub struct DocumentView {
    pub document: Document,
    pub active_clips: BTreeSet<ClipId>,
    pub spectrogram_targets: SpectrogramTargets,
    pub meter_readings: BTreeMap<StreamId, crate::receive_meter::MeterReading>,
    /// Aircraft derived from ADS-B processor output at the latest refresh.
    pub aircraft: Arc<crate::aircraft::AircraftState>,
    pub document_id: DocumentId,
    /// Whether the core runtime has processing results still to calculate or
    /// feeds processors from clips that may still receive samples.
    pub processing_busy: bool,
    /// Enabled processors with pending results or an unfinished input clip.
    pub busy_processors: BTreeSet<ProcessorId>,
    /// Smoothed core-thread utilization in `0.0..=1.0`.
    pub core_utilization: f64,
}

#[derive(Debug, Clone)]
pub enum PendingLoopAction {
    Play,
    Record,
}

/// Structured error returned by a core command. `code` is stable API for MCP
/// clients; the other fields add context.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum CoreError {
    NotFound {
        kind: String,
        id: String,
    },
    InvalidArgument {
        message: String,
    },
    Hardware {
        message: String,
    },
    Io {
        message: String,
    },
    Unavailable {
        message: String,
    },
    /// A mutating action was refused because a playback/recording action is
    /// active in the GUI. Reads are always allowed.
    Busy {
        message: String,
    },
    /// A document replacement was refused because the active recording could
    /// not be finalized first. The current document and playback state are
    /// left untouched.
    RecordingNotFinalized {
        message: String,
    },
}

impl CoreError {
    pub fn invalid(message: impl Into<String>) -> Self {
        CoreError::InvalidArgument {
            message: message.into(),
        }
    }

    pub fn not_found(kind: &str, id: impl std::fmt::Display) -> Self {
        CoreError::NotFound {
            kind: kind.to_string(),
            id: id.to_string(),
        }
    }
}

/// Commands are the frontend-agnostic mutation/query API. They are small,
/// owned values so they can cross the MCP channel.
#[derive(Debug, Clone)]
pub enum CoreCommand {
    AppStatus,
    AppShutdown,
    HardwareEnumerate,
    HardwareGetState,
    /// Update a device/stream's configurable fields. All values are validated
    /// before any field is changed, so errors leave the previous state intact.
    HardwareConfigure {
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        frequency: Option<f64>,
        sample_rate: Option<f64>,
        bandwidth: Option<f64>,
        gains: Option<BTreeMap<String, f64>>,
        sample_format: Option<IqSampleFormat>,
        full_scale: Option<f64>,
        dc_block: Option<bool>,
        active: Option<bool>,
    },
    /// Activate or deactivate a device, or one of its receive/transmit streams.
    HardwareSetActive {
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        active: bool,
    },
    /// Read the GUI canvas viewport. Center and span fields are present once a
    /// GUI canvas has reported its size; headless has no canvas.
    ViewportGet,
    /// Set the GUI canvas viewport by center and span in document units.
    /// Omitted fields keep their current values. Headless has no canvas.
    ViewportSet {
        center_frequency: Option<f64>,
        frequency_span: Option<f64>,
        center_time: Option<f64>,
        time_span: Option<f64>,
    },
    /// Return the GUI clip selection.
    SelectionGet,
    /// Replace the GUI clip selection.
    SelectionSet {
        clip_ids: Vec<ClipId>,
    },
    /// Apply a canvas box selection rectangle given by document-space corners.
    CanvasBoxSelect {
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
        additive: bool,
    },
    /// Compute the conversion-dialog bounds produced by a within-clip box
    /// drag in document-space corners.
    CanvasClipBoxBounds {
        clip_id: ClipId,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
    },
    /// Apply a within-clip box drag and persist the resulting region for the
    /// clip. The region pre-fills Convert, Zero, and Noise and is drawn and
    /// draggable on the canvas.
    CanvasClipBoxSelect {
        clip_id: ClipId,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
    },
    /// Report the persisted per-clip selection regions.
    ClipRegionGet,
    /// Report the GUI conversion dialog state.
    ConvertDialogGetState,
    /// Report the GUI in-place clip edit dialog state.
    ClipEditDialogGetState,
    /// Report the GUI map panel state, including load status, memory usage,
    /// view, downloaded files, and map download progress.
    MapGetState,
    /// Open or close the pop-out map panel. GUI only.
    MapSetOpen {
        open: bool,
    },
    /// Update the map view center and/or scale; omitted fields keep their
    /// current values. GUI only.
    MapSetView {
        center_lon: Option<f64>,
        center_lat: Option<f64>,
        scale: Option<f64>,
    },
    /// Start downloading the Natural Earth map archives.
    MapDownload,
    /// Render the map for explicit or current bounds and canvas size,
    /// returning PNG metadata plus base64 image data.
    MapRenderPng {
        bounds: Option<[f64; 4]>,
        width: Option<u32>,
        height: Option<u32>,
        output: Option<PathBuf>,
    },
    /// Start playback from the playhead (or `start_time`). Refused while a
    /// transport action is already active.
    PlaybackStart {
        start_time: Option<f64>,
    },
    /// Stop playback/recording with the GUI's stop cleanup. When `token` is
    /// present, the stop only applies if that transport start still owns the
    /// action; otherwise the observed state is returned unchanged.
    PlaybackStop {
        token: Option<u64>,
    },
    /// Move the playhead while stopped.
    PlaybackSeek {
        playhead: f64,
    },
    /// Capture the target chunk positions for a later
    /// [`CoreCommand::AnalysisWaitCheck`] poll.
    AnalysisWaitBegin {
        processor_id: Option<ProcessorId>,
        target_revision: Option<u64>,
    },
    /// Poll whether the worker has processed the captured target and flushed
    /// queued GPU work.
    AnalysisWaitCheck,
    /// Start a recording on the active streams.
    RecordingStart,
    /// Stop the active recording, optionally name the resulting clips, and
    /// optionally save the document. When `recording_id` is present, the stop
    /// only applies to that recording: a different active recording is left
    /// alone, and a recording stopped externally yields its finalized clips.
    RecordingStop {
        name: Option<String>,
        path: Option<PathBuf>,
        recording_id: Option<RecordingId>,
    },
    DocumentNew,
    DocumentOpen {
        path: PathBuf,
    },
    DocumentSave {
        path: PathBuf,
    },
    DocumentGetState,
    DocumentListClips,
    DocumentGetClip {
        clip_id: ClipId,
    },
    DocumentDeleteClips {
        clip_ids: Vec<ClipId>,
    },
    /// Copy clips into the session clipboard without changing the document.
    DocumentCopyClips {
        clip_ids: Vec<ClipId>,
    },
    /// Copy clips into the session clipboard and delete them from the document.
    DocumentCutClips {
        clip_ids: Vec<ClipId>,
    },
    /// Paste the clips currently in the session clipboard. `time` defaults to
    /// the playhead; the earliest copied clip starts at that time.
    DocumentPasteClips {
        time: Option<f64>,
    },
    /// Revert the document to the previous undo snapshot.
    DocumentUndo,
    /// Reapply the document snapshot most recently undone.
    DocumentRedo,
    DocumentSetClipName {
        clip_id: ClipId,
        name: String,
    },
    /// Change a clip's receive/transmit direction.
    DocumentSetClipDirection {
        clip_id: ClipId,
        direction: ClipDirection,
    },
    /// Move one or more clips by the same time and/or frequency delta.
    DocumentMoveClips {
        clip_ids: Vec<ClipId>,
        time_delta: Option<f64>,
        frequency_delta: Option<f64>,
    },
    /// Convert a clip through an STFT with selected time/frequency bounds,
    /// creating a new clip optionally offset in time and optionally deleting
    /// the original.
    DocumentConvertClip {
        clip_id: ClipId,
        time_start: Option<f64>,
        time_end: Option<f64>,
        frequency_low: Option<f64>,
        frequency_high: Option<f64>,
        stft_size: Option<usize>,
        output_format: Option<crate::clip_convert::ConvertOutputFormat>,
        full_scale: Option<f64>,
        keep_original: bool,
        delta_t: Option<f64>,
        /// Detached source snapshot (for example a clipboard region); when
        /// absent the source is looked up in the document by `clip_id`.
        source_clip: Option<ClipData>,
    },
    /// Replace a selected time/frequency region of a clip in place with zeros
    /// or white noise. The clip's descriptor and storage format are unchanged.
    DocumentEditClipRegion {
        clip_id: ClipId,
        kind: ClipEditKind,
        time_start: Option<f64>,
        time_end: Option<f64>,
        frequency_low: Option<f64>,
        frequency_high: Option<f64>,
        stft_size: Option<usize>,
        seed: Option<u64>,
    },
    DocumentGetProcessors,
    DocumentSetProcessor {
        processor_id: Option<ProcessorId>,
        patch: Value,
    },
    PreferencesGet,
    PreferencesSet {
        target_bin_width_hz: Option<f64>,
        averaging_count: Option<usize>,
        processor_target_bin_width_hz: Option<f64>,
        processing_batch_target_ms: Option<f64>,
        continuous_recording_duration_seconds: Option<f64>,
        transmit_buffer_size_ms: Option<f64>,
    },
    /// Render a clip's classic spectrogram to a PNG on the headless GPU.
    SpectrogramRenderPng {
        clip_id: ClipId,
        output: PathBuf,
        time_range: Option<(f64, f64)>,
        frequency_range: Option<(f64, f64)>,
        width: u32,
        height: u32,
        db_range: Option<(f32, f32)>,
    },
}

pub type CoreReply = Result<Value, CoreError>;

/// A typed document edit requested by a GUI widget.
///
/// Applying one intent records a single undo snapshot, performs localized
/// invalidation, and notifies engines when the edit changes processing inputs.
/// A no-op intent changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum DocumentEditIntent {
    AddProcessor {
        parameters: SpecificProcessorParameters,
        start_time: Option<f64>,
        /// Explicit title; `None` generates a title from the parameters.
        name: Option<String>,
    },
    UpdateProcessor {
        processor_id: ProcessorId,
        parameters: ProcessorParameters,
    },
    RemoveProcessor {
        processor_id: ProcessorId,
    },
    SetClipDirection {
        clip_id: ClipId,
        direction: ClipDirection,
    },
    MoveClips {
        clip_ids: Vec<ClipId>,
        time_delta: Option<f64>,
        frequency_delta: Option<f64>,
    },
}

/// Stream configuration fields for one hardware edit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HardwareStreamPatch {
    pub frequency: Option<f64>,
    pub sample_rate: Option<f64>,
    pub bandwidth: Option<f64>,
    pub gains: Option<BTreeMap<String, f64>>,
    pub sample_format: Option<IqSampleFormat>,
    pub full_scale: Option<f64>,
    pub dc_block: Option<bool>,
    pub active: Option<bool>,
}

impl HardwareStreamPatch {
    /// Whether any stream field (as opposed to only `active`) is set.
    pub fn has_stream_fields(&self) -> bool {
        self.frequency.is_some()
            || self.sample_rate.is_some()
            || self.bandwidth.is_some()
            || self.gains.is_some()
            || self.sample_format.is_some()
            || self.full_scale.is_some()
            || self.dc_block.is_some()
    }

    /// Whether the patch requests no change at all.
    pub fn is_empty(&self) -> bool {
        !self.has_stream_fields() && self.active.is_none()
    }
}

/// A typed hardware edit requested by a GUI widget.
#[derive(Clone, Debug, PartialEq)]
pub enum HardwareEditIntent {
    Configure {
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        patch: HardwareStreamPatch,
    },
    SetActive {
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        active: bool,
    },
    Enumerate,
}

/// A captured `processor_wait_until_idle` target. The per-clip end indices are
/// fixed when the wait begins, so continuous live capture adding chunks to an
/// active clip cannot extend the wait forever.
#[derive(Debug, Clone)]
struct AnalysisWait {
    processor_id: Option<ProcessorId>,
    target_revision: u64,
    document_id: DocumentId,
    ends: BTreeMap<ClipId, isize>,
}

/// How long a frontend thread waits for the owner to execute a command.
const CORE_CALL_TIMEOUT: Duration = Duration::from_secs(30);

// Lifecycle of one queued command. The caller and the owner race to transition
// it out of `QUEUED`; only the winner may execute or cancel.
const JOB_QUEUED: u8 = 0;
const JOB_RUNNING: u8 = 1;
const JOB_DONE: u8 = 2;
const JOB_CANCELLED: u8 = 3;

pub struct CoreJob {
    pub command: CoreCommand,
    pub reply: Sender<CoreReply>,
    state: Arc<AtomicU8>,
}

/// A cloneable handle used by frontend threads to submit commands to the
/// single-owner core. The owner calls [`drain_commands`] each tick/frame.
#[derive(Clone)]
pub struct CoreHandle {
    sender: Sender<CoreJob>,
}

impl CoreHandle {
    pub fn new(sender: Sender<CoreJob>) -> Self {
        CoreHandle { sender }
    }

    /// Submit a command and wait for the owner to execute it. The timeout
    /// keeps a stalled/closed frontend from hanging an MCP client.
    ///
    /// A timed-out job is cancelled if the owner has not started it, so a
    /// command reported as "cancelled before execution" definitely did not
    /// mutate state. If the owner had already started, the error says the
    /// outcome is unknown: callers must not blindly retry a mutating command,
    /// because the first attempt may still apply. Re-read state with a query
    /// command (for example `document_get_state`) before deciding to retry.
    pub fn call(&self, command: CoreCommand) -> CoreReply {
        self.call_with_timeout(command, CORE_CALL_TIMEOUT)
    }

    fn call_with_timeout(&self, command: CoreCommand, timeout: Duration) -> CoreReply {
        let (reply, receiver) = mpsc::channel();
        let state = Arc::new(AtomicU8::new(JOB_QUEUED));
        if self
            .sender
            .send(CoreJob {
                command,
                reply,
                state: Arc::clone(&state),
            })
            .is_err()
        {
            return Err(CoreError::Unavailable {
                message: "core command loop is not running".to_string(),
            });
        }
        match receiver.recv_timeout(timeout) {
            Ok(reply) => reply,
            Err(RecvTimeoutError::Timeout) => {
                let seconds = timeout.as_secs_f64();
                match state.compare_exchange(
                    JOB_QUEUED,
                    JOB_CANCELLED,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => Err(CoreError::Unavailable {
                        message: format!(
                            "core did not respond within {seconds:.1} s; \
                             the command was cancelled before execution"
                        ),
                    }),
                    Err(_) => Err(CoreError::Unavailable {
                        message: format!(
                            "core did not respond within {seconds:.1} s; \
                             the command may still execute (outcome unknown)"
                        ),
                    }),
                }
            }
            Err(RecvTimeoutError::Disconnected) => Err(CoreError::Unavailable {
                message: "core dropped the command without replying; outcome unknown".to_string(),
            }),
        }
    }
}

/// Execute every queued command, returning how many were handled. Jobs whose
/// caller has already timed out are skipped instead of being applied later.
pub fn drain_commands(receiver: &Receiver<CoreJob>, core: &mut Core) -> usize {
    let mut handled = 0;
    while let Ok(job) = receiver.try_recv() {
        if job
            .state
            .compare_exchange(JOB_QUEUED, JOB_RUNNING, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            // The caller gave up and cancelled this job before it started.
            continue;
        }
        let reply = core.execute_queued(job.command);
        job.state.store(JOB_DONE, Ordering::SeqCst);
        let _ = job.reply.send(reply);
        handled += 1;
    }
    handled
}

pub struct Core {
    pub mode: AppMode,
    pub source: Option<Box<dyn SignalSource>>,
    pub hardware_params: HardwareParams,
    /// Authoritative shared state, centralized behind one mutex.
    pub shared: Arc<SharedState>,
    /// Brief-lock snapshot of the document and derived resources for the
    /// current frame/command. Never mutated directly by `Core` operations.
    pub document: DocumentView,
    pub document_id: DocumentId,
    /// `None` for GPU-less tests; the real GUI and headless runners always
    /// provide an `Analysis`.
    pub analysis: Option<Analysis>,
    /// Mirrors of shared playback state refreshed at each tick/mutation.
    pub playback_state: Option<PlaybackState>,
    pub loop_enabled: bool,
    pub playhead: f64,
    /// GUI canvas transform. It is document-independent and persists across
    /// document replacement.
    pub viewport: Viewport,
    viewport_canvas_size: Option<(f32, f32)>,
    pending_viewport_frequency: Option<(f64, f64)>,
    viewport_frequency_locked: bool,
    pub preferences: Preferences,
    pub preferences_store: Option<PreferencesStore>,
    pub state: State,
    pub state_store: Option<StateStore>,
    pub prev_time: DateTime<Utc>,
    pub selected_clips: BTreeSet<ClipId>,
    pub selection_revision: u64,
    pub clip_regions: BTreeMap<ClipId, ConvertPrefill>,
    pub convert_dialog_state: Value,
    pub clip_edit_dialog_state: Value,
    /// GUI pop-out map panel state and shared map-data download progress.
    pub map: crate::map::MapState,
    pub shutdown_requested: bool,
    pub last_hardware_error: Option<String>,
    pub last_analysis_error: Option<AnalysisError>,
    pub last_active_streams: Vec<(
        usize,
        std::sync::Arc<crate::hardware::ReceiveStreamDescriptor>,
    )>,
    hardware_revision: u64,
    last_sent_hardware_params: Option<HardwareParams>,
    pub max_storage_buffer_binding_size: u64,
    analysis_wait: Option<AnalysisWait>,
    transport_token: u64,
    agent_transport: bool,
    last_stopped_recording: Option<(RecordingId, Vec<ClipId>)>,
    /// Brief-lock snapshot of the shared undo/redo stack for UI display.
    pub history: DocumentHistory,
    pub clipboard: ClipClipboard,
}

/// Apply saved user settings for a radio the source has just reported. Live
/// stream fields (ranges, native format details, available formats) are kept
/// while saved values are applied on top of them.
fn restore_saved_device_state(saved: &DeviceState, device: &mut HardwareDeviceParams) {
    let saved_params = saved.to_params();
    device.active = saved_params.active;
    if device.rx_streams.is_empty() {
        device.rx_streams = saved_params.rx_streams;
    } else {
        for (live, saved_stream) in device
            .rx_streams
            .iter_mut()
            .zip(saved_params.rx_streams.iter())
        {
            live.active = saved_stream.active;
            if saved_stream.sample_rate.is_some() {
                live.sample_rate = saved_stream.sample_rate;
            }
            if saved_stream.frequency.is_some() {
                live.frequency = saved_stream.frequency;
            }
            if saved_stream.bandwidth.is_some() {
                live.bandwidth = saved_stream.bandwidth;
            }
            if saved_stream.sample_format.is_some() {
                live.sample_format = saved_stream.sample_format;
            }
            if saved_stream.full_scale.is_some() {
                live.full_scale = saved_stream.full_scale;
            }
            live.dc_block = saved_stream.dc_block;
            for (name, saved_gain) in &saved_stream.gains {
                if let Some(gain) = live.gains.get_mut(name) {
                    *gain = *saved_gain;
                }
            }
        }
    }
    if device.tx_streams.is_empty() {
        device.tx_streams = saved_params.tx_streams;
    } else {
        for (live, saved_stream) in device
            .tx_streams
            .iter_mut()
            .zip(saved_params.tx_streams.iter())
        {
            live.active = saved_stream.active;
            if saved_stream.sample_rate.is_some() {
                live.sample_rate = saved_stream.sample_rate;
            }
            if saved_stream.frequency.is_some() {
                live.frequency = saved_stream.frequency;
            }
            if saved_stream.bandwidth.is_some() {
                live.bandwidth = saved_stream.bandwidth;
            }
            if saved_stream.sample_format.is_some() {
                live.sample_format = saved_stream.sample_format;
            }
            if saved_stream.full_scale.is_some() {
                live.full_scale = saved_stream.full_scale;
            }
            for (name, saved_gain) in &saved_stream.gains {
                if let Some(gain) = live.gains.get_mut(name) {
                    *gain = *saved_gain;
                }
            }
        }
    }
}

/// Restore saved settings onto the named live devices using tiered identity
/// matching across all live and saved devices.
fn restore_matching_saved_devices(
    hardware_params: &mut HardwareParams,
    saved_devices: &BTreeMap<HardwareDeviceId, DeviceState>,
    device_ids: &[HardwareDeviceId],
) -> bool {
    if device_ids.is_empty() {
        return false;
    }
    let live: Vec<_> = hardware_params
        .devices
        .iter()
        .map(|(id, device)| (id.clone(), device.info.clone()))
        .collect();
    let saved: Vec<_> = saved_devices
        .iter()
        .map(|(id, device)| (id.clone(), device.info.clone()))
        .collect();
    let matches = match_saved_device_ids(&live, &saved);
    let mut restored = false;
    for device_id in device_ids {
        let Some(saved_id) = matches.get(device_id) else {
            continue;
        };
        let Some(saved) = saved_devices.get(saved_id) else {
            continue;
        };
        let Some(device) = hardware_params.devices.get_mut(device_id) else {
            continue;
        };
        restore_saved_device_state(saved, device);
        restored = true;
    }
    restored
}

impl Core {
    pub fn new(
        mode: AppMode,
        source: Option<Box<dyn SignalSource>>,
        analysis: Option<Analysis>,
        preferences_store: Option<PreferencesStore>,
        state_store: Option<StateStore>,
    ) -> Core {
        let mut state = match &state_store {
            Some(store) => store.load().state,
            None => State::default(),
        };
        let preferences = match state.preferences.clone() {
            Some(preferences) => preferences,
            None => match &preferences_store {
                Some(store) => store.load().preferences,
                None => {
                    log::warn!("no config directory available; using default preferences");
                    Preferences::default()
                }
            },
        };
        state.preferences = Some(preferences.clone());
        let mut hardware_params = HardwareParams::default();
        // A source enumerates the live devices on its first update; saved
        // settings are matched onto those live devices once they appear.
        // Without a source, expose the saved devices directly.
        if source.is_none() {
            for (device_id, saved) in &state.hardware.devices {
                hardware_params
                    .devices
                    .insert(device_id.clone(), saved.to_params());
            }
        }
        let viewport = Viewport::new();
        let pending_viewport_frequency = state.viewport.frequency.as_ref().and_then(|saved| {
            (saved.center.is_finite() && saved.span.is_finite() && saved.span > 0.0)
                .then_some((saved.center, saved.span))
        });
        let viewport_frequency_locked = pending_viewport_frequency.is_some();
        let batch_target_ms = preferences.effective_processing_batch_target_ms();
        let max_storage_buffer_binding_size = match &analysis {
            Some(analysis) => analysis.max_storage_buffer_binding_size(),
            None => wgpu::Limits::default().max_storage_buffer_binding_size,
        };
        let shared = match &analysis {
            Some(analysis) => analysis.shared(),
            None => SharedState::new(max_storage_buffer_binding_size),
        };
        {
            let mut core_state = shared.lock();
            core_state.spectrogram_targets = preferences.spectrogram_targets();
            core_state.max_storage_buffer_binding_size = max_storage_buffer_binding_size;
            core_state.spectrogram_handoff = matches!(mode, AppMode::Gui);
            core_state.batch_target_ms = batch_target_ms;
            core_state.processor_target_bin_width_hz =
                preferences.effective_processor_target_bin_width_hz();
            core_state.transmit_buffer_size_ms = preferences.effective_transmit_buffer_size_ms();
            core_state.transport.retain_seconds =
                preferences.effective_continuous_recording_duration_seconds();
        }

        let mut analysis = analysis;
        if let Some(analysis) = analysis.as_ref() {
            analysis.set_batch_target_ms(batch_target_ms);
        }
        let mut source = source;
        let mut hardware_revision = 0;
        let mut last_sent_hardware_params = None;
        let mut initial_analysis_error = None;
        if let Some(analysis) = analysis.as_mut() {
            if let Some(source) = source.take() {
                let revision = 1;
                match analysis.attach_source(source, hardware_params.clone(), revision) {
                    Ok(()) => {
                        hardware_revision = revision;
                        last_sent_hardware_params = Some(hardware_params.clone());
                    }
                    Err(error) => initial_analysis_error = Some(error),
                }
            }
            if mode == AppMode::Gui {
                analysis.enable_receive_meter();
            }
        }

        let history = shared.lock().history.clone();
        let document_id = shared.lock().document_id;
        let mut core = Core {
            mode,
            source,
            hardware_params,
            shared,
            document: DocumentView::default(),
            document_id,
            analysis,
            playback_state: None,
            loop_enabled: false,
            playhead: 0.0,
            viewport,
            viewport_canvas_size: None,
            pending_viewport_frequency,
            viewport_frequency_locked,
            preferences,
            preferences_store,
            state,
            state_store,
            prev_time: Utc::now(),
            selected_clips: BTreeSet::new(),
            selection_revision: 0,
            clip_regions: BTreeMap::new(),
            convert_dialog_state: json!({ "open": false, "dialogs": [] }),
            clip_edit_dialog_state: json!({ "open": false, "dialogs": [] }),
            map: crate::map::MapState::default(),
            shutdown_requested: false,
            last_hardware_error: None,
            last_analysis_error: initial_analysis_error,
            last_active_streams: Vec::new(),
            hardware_revision,
            last_sent_hardware_params,
            max_storage_buffer_binding_size,
            analysis_wait: None,
            transport_token: 0,
            agent_transport: false,
            last_stopped_recording: None,
            history,
            clipboard: ClipClipboard::new(),
        };
        core.refresh_view();
        core
    }

    /// A core with no GPU device, used by unit tests that only exercise the
    /// document/tick/MCP paths.
    pub fn without_gpu(source: Option<Box<dyn SignalSource>>) -> Core {
        Core::new(AppMode::Headless, source, None, None, None)
    }

    pub fn tick(&mut self) -> f64 {
        self.tick_at(Utc::now())
    }

    /// One core tick: synchronize hardware/control mirrors with shared state,
    /// refresh the frame snapshot for queries, and service GPU-less inline
    /// sources. Background capture/coordination/engines run independently and
    /// own playhead advancement and processing. Returns elapsed seconds since
    /// the previous tick.
    pub fn tick_at(&mut self, now: DateTime<Utc>) -> f64 {
        let dt = now.signed_duration_since(self.prev_time).as_seconds_f64();
        self.prev_time = now;

        // Direct writes to snapshot fields by UI/tests are mirrored back into
        // shared state when they represent stopped-transport values. The
        // coordinator owns playhead advancement while playback is active.
        {
            let mut state = self.shared.lock();
            if state.playback != self.playback_state {
                state.playback = self.playback_state.clone();
            }
            if state.playback.is_none() && state.playhead != self.playhead {
                state.playhead = self.playhead;
            }
            let targets = self.preferences.spectrogram_targets();
            if state.spectrogram_targets != targets {
                state.spectrogram_targets = targets;
            }
            state.transport = TransportSettings {
                loop_active: self
                    .playback_state
                    .as_ref()
                    .is_some_and(|state| state.r#loop),
                retain_seconds: self
                    .preferences
                    .effective_continuous_recording_duration_seconds(),
            };
            if self.is_recording() {
                state.history.clear();
            }
        }

        let tracks_state = self.state_store.is_some();
        if self.runtime_attached() {
            self.sync_runtime_hardware();
            if tracks_state {
                self.sync_and_persist_state(false);
            }
            if let Some(analysis) = &self.analysis
                && let Some(error) = analysis.runtime_error()
            {
                self.report_analysis_error(error);
            }
        } else {
            let mut stop_recording = false;
            if let Some(source) = &mut self.source {
                let previous_devices: BTreeSet<String> =
                    self.hardware_params.devices.keys().cloned().collect();
                let mut hardware_results = source.update(&mut self.hardware_params);
                let new_devices: Vec<HardwareDeviceId> = self
                    .hardware_params
                    .devices
                    .keys()
                    .filter(|device_id| !previous_devices.contains(*device_id))
                    .cloned()
                    .collect();
                if restore_matching_saved_devices(
                    &mut self.hardware_params,
                    &self.state.hardware.devices,
                    &new_devices,
                ) {
                    // Apply restored settings to the source in the same tick.
                    hardware_results = source.update(&mut self.hardware_params);
                }
                self.last_hardware_error = source.last_error();
                self.last_active_streams = hardware_results.active_streams.clone();
                if self
                    .playback_state
                    .as_ref()
                    .and_then(|state| state.action.recording_id())
                    .is_some()
                {
                    log::error!("recording stopped: a GPU device is required to store IQ samples");
                    stop_recording = true;
                }
            }
            if stop_recording {
                self.stop();
            }
            let mut state = self.shared.lock();
            if state.playback.is_some() {
                state.playhead += dt;
            }
            drop(state);
            if tracks_state {
                self.sync_and_persist_state(false);
            }
        }

        self.refresh_view();
        self.clip_regions
            .retain(|clip_id, _| self.document.document.clips.contains_key(clip_id));
        dt
    }

    /// Resolve one clip into a transient GPU-handle snapshot under a brief
    /// lock for dialogs and GPU helpers.
    pub fn resolve_clip(&self, clip_id: ClipId) -> Option<ClipData> {
        self.shared.lock().resolve_clip(clip_id)
    }

    /// Total payload bytes of the live document's referenced chunks.
    pub fn document_clip_bytes(&self) -> u64 {
        let state = self.shared.lock();
        state
            .document
            .clips
            .values()
            .flat_map(|clip| clip.chunks.iter())
            .filter_map(|chunk_id| state.chunks.get(state.document_id, *chunk_id))
            .map(|chunk| chunk.storage_bytes())
            .sum()
    }

    pub fn spectrogram_targets(&self) -> SpectrogramTargets {
        self.shared.lock().spectrogram_targets
    }

    /// Take UI spectrogram metadata and move all pending system-memory row
    /// batches out of shared state. The caller uploads them to the UI GPU
    /// after the state lock is released.
    pub fn take_spectrogram_updates(
        &self,
    ) -> (
        std::collections::HashMap<ClipId, Arc<crate::spectrogram_pipeline::SpectrogramViewMeta>>,
        Vec<crate::spectrogram_pipeline::SpectrogramBatch>,
    ) {
        let mut state = self.shared.lock();
        (
            state.spectrogram_views.clone(),
            state.spectrogram_batches.take_all(),
        )
    }

    /// Replace the playback state and wake the coordinator.
    pub fn set_playback_state(&mut self, playback: Option<PlaybackState>) {
        {
            let mut state = self.shared.lock();
            state.playback = playback.clone();
            state.transport.loop_active = playback.as_ref().is_some_and(|p| p.r#loop);
        }
        let stopped = playback.is_none();
        self.playback_state = playback;
        if stopped {
            self.loop_enabled = false;
        }
        if let Some(analysis) = &self.analysis {
            analysis.wake_coordinator();
        }
        self.refresh_view();
    }

    /// Move the playhead while stopped or playing; recording/toggling logic
    /// remains with the transport commands.
    pub fn set_playhead(&mut self, playhead: f64) {
        if !playhead.is_finite() || playhead < 0.0 {
            return;
        }
        self.playhead = playhead;
        self.shared.lock().playhead = playhead;
    }

    /// Stop an active recording while leaving playback running as a plain
    /// play action (used by GUI transport toggles).
    pub fn stop_recording_keep_playback(&mut self) {
        let was_recording = self.is_recording();
        let loop_enabled = self
            .playback_state
            .as_ref()
            .is_some_and(|state| state.r#loop)
            || self.loop_enabled;
        if was_recording {
            self.stop();
        }
        self.loop_enabled = loop_enabled;
        self.set_playback_state(Some(PlaybackState {
            r#loop: loop_enabled,
            action: PlaybackAction::Play,
        }));
    }

    fn mirror_controls_to_state(&self) {
        let mut state = self.shared.lock();
        if state.playback.is_none() && state.playhead != self.playhead {
            state.playhead = self.playhead;
        }
    }

    /// Refresh the frame snapshot and UI-facing mirrors under a brief lock.
    pub fn refresh_view(&mut self) {
        let (view, document_id, playhead, playback, history) = {
            let state = self.shared.lock();
            let active_clips = state.active_clips();
            let history = (state.history.revision() != self.history.revision())
                .then(|| state.history.clone());
            (
                DocumentView {
                    document: state.document.clone(),
                    active_clips,
                    spectrogram_targets: state.spectrogram_targets,
                    meter_readings: state.meter_readings.clone(),
                    aircraft: Arc::clone(&state.aircraft),
                    document_id: state.document_id,
                    processing_busy: state.processing_busy,
                    busy_processors: state.busy_processors.clone(),
                    core_utilization: state.core_utilization,
                },
                state.document_id,
                state.playhead,
                state.playback.clone(),
                history,
            )
        };
        // Drop the previous frame snapshot outside the state lock so replaced
        // derived handles do not release under the mutex.
        let old = std::mem::replace(&mut self.document, view);
        drop(old);
        self.document_id = document_id;
        self.playhead = playhead;
        self.playback_state = playback;
        if let Some(history) = history {
            self.history = history;
        }
    }

    /// Notify background engines plus this core's view after a shared-state
    /// document mutation. Drops deferred GPU resources outside the lock.
    pub fn commit_document_change(&mut self) {
        let drops = {
            let mut state = self.shared.lock();
            state.cleanup_unreferenced_chunks();
            state.take_deferred_drops()
        };
        drop(drops);
        if let Some(analysis) = &self.analysis {
            analysis.notify_document_changed();
        } else {
        }
        self.refresh_view();
    }

    /// Drop GPU resources and refresh after a localized state mutation whose
    /// lock guard has already been released.
    pub fn finish_state_change(&mut self, notify: bool) {
        let drops = {
            let mut state = self.shared.lock();
            state.cleanup_unreferenced_chunks();
            state.take_deferred_drops()
        };
        drop(drops);
        if notify {
            if let Some(analysis) = &self.analysis {
                analysis.notify_document_changed();
            } else {
            }
        }
        self.refresh_view();
    }

    pub(crate) fn runtime_attached(&self) -> bool {
        self.analysis
            .as_ref()
            .is_some_and(|analysis| analysis.has_source())
    }

    pub fn has_source(&self) -> bool {
        self.source.is_some() || self.runtime_attached()
    }

    fn active_recording_id(&self) -> Option<RecordingId> {
        self.playback_state
            .as_ref()
            .and_then(|state| state.action.recording_id())
    }

    /// Whether transport playback (plain play or play-and-record) is active.
    pub fn is_playing_transport(&self) -> bool {
        matches!(
            self.playback_state.as_ref().map(|state| &state.action),
            Some(PlaybackAction::Play | PlaybackAction::PlayAndRecord(_))
        )
    }

    fn ensure_not_recording(&self, action: &str) -> Result<(), CoreError> {
        if self.is_recording() {
            return Err(CoreError::Busy {
                message: format!("cannot {action} while recording"),
            });
        }
        Ok(())
    }

    /// Mirror hardware settings to the coordinator and read its normalized
    /// state back.
    fn sync_runtime_hardware(&mut self) {
        if self.last_sent_hardware_params.as_ref() != Some(&self.hardware_params) {
            self.hardware_revision = self.hardware_revision.wrapping_add(1).max(1);
            let revision = self.hardware_revision;
            let params = self.hardware_params.clone();
            if let Some(analysis) = &mut self.analysis {
                analysis.set_hardware_params(revision, params.clone());
            }
            self.last_sent_hardware_params = Some(params);
        }
        let Some(status) = self
            .analysis
            .as_ref()
            .map(|analysis| analysis.hardware_status())
        else {
            return;
        };
        if status.revision == self.hardware_revision {
            let previous_devices: BTreeSet<String> =
                self.hardware_params.devices.keys().cloned().collect();
            let mut params = status.params.clone();
            let new_devices: Vec<HardwareDeviceId> = params
                .devices
                .keys()
                .filter(|device_id| !previous_devices.contains(*device_id))
                .cloned()
                .collect();
            let _ = restore_matching_saved_devices(
                &mut params,
                &self.state.hardware.devices,
                &new_devices,
            );
            if self.hardware_params != params {
                self.hardware_params = params;
            }
            // Status reflects what the coordinator currently holds. A
            // restored device differs from it and is sent on the next tick.
            self.last_sent_hardware_params = Some(status.params);
            self.last_hardware_error = status.last_error;
        }
        self.last_active_streams = status.active_streams;
    }

    /// Public read-only view of a receive stream's filtered meter reading,
    /// taken from this core's frame snapshot.
    pub fn meter_reading(&self, stream_id: StreamId) -> Option<crate::receive_meter::MeterReading> {
        self.document.meter_readings.get(&stream_id).copied()
    }

    pub fn tick_interval(&self) -> Duration {
        if self.is_recording() {
            RECORDING_TICK
        } else {
            IDLE_TICK
        }
    }

    pub fn is_recording(&self) -> bool {
        self.playback_state.as_ref().is_some_and(|state| {
            matches!(
                state.action,
                PlaybackAction::Record(_) | PlaybackAction::PlayAndRecord(_)
            )
        })
    }

    /// Remove a processor when present, recording one undo entry.
    pub fn remove_processor(&mut self, processor_id: ProcessorId) -> Option<ProcessorParameters> {
        let removed = {
            let mut state = self.shared.lock();
            let removed = state
                .document
                .processors
                .get(&processor_id)
                .map(|entry| entry.parameters.clone());
            if removed.is_some() {
                state.record_undo_snapshot();
                state.remove_processor(processor_id);
            }
            removed
        };
        if removed.is_some() {
            self.finish_state_change(true);
        }
        removed
    }

    /// Add an enabled processor as one document revision.
    pub fn add_processor(
        &mut self,
        parameters: SpecificProcessorParameters,
        start_time: Option<f64>,
    ) -> ProcessorId {
        self.add_processor_named(parameters, start_time, None)
    }

    /// Add an enabled processor with an optional explicit title as one
    /// document revision.
    pub fn add_processor_named(
        &mut self,
        parameters: SpecificProcessorParameters,
        start_time: Option<f64>,
        name: Option<String>,
    ) -> ProcessorId {
        self.mirror_controls_to_state();
        let processor_id = {
            let mut state = self.shared.lock();
            state.record_undo_snapshot();
            state.add_processor(ProcessorParameters {
                name: name.unwrap_or_default(),
                enabled: true,
                specific_parameters: parameters,
                associated_clip: None,
                start_time,
                end_time: None,
            })
        };
        self.finish_state_change(true);
        processor_id
    }

    /// Apply an edit to one processor as a single document revision.
    pub fn edit_processor(
        &mut self,
        processor_id: ProcessorId,
        edit: impl FnOnce(&mut ProcessorParameters),
    ) -> bool {
        self.mirror_controls_to_state();
        let changed = {
            let mut state = self.shared.lock();
            let Some(before_parameters) = state
                .document
                .processors
                .get(&processor_id)
                .map(|entry| entry.parameters.clone())
            else {
                return false;
            };
            let mut updated = before_parameters.clone();
            edit(&mut updated);
            if self.loop_enabled
                && before_parameters.start_time == updated.start_time
                && before_parameters.end_time == updated.end_time
                && before_parameters.invalidates_processing_state(&updated)
            {
                updated.start_time = Some(self.playhead);
            }
            if updated == before_parameters {
                return false;
            }
            state.record_undo_snapshot();
            let _ = state.set_processor_parameters(processor_id, updated);
            true
        };
        if changed {
            self.finish_state_change(true);
        }
        changed
    }

    /// Apply one typed GUI document edit. Returns the new processor ID when an
    /// add created one.
    pub fn apply_document_edit(&mut self, edit: DocumentEditIntent) -> Option<ProcessorId> {
        match edit {
            DocumentEditIntent::AddProcessor {
                parameters,
                start_time,
                name,
            } => Some(self.add_processor_named(parameters, start_time, name)),
            DocumentEditIntent::UpdateProcessor {
                processor_id,
                parameters,
            } => {
                self.edit_processor(processor_id, |target| *target = parameters);
                None
            }
            DocumentEditIntent::RemoveProcessor { processor_id } => {
                self.remove_processor(processor_id);
                None
            }
            DocumentEditIntent::SetClipDirection { clip_id, direction } => {
                if let Err(error) = self.set_clip_direction(clip_id, direction) {
                    log::warn!("ignoring clip direction edit: {error:?}");
                }
                None
            }
            DocumentEditIntent::MoveClips {
                clip_ids,
                time_delta,
                frequency_delta,
            } => {
                if let Err(error) = self.move_clips_by(&clip_ids, time_delta, frequency_delta) {
                    log::warn!("ignoring clip move edit: {error:?}");
                }
                None
            }
        }
    }

    /// Whether there is a document snapshot to undo right now.
    pub fn can_undo(&self) -> bool {
        !self.is_recording()
            && self.history.can_undo()
            && !(self.is_playing_transport() && self.shared.lock().undo_touches_transmit())
    }

    /// Whether there is an undone document snapshot to redo right now.
    pub fn can_redo(&self) -> bool {
        !self.is_recording()
            && self.history.can_redo()
            && !(self.is_playing_transport() && self.shared.lock().redo_touches_transmit())
    }

    /// Undo the most recent document edit.
    pub fn undo_document(&mut self) -> Result<bool, CoreError> {
        if self.is_recording() {
            return Err(CoreError::Busy {
                message: "cannot undo while recording".to_string(),
            });
        }
        if self.is_playing_transport() && self.shared.lock().undo_touches_transmit() {
            return Err(CoreError::Busy {
                message: "cannot undo transmit clip changes while playback is active".to_string(),
            });
        }
        let undone = self.shared.lock().undo();
        if undone {
            self.analysis_wait = None;
            self.finish_state_change(true);
        }
        Ok(undone)
    }

    /// Payload bytes held only by the undo/redo stack, excluding sample chunks
    /// referenced by the live document.
    pub fn history_memory_bytes(&self) -> u64 {
        let state = self.shared.lock();
        state
            .history
            .memory_bytes(&state.document, &state.chunks, state.document_id)
    }

    /// Discard every undo and redo snapshot. The live document is unchanged.
    pub fn clear_history(&mut self) {
        let drops = {
            let mut state = self.shared.lock();
            state.history.clear();
            state.cleanup_unreferenced_chunks();
            state.take_deferred_drops()
        };
        drop(drops);
        self.refresh_view();
    }

    /// Redo the most recently undone document edit.
    pub fn redo_document(&mut self) -> Result<bool, CoreError> {
        if self.is_recording() {
            return Err(CoreError::Busy {
                message: "cannot redo while recording".to_string(),
            });
        }
        if self.is_playing_transport() && self.shared.lock().redo_touches_transmit() {
            return Err(CoreError::Busy {
                message: "cannot redo transmit clip changes while playback is active".to_string(),
            });
        }
        let redone = self.shared.lock().redo();
        if redone {
            self.analysis_wait = None;
            self.finish_state_change(true);
        }
        Ok(redone)
    }

    /// Copy the selected clips into the session clipboard. Returns the IDs
    /// actually copied (missing IDs are ignored).
    pub fn copy_selected_clips(
        &mut self,
        selection: &std::collections::BTreeSet<ClipId>,
    ) -> Vec<ClipId> {
        let state = self.shared.lock();
        self.clipboard.copy(&state.document, selection, |chunk_id| {
            state.chunks.get_cloned(state.document_id, chunk_id)
        })
    }

    /// Cut the selected inactive clips as one document revision.
    pub fn cut_selection(&mut self, selection: &mut BTreeSet<ClipId>) -> bool {
        let playing = self.is_playing_transport();
        let changed = {
            let mut state = self.shared.lock();
            if playing
                && selection.iter().any(|id| {
                    state
                        .document
                        .clips
                        .get(id)
                        .is_some_and(|clip| clip.descriptor.direction == ClipDirection::Transmit)
                })
            {
                log::warn!("cannot cut transmit clips while playback is active");
                return false;
            }
            let active = state.active_clips();
            let has_cuttable = selection
                .iter()
                .any(|id| state.document.clips.contains_key(id) && !active.contains(id));
            if !has_cuttable {
                false
            } else {
                let before = state.document.clone();
                let changed = clipboard::cut_selection(&mut state, &mut self.clipboard, selection);
                if changed {
                    state.history.record_before(before);
                }
                changed
            }
        };
        if changed {
            self.finish_state_change(true);
        }
        changed
    }

    /// Paste the session clipboard as one document revision.
    pub fn paste_at(&mut self, at_time: f64) -> Result<Vec<ClipId>, CoreError> {
        if self.is_playing_transport() && self.clipboard.has_transmit_clips() {
            return Err(CoreError::Busy {
                message: "cannot paste transmit clips while playback is active".to_string(),
            });
        }
        let pasted = {
            let mut state = self.shared.lock();
            let before = state.document.clone();
            let pasted = self.clipboard.paste(&mut state, at_time);
            if !pasted.is_empty() {
                state.history.record_before(before);
            }
            pasted
        };
        if !pasted.is_empty() {
            self.finish_state_change(true);
        }
        Ok(pasted)
    }

    /// Delete the selected clips that are not actively recording as one
    /// document revision. Active clips stay selected and are kept.
    pub fn delete_selected_clips(&mut self, selection: &mut BTreeSet<ClipId>) -> bool {
        let playing = self.is_playing_transport();
        let changed =
            {
                let mut state = self.shared.lock();
                if playing
                    && selection.iter().any(|id| {
                        state.document.clips.get(id).is_some_and(|clip| {
                            clip.descriptor.direction == ClipDirection::Transmit
                        })
                    })
                {
                    log::warn!("cannot delete transmit clips while playback is active");
                    return false;
                }
                let active = state.active_clips();
                let ids: Vec<ClipId> = selection
                    .iter()
                    .copied()
                    .filter(|id| state.document.clips.contains_key(id) && !active.contains(id))
                    .collect();
                selection.retain(|id| active.contains(id));
                if ids.is_empty() {
                    false
                } else {
                    let before = state.document.clone();
                    let (removed, _) = state.delete_clips(&ids);
                    if removed.is_empty() {
                        false
                    } else {
                        state.history.record_before(before);
                        true
                    }
                }
            };
        if changed {
            self.finish_state_change(true);
        }
        changed
    }

    /// Set one clip's receive/transmit direction as one document revision.
    /// Active recording clips are refused. Returns whether the direction changed.
    pub fn set_clip_direction(
        &mut self,
        clip_id: ClipId,
        direction: ClipDirection,
    ) -> Result<bool, CoreError> {
        let playing = self.is_playing_transport();
        let changed = {
            let mut state = self.shared.lock();
            if state.active_clips().contains(&clip_id) {
                return Err(CoreError::invalid(format!(
                    "clip {clip_id} is still recording"
                )));
            }
            let Some(clip) = state.document.clips.get(&clip_id) else {
                return Err(CoreError::not_found("clip", clip_id));
            };
            if playing
                && (clip.descriptor.direction == ClipDirection::Transmit
                    || direction == ClipDirection::Transmit)
            {
                return Err(CoreError::Busy {
                    message: "cannot change transmit clip direction while playback is active"
                        .to_string(),
                });
            }
            if clip.descriptor.direction == direction {
                false
            } else {
                let mut descriptor = clip.descriptor.clone();
                descriptor.direction = direction;
                let before = state.document.clone();
                let _ = state.update_clip_descriptor(clip_id, descriptor);
                state.history.record_before(before);
                true
            }
        };
        if changed {
            self.finish_state_change(true);
        }
        Ok(changed)
    }

    /// Move one or more clips by the same time and/or frequency delta as one
    /// document revision. Returns the moved clip IDs in request order.
    pub fn move_clips_by(
        &mut self,
        clip_ids: &[ClipId],
        time_delta: Option<f64>,
        frequency_delta: Option<f64>,
    ) -> Result<Vec<ClipId>, CoreError> {
        for (field, value) in [
            ("time_delta", time_delta),
            ("frequency_delta", frequency_delta),
        ] {
            if let Some(value) = value
                && !value.is_finite()
            {
                return Err(CoreError::invalid(format!("{field} must be finite")));
            }
        }
        let time_delta = time_delta.unwrap_or(0.0);
        let frequency_delta = frequency_delta.unwrap_or(0.0);
        if time_delta == 0.0 && frequency_delta == 0.0 {
            return Err(CoreError::invalid(
                "at least one non-zero move delta is required",
            ));
        }
        let mut ids = Vec::new();
        for &clip_id in clip_ids {
            if !ids.contains(&clip_id) {
                ids.push(clip_id);
            }
        }
        if ids.is_empty() {
            return Err(CoreError::invalid("no clip IDs were provided"));
        }
        let playing = self.is_playing_transport();
        {
            let mut state = self.shared.lock();
            let active = state.active_clips();
            let mut updates = Vec::new();
            for &clip_id in &ids {
                let clip = state
                    .document
                    .clips
                    .get(&clip_id)
                    .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
                if active.contains(&clip_id) {
                    return Err(CoreError::invalid(format!(
                        "clip {clip_id} is still recording"
                    )));
                }
                if playing && clip.descriptor.direction == ClipDirection::Transmit {
                    return Err(CoreError::Busy {
                        message: "cannot move transmit clips while playback is active".to_string(),
                    });
                }
                let mut descriptor = clip.descriptor.clone();
                descriptor.reference_time += time_delta;
                descriptor.frequency += frequency_delta;
                if !descriptor.reference_time.is_finite() || !descriptor.frequency.is_finite() {
                    return Err(CoreError::invalid(format!(
                        "moving clip {clip_id} would produce a non-finite position"
                    )));
                }
                updates.push((clip_id, descriptor));
            }
            let before = state.document.clone();
            for (clip_id, descriptor) in updates {
                let _ = state.update_clip_descriptor(clip_id, descriptor);
            }
            state.history.record_before(before);
        }
        self.finish_state_change(true);
        Ok(ids)
    }

    /// Mark processor analysis as unavailable when GPU initialization failed.
    ///
    /// The core keeps running (document, hardware, MCP) but processing is
    /// disabled and reported as `unavailable` in `app_status`.
    pub fn mark_analysis_unavailable(&mut self, message: impl Into<String>) {
        self.report_analysis_error(AnalysisError::Unavailable {
            message: message.into(),
        });
    }

    /// Record an analysis worker failure once, logging the original cause.
    /// The core intentionally keeps running with processing disabled.
    fn report_analysis_error(&mut self, error: AnalysisError) {
        if self.last_analysis_error.as_ref() == Some(&error) {
            return;
        }
        log::error!("processor analysis unavailable: {error}");
        self.last_analysis_error = Some(error);
    }

    /// Apply the system preferences to clips created from now on. Existing
    /// clips keep the settings baked at creation.
    pub fn apply_preferences_to_document(&mut self) {
        self.apply_preferences_to_document_inner(false);
    }

    fn apply_preferences_to_document_inner(&mut self, processor_stft_changed: bool) {
        let target_ms = self.preferences.effective_processing_batch_target_ms();
        let processor_target_bin_width_hz =
            self.preferences.effective_processor_target_bin_width_hz();
        let transmit_buffer_size_ms = self.preferences.effective_transmit_buffer_size_ms();
        {
            let mut state = self.shared.lock();
            state.spectrogram_targets = self.preferences.spectrogram_targets();
            state.batch_target_ms = target_ms;
            state.processor_target_bin_width_hz = processor_target_bin_width_hz;
            state.transmit_buffer_size_ms = transmit_buffer_size_ms;
            if processor_stft_changed {
                state.invalidate_processor_processing();
            }
            state.transport.retain_seconds = self
                .preferences
                .effective_continuous_recording_duration_seconds();
        }
        if let Some(analysis) = &self.analysis {
            analysis.set_batch_target_ms(target_ms);
        }
        self.finish_state_change(true);
    }

    pub fn persist_preferences(&self) {
        let Some(store) = &self.preferences_store else {
            return;
        };
        if let Err(error) = store.save(&self.preferences) {
            log::warn!("failed to save preferences: {}", error);
        }
    }

    /// Restore saved stream settings onto devices the source reports. Devices
    /// missing from `hardware_params` are not present and are left out; their
    /// saved state remains for when the source reports them again.
    fn seed_hardware_params_from_state(&mut self) {
        let live: Vec<_> = self
            .hardware_params
            .devices
            .iter()
            .map(|(id, device)| (id.clone(), device.info.clone()))
            .collect();
        let saved: Vec<_> = self
            .state
            .hardware
            .devices
            .iter()
            .map(|(id, device)| (id.clone(), device.info.clone()))
            .collect();
        let matches = match_saved_device_ids(&live, &saved);
        for (device_id, device) in &mut self.hardware_params.devices {
            let saved_id = matches.get(device_id).cloned().or_else(|| {
                self.state
                    .hardware
                    .devices
                    .contains_key(device_id)
                    .then(|| device_id.clone())
            });
            let Some(saved_id) = saved_id else {
                continue;
            };
            let Some(saved) = self.state.hardware.devices.get(&saved_id) else {
                continue;
            };
            let saved_params = saved.to_params();
            if device.rx_streams.is_empty() && !saved.rx_streams.is_empty() {
                device.rx_streams = saved_params.rx_streams;
            }
            if device.tx_streams.is_empty() && !saved.tx_streams.is_empty() {
                device.tx_streams = saved_params.tx_streams;
            }
        }
    }

    fn sync_hardware_state(&mut self, authoritative_device_active: bool) -> bool {
        let live: Vec<_> = self
            .hardware_params
            .devices
            .iter()
            .map(|(id, device)| (id.clone(), device.info.clone()))
            .collect();
        let saved_infos: Vec<_> = self
            .state
            .hardware
            .devices
            .iter()
            .map(|(id, device)| (id.clone(), device.info.clone()))
            .collect();
        let matches = match_saved_device_ids(&live, &saved_infos);
        let updates: Vec<(HardwareDeviceId, Option<HardwareDeviceId>, DeviceState)> = self
            .hardware_params
            .devices
            .iter()
            .map(|(device_id, params)| {
                let saved_id = matches.get(device_id).cloned().or_else(|| {
                    (self.state.hardware.devices.contains_key(device_id)
                        && !matches.values().any(|saved_id| saved_id == device_id))
                    .then(|| device_id.clone())
                });
                let mut saved = DeviceState::from_params(params);
                if let Some(previous) = saved_id
                    .as_ref()
                    .and_then(|saved_id| self.state.hardware.devices.get(saved_id))
                {
                    if !authoritative_device_active && previous.active && !saved.active {
                        saved.active = true;
                    }
                    if saved.rx_streams.is_empty() {
                        saved.rx_streams = previous.rx_streams.clone();
                    } else if !params.active {
                        for (live, prior) in saved.rx_streams.iter_mut().zip(&previous.rx_streams) {
                            live.active = prior.active;
                        }
                    }
                    if saved.tx_streams.is_empty() {
                        saved.tx_streams = previous.tx_streams.clone();
                    } else if !params.active {
                        for (live, prior) in saved.tx_streams.iter_mut().zip(&previous.tx_streams) {
                            live.active = prior.active;
                        }
                    }
                }
                (device_id.clone(), saved_id, saved)
            })
            .collect();
        let mut changed = false;
        for (device_id, previous_id, saved) in updates {
            if let Some(previous_id) = previous_id
                && previous_id != device_id
                && self.state.hardware.devices.remove(&previous_id).is_some()
            {
                changed = true;
            }
            if self.state.hardware.devices.get(&device_id) != Some(&saved) {
                self.state.hardware.devices.insert(device_id, saved);
                changed = true;
            }
        }
        changed
    }

    fn sync_and_persist_state(&mut self, authoritative_device_active: bool) {
        if self.state_store.is_none() {
            return;
        }
        if self.sync_hardware_state(authoritative_device_active) {
            self.persist_state();
            self.persist_preferences();
        }
    }

    pub fn persist_state(&mut self) {
        self.state.preferences = Some(self.preferences.clone());
        if let Some((_, height)) = self.viewport_canvas_size
            && self.viewport.scale_y.is_finite()
            && self.viewport.scale_y > 0.0
        {
            let height = f64::from(height);
            let center = (self.viewport.translation_y - height / 2.0) / self.viewport.scale_y;
            let span = height / self.viewport.scale_y;
            if center.is_finite() && span.is_finite() && span > 0.0 {
                self.state.viewport.frequency =
                    Some(crate::state::FrequencyViewport { center, span });
            }
        }
        let Some(store) = &self.state_store else {
            return;
        };
        if let Err(error) = store.save(&self.state) {
            log::warn!("failed to save state: {}", error);
        }
    }

    pub fn set_preferences(&mut self, mut preferences: Preferences) -> Result<Value, CoreError> {
        self.ensure_not_recording("change preferences")?;
        preferences.spectrogram.validate().map_err(|error| {
            CoreError::invalid(format!("invalid spectrogram preference: {error}"))
        })?;
        if !preferences.processing_batch_target_ms.is_finite() {
            return Err(CoreError::invalid(
                "processing_batch_target_ms must be a finite number",
            ));
        }
        preferences.processing_batch_target_ms =
            crate::preferences::normalize_processing_batch_target_ms(
                preferences.processing_batch_target_ms,
            );
        if !preferences.transmit_buffer_size_ms.is_finite()
            || preferences.transmit_buffer_size_ms <= 0.0
        {
            return Err(CoreError::invalid(
                "transmit_buffer_size_ms must be a finite positive number",
            ));
        }
        preferences.transmit_buffer_size_ms = crate::preferences::normalize_transmit_buffer_size_ms(
            preferences.transmit_buffer_size_ms,
        );
        preferences
            .validate()
            .map_err(|error| CoreError::invalid(format!("invalid preference: {error}")))?;
        let processor_stft_changed = self.preferences.effective_processor_target_bin_width_hz()
            != preferences.effective_processor_target_bin_width_hz();
        self.preferences = preferences;
        self.apply_preferences_to_document_inner(processor_stft_changed);
        self.persist_preferences();
        self.persist_state();
        Ok(preferences_json(&self.preferences))
    }

    fn finalize_recording_before_document_switch(&mut self) -> Result<(), CoreError> {
        if !self.is_recording() {
            return Ok(());
        }
        let recording_id = match self.playback_state.as_ref().map(|state| &state.action) {
            Some(PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id)) => *id,
            Some(PlaybackAction::Play) | None => return Ok(()),
        };
        if !self.shared.lock().is_recording_known(recording_id) {
            return Err(CoreError::RecordingNotFinalized {
                message: format!(
                    "active recording {recording_id} is not present in the document; \
                     refusing to replace the document and lose the capture"
                ),
            });
        }
        self.stop();
        Ok(())
    }

    fn finish_document_replacement(&mut self) {
        self.playback_state = None;
        self.loop_enabled = false;
        self.playhead = 0.0;
        self.analysis_wait = None;
        self.last_active_streams.clear();
        self.agent_transport = false;
        self.transport_token = self.transport_token.wrapping_add(1);
        self.last_stopped_recording = None;
        self.clip_regions.clear();
        self.last_analysis_error = None;
        if let Some(analysis) = &mut self.analysis {
            analysis.reset();
        }
        self.refresh_view();
    }

    fn replace_with_empty_document(&mut self) {
        let drops = {
            let mut state = self.shared.lock();
            let mut effects = state.clear_document_for_replacement();
            state.document_id = state.ids.new_document();
            state.spectrogram_targets = self.preferences.spectrogram_targets();
            state.max_storage_buffer_binding_size = self.max_storage_buffer_binding_size;
            state.transport = TransportSettings::default();
            effects
                .deferred_drops
                .append(&mut state.take_deferred_drops());
            effects.deferred_drops
        };
        drop(drops);
        self.finish_document_replacement();
    }

    /// Lower the effective storage-buffer binding limit to the smaller of the
    /// core and UI device limits. Two adapters may have different limits; clip
    /// validation and UI waterfall buffers must both fit.
    pub fn cap_storage_buffer_binding_size(&mut self, limit: u64) {
        let limit = limit.min(self.max_storage_buffer_binding_size);
        self.max_storage_buffer_binding_size = limit;
        self.shared.lock().max_storage_buffer_binding_size = limit;
    }

    pub fn new_document(&mut self) -> Result<(), CoreError> {
        self.finalize_recording_before_document_switch()?;
        self.replace_with_empty_document();
        if let Some(analysis) = &self.analysis {
            analysis.notify_document_changed();
        } else {
        }
        Ok(())
    }

    /// Clear all clips and the processors bound to specific clips, keeping
    /// processors that apply to all matching clips. Resets the playhead for a
    /// fresh continuous recording without replacing the document id.
    pub fn clear_clips_for_loop_recording(&mut self) {
        let drops = {
            let mut state = self.shared.lock();
            let mut effects = StateEffects::default();
            let clip_ids: Vec<ClipId> = state.document.clips.keys().copied().collect();
            let (_, delete_effects) = state.delete_clips(&clip_ids);
            effects.absorb(delete_effects);
            let specific: Vec<ProcessorId> = state
                .document
                .processors
                .iter()
                .filter_map(|(id, entry)| entry.associated_clip.map(|_| *id))
                .collect();
            for processor_id in specific {
                effects.absorb(state.remove_processor(processor_id));
            }
            state.recordings.clear();
            state.history.clear();
            state.playback = None;
            state.playhead = 0.0;
            state.transport = TransportSettings::default();
            state.cleanup_unreferenced_chunks();
            effects
                .deferred_drops
                .append(&mut state.take_deferred_drops());
            effects.deferred_drops
        };
        drop(drops);
        self.finish_document_replacement();
        if let Some(analysis) = &self.analysis {
            analysis.notify_document_changed();
        } else {
        }
    }

    pub fn open_document(&mut self, path: &std::path::Path) -> Result<(), CoreError> {
        let stored = crate::document::read_stored_document(path).map_err(|error| match error {
            crate::document::LoadError::GpuUnavailable => CoreError::Unavailable {
                message: format!("failed to open {}: {error}", path.display()),
            },
            error => CoreError::Io {
                message: format!("failed to open {}: {error}", path.display()),
            },
        })?;
        crate::document::validate_stored_for_device(&stored, self.max_storage_buffer_binding_size)
            .map_err(|error| CoreError::Io {
                message: format!("failed to open {}: {error}", path.display()),
            })?;
        self.finalize_recording_before_document_switch()?;
        let has_chunks = stored.clips.values().any(|clip| !clip.chunks.is_empty());
        let (stored, uploads) = if has_chunks {
            let analysis = self
                .analysis
                .as_ref()
                .ok_or_else(|| CoreError::Unavailable {
                    message: format!(
                        "failed to open {}: {}",
                        path.display(),
                        crate::document::LoadError::GpuUnavailable
                    ),
                })?;
            analysis
                .run_oneshot(move |device, queue| {
                    let uploads = CoreState::upload_stored_chunks(&stored, device, queue);
                    (stored, uploads)
                })
                .map_err(|error| CoreError::Unavailable {
                    message: format!("failed to open {}: {error}", path.display()),
                })?
        } else {
            (stored, std::collections::HashMap::new())
        };
        let drops = {
            let mut state = self.shared.lock();
            let mut effects = state
                .load_from_stored(stored, Some(&uploads))
                .map_err(|error| match error {
                    crate::document::LoadError::GpuUnavailable => CoreError::Unavailable {
                        message: format!("failed to open {}: {error}", path.display()),
                    },
                    error => CoreError::Io {
                        message: format!("failed to open {}: {error}", path.display()),
                    },
                })?;
            state.spectrogram_targets = self.preferences.spectrogram_targets();
            state.playback = None;
            state.playhead = 0.0;
            state.transport = TransportSettings::default();
            effects
                .deferred_drops
                .append(&mut state.take_deferred_drops());
            effects.deferred_drops
        };
        drop(drops);
        self.finish_document_replacement();
        if let Some(analysis) = &self.analysis {
            analysis.notify_document_changed();
        } else {
        }
        Ok(())
    }

    pub fn save_document(&self, path: &std::path::Path) -> Result<(), CoreError> {
        let snapshot = {
            let state = self.shared.lock();
            state.snapshot_for_save()
        }
        .map_err(|error| CoreError::Io {
            message: format!("failed to save {}: {error}", path.display()),
        })?;
        let stored = if let Some(analysis) = &self.analysis {
            analysis
                .run_oneshot(move |_, _| snapshot.into_stored())
                .map_err(|error| CoreError::Unavailable {
                    message: format!("failed to save {}: {error}", path.display()),
                })?
                .map_err(|error| CoreError::Io {
                    message: format!("failed to save {}: {error}", path.display()),
                })?
        } else {
            snapshot.into_stored().map_err(|error| CoreError::Io {
                message: format!("failed to save {}: {error}", path.display()),
            })?
        };
        crate::document::write_stored_document(&stored, path).map_err(|error| CoreError::Io {
            message: format!("failed to save {}: {error}", path.display()),
        })
    }

    /// Start recording from the current playhead and return its recording id.
    pub fn start_recording(&mut self) -> RecordingId {
        self.mirror_controls_to_state();
        let (recording_id, playback) = {
            let mut state = self.shared.lock();
            state.history.clear();
            state.playhead = self.playhead;
            let recording_id = state.start_recording(Utc::now(), self.playhead);
            let playback = PlaybackState {
                r#loop: self.loop_enabled,
                action: PlaybackAction::Record(recording_id),
            };
            state.playback = Some(playback.clone());
            state.transport.loop_active = playback.r#loop;
            state.transport.retain_seconds = self
                .preferences
                .effective_continuous_recording_duration_seconds();
            (recording_id, playback)
        };
        self.playback_state = Some(playback);
        if let Some(analysis) = &mut self.analysis {
            analysis.wake_coordinator();
        }
        self.refresh_view();
        recording_id
    }

    pub fn stop(&mut self) {
        let recording_id = self.active_recording_id();
        let mut clip_ids = Vec::new();
        if let Some(recording_id) = recording_id {
            let runtime_attached = self.runtime_attached();
            if runtime_attached {
                if let Some(analysis) = &mut self.analysis {
                    match analysis.stop_recording(recording_id) {
                        Ok(ids) => clip_ids = ids,
                        Err(error) => {
                            self.report_analysis_error(error);
                            clip_ids = self.shared.lock().stop_recording(recording_id);
                        }
                    }
                }
            } else {
                let mut state = self.shared.lock();
                clip_ids = state.stop_recording(recording_id);
            }
            self.last_stopped_recording = Some((recording_id, clip_ids));
            self.shared.lock().history.clear();
        }
        {
            let mut state = self.shared.lock();
            if state
                .playback
                .as_ref()
                .and_then(|s| s.action.recording_id())
                == recording_id
            {
                state.playback = None;
            }
        }
        self.playback_state = None;
        self.loop_enabled = false;
        self.agent_transport = false;
        self.transport_token = self.transport_token.wrapping_add(1);
        self.finish_state_change(true);
    }

    /// Whether a long-running MCP transport job currently owns the transport.
    pub fn agent_transport_active(&self) -> bool {
        self.agent_transport
    }

    /// Whether the GUI may start, join, or toggle a transport action. False
    /// while an MCP job owns it; the GUI Stop button is still allowed and takes
    /// ownership.
    pub fn gui_can_start_transport(&self) -> bool {
        !self.agent_transport
    }

    /// Stop capture, save preferences and hardware state, and signal callers to exit.
    pub fn shutdown(&mut self) {
        self.persist_preferences();
        if self.state_store.is_some() {
            self.sync_hardware_state(false);
            self.persist_state();
        }
        if let Some(analysis) = &mut self.analysis {
            analysis.shutdown_runtime();
        }
        if let Some(source) = self.source.take() {
            source.shutdown();
        }
        self.shutdown_requested = true;
    }

    // ------------------------------------------------------------------
    // Command execution
    // ------------------------------------------------------------------

    /// Execute a command directly from the frontend that owns the core.
    ///
    /// Direct calls are human/frontend actions and bypass the GUI/MCP
    /// concurrency policy; commands submitted by external threads through
    /// [`CoreHandle`] enter through `Self::execute_queued`.
    pub fn execute(&mut self, command: CoreCommand) -> CoreReply {
        let result = match command {
            CoreCommand::AppStatus => Ok(self.app_status_json()),
            CoreCommand::AppShutdown => {
                self.shutdown();
                Ok(json!({ "shutdown": true }))
            }
            CoreCommand::PlaybackStart { start_time } => self.playback_start(start_time),
            CoreCommand::PlaybackStop { token } => self.playback_stop(token),
            CoreCommand::PlaybackSeek { playhead } => self.playback_seek(playhead),
            CoreCommand::AnalysisWaitBegin {
                processor_id,
                target_revision,
            } => self.analysis_wait_begin(processor_id, target_revision),
            CoreCommand::AnalysisWaitCheck => self.analysis_wait_check(),
            CoreCommand::HardwareEnumerate => {
                self.ensure_not_recording("enumerate hardware")?;
                self.hardware_params.enumerate = true;
                Ok(json!({ "enumerate_requested": true }))
            }
            CoreCommand::HardwareGetState => Ok(self.hardware_state_json()),
            CoreCommand::HardwareConfigure {
                direction,
                device_id,
                stream_index,
                frequency,
                sample_rate,
                bandwidth,
                gains,
                sample_format,
                full_scale,
                dc_block,
                active,
            } => self.configure_hardware(
                direction,
                device_id,
                stream_index,
                HardwareStreamPatch {
                    frequency,
                    sample_rate,
                    bandwidth,
                    gains,
                    sample_format,
                    full_scale,
                    dc_block,
                    active,
                },
            ),
            CoreCommand::HardwareSetActive {
                direction,
                device_id,
                stream_index,
                active,
            } => self.set_hardware_active(direction, device_id, stream_index, active),
            CoreCommand::ViewportGet => Ok(self.viewport_json()),
            CoreCommand::ViewportSet {
                center_frequency,
                frequency_span,
                center_time,
                time_span,
            } => self.set_viewport(center_frequency, frequency_span, center_time, time_span),
            CoreCommand::SelectionGet => Ok(self.selection_json()),
            CoreCommand::SelectionSet { clip_ids } => self.set_selection(clip_ids),
            CoreCommand::CanvasBoxSelect {
                start_time,
                start_frequency,
                end_time,
                end_frequency,
                additive,
            } => self.canvas_box_select(
                start_time,
                start_frequency,
                end_time,
                end_frequency,
                additive,
            ),
            CoreCommand::CanvasClipBoxBounds {
                clip_id,
                start_time,
                start_frequency,
                end_time,
                end_frequency,
            } => self.canvas_clip_box_bounds(
                clip_id,
                start_time,
                start_frequency,
                end_time,
                end_frequency,
            ),
            CoreCommand::CanvasClipBoxSelect {
                clip_id,
                start_time,
                start_frequency,
                end_time,
                end_frequency,
            } => self.canvas_clip_box_select(
                clip_id,
                start_time,
                start_frequency,
                end_time,
                end_frequency,
            ),
            CoreCommand::ClipRegionGet => Ok(self.clip_regions_json()),
            CoreCommand::ConvertDialogGetState => self.convert_dialog_get_state(),
            CoreCommand::ClipEditDialogGetState => self.clip_edit_dialog_get_state(),
            CoreCommand::MapGetState => self.map_get_state(),
            CoreCommand::MapSetOpen { open } => self.map_set_open(open),
            CoreCommand::MapSetView {
                center_lon,
                center_lat,
                scale,
            } => self.map_set_view(center_lon, center_lat, scale),
            CoreCommand::MapDownload => self.map_download(),
            CoreCommand::MapRenderPng {
                bounds,
                width,
                height,
                output,
            } => self.map_render_png(bounds, width, height, output),
            CoreCommand::RecordingStart => self.start_recording_command(),
            CoreCommand::RecordingStop {
                name,
                path,
                recording_id,
            } => self.stop_recording_command(name, path, recording_id),
            CoreCommand::DocumentNew => {
                self.new_document()?;
                Ok(self.document_state_json())
            }
            CoreCommand::DocumentOpen { path } => {
                self.open_document(&path)?;
                Ok(self.document_state_json())
            }
            CoreCommand::DocumentSave { path } => {
                self.save_document(&path)?;
                Ok(json!({
                    "saved": path.display().to_string(),
                }))
            }
            CoreCommand::DocumentGetState => Ok(self.document_state_json()),
            CoreCommand::DocumentListClips => Ok(json!({
                "clips": self.clips_json(),
            })),
            CoreCommand::DocumentGetClip { clip_id } => {
                let state = self.shared.lock();
                let clip = state
                    .document
                    .clips
                    .get(&clip_id)
                    .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
                Ok(clip_json_from_state(
                    &state,
                    clip_id,
                    clip,
                    state.active_clips().contains(&clip_id),
                ))
            }
            CoreCommand::DocumentDeleteClips { clip_ids } => {
                let playing = self.is_playing_transport();
                let deleted = {
                    let mut state = self.shared.lock();
                    let active = state.active_clips();
                    for clip_id in &clip_ids {
                        if !state.document.clips.contains_key(clip_id) {
                            return Err(CoreError::not_found("clip", *clip_id));
                        }
                        if active.contains(clip_id) {
                            return Err(CoreError::invalid(format!(
                                "clip {clip_id} is still recording"
                            )));
                        }
                        if playing
                            && state.document.clips.get(clip_id).is_some_and(|clip| {
                                clip.descriptor.direction == ClipDirection::Transmit
                            })
                        {
                            return Err(CoreError::Busy {
                                message: "cannot delete transmit clips while playback is active"
                                    .to_string(),
                            });
                        }
                    }
                    if clip_ids.is_empty() {
                        Vec::new()
                    } else {
                        let before = state.document.clone();
                        let (removed, _) = state.delete_clips(&clip_ids);
                        if !removed.is_empty() {
                            state.history.record_before(before);
                        }
                        removed
                    }
                };
                if !deleted.is_empty() {
                    self.finish_state_change(true);
                }
                Ok(json!({
                    "deleted": deleted,
                }))
            }
            CoreCommand::DocumentCopyClips { clip_ids } => {
                let state = self.shared.lock();
                for clip_id in &clip_ids {
                    if !state.document.clips.contains_key(clip_id) {
                        return Err(CoreError::not_found("clip", *clip_id));
                    }
                }
                drop(state);
                let ids = clip_ids;
                let selection: std::collections::BTreeSet<ClipId> = ids.into_iter().collect();
                let copied = self.copy_selected_clips(&selection);
                Ok(json!({
                    "copied": copied,
                    "clipboard_count": self.clipboard.clip_count(),
                }))
            }
            CoreCommand::DocumentCutClips { clip_ids } => {
                let playing = self.is_playing_transport();
                let active = self.shared.lock().active_clips();
                let mut ids = Vec::with_capacity(clip_ids.len());
                for clip_id in clip_ids {
                    let state = self.shared.lock();
                    let Some(clip) = state.document.clips.get(&clip_id) else {
                        return Err(CoreError::not_found("clip", clip_id));
                    };
                    if active.contains(&clip_id) {
                        return Err(CoreError::invalid(format!(
                            "clip {clip_id} is still recording"
                        )));
                    }
                    if playing && clip.descriptor.direction == ClipDirection::Transmit {
                        return Err(CoreError::Busy {
                            message: "cannot cut transmit clips while playback is active"
                                .to_string(),
                        });
                    }
                    ids.push(clip_id);
                }
                let selection_set: std::collections::BTreeSet<ClipId> =
                    ids.iter().copied().collect();
                let requested: Vec<ClipId> = selection_set.iter().copied().collect();
                let mut selection = selection_set;
                let changed = self.cut_selection(&mut selection);
                let cut = if changed { requested } else { Vec::new() };
                Ok(json!({
                    "cut": cut,
                    "clipboard_count": self.clipboard.clip_count(),
                }))
            }
            CoreCommand::DocumentPasteClips { time } => {
                let at_time = match time {
                    Some(time) if time.is_finite() => time,
                    Some(_) => {
                        return Err(CoreError::invalid("time must be a finite number"));
                    }
                    None => self.playhead,
                };
                if self.clipboard.is_empty() {
                    return Ok(json!({
                        "pasted": [],
                        "clips": [],
                    }));
                }
                let pasted = self.paste_at(at_time)?;
                let clips: Vec<Value> = {
                    let state = self.shared.lock();
                    pasted
                        .iter()
                        .filter_map(|clip_id| {
                            state
                                .document
                                .clips
                                .get(clip_id)
                                .map(|clip| clip_json_from_state(&state, *clip_id, clip, false))
                        })
                        .collect()
                };
                Ok(json!({
                    "pasted": pasted,
                    "clips": clips,
                }))
            }
            CoreCommand::DocumentUndo => {
                let undone = self.undo_document()?;
                Ok(json!({
                    "undone": undone,
                    "can_undo": self.can_undo(),
                    "can_redo": self.can_redo(),
                }))
            }
            CoreCommand::DocumentRedo => {
                let redone = self.redo_document()?;
                Ok(json!({
                    "redone": redone,
                    "can_undo": self.can_undo(),
                    "can_redo": self.can_redo(),
                }))
            }
            CoreCommand::DocumentSetClipName { clip_id, name } => {
                let playing = self.is_playing_transport();
                let changed = {
                    let mut state = self.shared.lock();
                    let Some(clip) = state.document.clips.get(&clip_id) else {
                        return Err(CoreError::not_found("clip", clip_id));
                    };
                    if playing && clip.descriptor.direction == ClipDirection::Transmit {
                        return Err(CoreError::Busy {
                            message: "cannot rename a transmit clip while playback is active"
                                .to_string(),
                        });
                    }
                    if clip.descriptor.name == name {
                        false
                    } else {
                        let mut descriptor = clip.descriptor.clone();
                        descriptor.name = name.clone();
                        let before = state.document.clone();
                        let _ = state.update_clip_descriptor(clip_id, descriptor);
                        state.history.record_before(before);
                        true
                    }
                };
                if changed {
                    self.finish_state_change(true);
                }
                Ok(json!({
                    "clip_id": clip_id,
                    "name": name,
                }))
            }
            CoreCommand::DocumentSetClipDirection { clip_id, direction } => {
                self.set_clip_direction(clip_id, direction)?;
                Ok(json!({
                    "clip_id": clip_id,
                    "direction": direction.as_str(),
                }))
            }
            CoreCommand::DocumentMoveClips {
                clip_ids,
                time_delta,
                frequency_delta,
            } => {
                let ids = self.move_clips_by(&clip_ids, time_delta, frequency_delta)?;
                let clips: Vec<Value> = {
                    let state = self.shared.lock();
                    ids.iter()
                        .filter_map(|clip_id| {
                            state
                                .document
                                .clips
                                .get(clip_id)
                                .map(|clip| clip_json_from_state(&state, *clip_id, clip, false))
                        })
                        .collect()
                };
                Ok(json!({
                    "moved": ids,
                    "clips": clips,
                }))
            }
            CoreCommand::DocumentConvertClip {
                clip_id,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                stft_size,
                output_format,
                full_scale,
                keep_original,
                delta_t,
                source_clip,
            } => {
                let playing = self.is_playing_transport();
                let clip = match source_clip {
                    Some(clip) => clip,
                    None => {
                        let state = self.shared.lock();
                        state
                            .resolve_clip(clip_id)
                            .ok_or_else(|| CoreError::not_found("clip", clip_id))?
                    }
                };
                if playing && clip.descriptor.direction == ClipDirection::Transmit {
                    return Err(CoreError::Busy {
                        message: "cannot convert a transmit clip while playback is active"
                            .to_string(),
                    });
                }
                if !keep_original {
                    let state = self.shared.lock();
                    if state.document.clips.contains_key(&clip_id)
                        && state.active_clips().contains(&clip_id)
                    {
                        return Err(CoreError::invalid(format!(
                            "clip {clip_id} is still recording"
                        )));
                    }
                }
                let analysis = self
                    .analysis
                    .as_ref()
                    .ok_or_else(|| CoreError::Unavailable {
                        message: "clip conversion requires a GPU device".to_string(),
                    })?;
                let output_format =
                    match output_format.unwrap_or(crate::clip_convert::ConvertOutputFormat::F32) {
                        crate::clip_convert::ConvertOutputFormat::I16 { .. } => {
                            let scale = full_scale.unwrap_or(32768.0);
                            if !scale.is_finite() || scale <= 0.0 || scale > f32::MAX as f64 {
                                return Err(CoreError::invalid(
                                    "full_scale must be a finite positive number",
                                ));
                            }
                            crate::clip_convert::ConvertOutputFormat::I16 {
                                full_scale: scale as f32,
                            }
                        }
                        format => {
                            if full_scale.is_some() {
                                return Err(CoreError::invalid(
                                    "full_scale is only supported for i16 output",
                                ));
                            }
                            format
                        }
                    };
                let request = crate::clip_convert::ConvertRequest {
                    time_start,
                    time_end,
                    frequency_low,
                    frequency_high,
                    fft_size: stft_size.unwrap_or(clip.descriptor.fft_size),
                    output_format,
                    delta_t: delta_t.unwrap_or(0.0),
                };
                let targets = self.shared.lock().spectrogram_targets;
                let max_storage_buffer_binding_size = self.max_storage_buffer_binding_size;
                let (mut converted, metadata) = analysis
                    .run_oneshot(move |device, queue| {
                        crate::clip_convert::convert_clip(
                            device,
                            queue,
                            &clip,
                            String::new(),
                            &request,
                            targets,
                            max_storage_buffer_binding_size,
                        )
                    })
                    .map_err(|error| CoreError::Unavailable {
                        message: format!("clip conversion failed: {error}"),
                    })?
                    .map_err(|error| match error {
                        crate::clip_convert::ConvertError::Gpu(_) => {
                            CoreError::invalid(error.to_string())
                        }
                        other => CoreError::invalid(other.to_string()),
                    })?;
                let (new_clip_id, deleted_original, clip_value) = {
                    let mut state = self.shared.lock();
                    let name = state.allocate_clip_name().ok_or_else(|| {
                        CoreError::invalid(
                            "clip name counter overflow; cannot create converted clip",
                        )
                    })?;
                    converted.descriptor.name = name;
                    let before = state.document.clone();
                    let new_clip_id = state.insert_clip_data(converted);
                    let deleted_original = if keep_original {
                        false
                    } else {
                        let (removed, _) = state.delete_clips(&[clip_id]);
                        !removed.is_empty()
                    };
                    state.history.record_before(before);
                    let clip_value = state
                        .document
                        .clips
                        .get(&new_clip_id)
                        .map(|clip| clip_json_from_state(&state, new_clip_id, clip, false))
                        .expect("converted clip inserted");
                    (new_clip_id, deleted_original, clip_value)
                };
                self.finish_state_change(true);
                Ok(json!({
                    "clip_id": new_clip_id,
                    "clip": clip_value,
                    "keep_original": keep_original,
                    "deleted_original": deleted_original,
                    "conversion": metadata,
                }))
            }
            CoreCommand::DocumentEditClipRegion {
                clip_id,
                kind,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                stft_size,
                seed,
            } => {
                let playing = self.is_playing_transport();
                let clip = {
                    let state = self.shared.lock();
                    let clip = state
                        .resolve_clip(clip_id)
                        .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
                    if state.active_clips().contains(&clip_id) {
                        return Err(CoreError::invalid(format!(
                            "clip {clip_id} is still recording"
                        )));
                    }
                    if playing && clip.descriptor.direction == ClipDirection::Transmit {
                        return Err(CoreError::Busy {
                            message: "cannot edit a transmit clip while playback is active"
                                .to_string(),
                        });
                    }
                    clip
                };
                let request = ClipEditRequest {
                    time_start,
                    time_end,
                    frequency_low,
                    frequency_high,
                    fft_size: stft_size.unwrap_or(clip.descriptor.fft_size),
                };
                let seed = seed.unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|duration| duration.as_nanos() as u64)
                        .unwrap_or(0)
                });
                let (edited, metadata) = {
                    let analysis =
                        self.analysis
                            .as_ref()
                            .ok_or_else(|| CoreError::Unavailable {
                                message: "clip region editing requires a GPU device".to_string(),
                            })?;
                    analysis
                        .run_oneshot(move |device, queue| {
                            crate::clip_convert::edit_clip_region(
                                device, queue, &clip, &request, kind, seed,
                            )
                        })
                        .map_err(|error| CoreError::Unavailable {
                            message: format!("clip region editing failed: {error}"),
                        })?
                        .map_err(|error| CoreError::invalid(error.to_string()))?
                };
                let clip_value = {
                    let mut state = self.shared.lock();
                    let before = state.document.clone();
                    if state.replace_clip_data(clip_id, edited).is_none() {
                        return Err(CoreError::not_found("clip", clip_id));
                    }
                    state.history.record_before(before);
                    state
                        .document
                        .clips
                        .get(&clip_id)
                        .map(|clip| clip_json_from_state(&state, clip_id, clip, false))
                        .expect("edited clip stored")
                };
                self.finish_state_change(true);
                Ok(json!({
                    "clip_id": clip_id,
                    "clip": clip_value,
                    "edit": metadata,
                }))
            }
            CoreCommand::DocumentGetProcessors => Ok(json!({
                "processors": self.processors_json(),
            })),
            CoreCommand::DocumentSetProcessor {
                processor_id,
                patch,
            } => self.set_processor(processor_id, patch),
            CoreCommand::PreferencesGet => Ok(preferences_json(&self.preferences)),
            CoreCommand::PreferencesSet {
                target_bin_width_hz,
                averaging_count,
                processor_target_bin_width_hz,
                processing_batch_target_ms,
                continuous_recording_duration_seconds,
                transmit_buffer_size_ms,
            } => {
                let mut preferences = self.preferences.clone();
                if let Some(value) = target_bin_width_hz {
                    preferences.spectrogram.target_bin_width_hz = value;
                }
                if let Some(value) = averaging_count {
                    preferences.spectrogram.averaging_count = value;
                }
                if let Some(value) = processor_target_bin_width_hz {
                    preferences.processor_target_bin_width_hz = value;
                }
                if let Some(value) = processing_batch_target_ms {
                    preferences.processing_batch_target_ms = value;
                }
                if let Some(value) = continuous_recording_duration_seconds {
                    preferences.continuous_recording_duration_seconds = value;
                }
                if let Some(value) = transmit_buffer_size_ms {
                    preferences.transmit_buffer_size_ms = value;
                }
                self.set_preferences(preferences)
            }
            CoreCommand::SpectrogramRenderPng {
                clip_id,
                output,
                time_range,
                frequency_range,
                width,
                height,
                db_range,
            } => self.render_spectrogram_png(
                clip_id,
                output,
                time_range,
                frequency_range,
                width,
                height,
                db_range,
            ),
        };
        result
    }

    /// Whether the startup hardware-channel auto-fit may adjust frequency.
    pub fn startup_frequency_fit_allowed(&self) -> bool {
        !self.viewport_frequency_locked
    }

    /// Saved frequency viewport still being applied until the user changes it.
    pub fn pending_viewport_frequency(&self) -> Option<(f64, f64)> {
        self.pending_viewport_frequency
    }

    /// Stop reapplying the startup-restored frequency viewport after the user
    /// has explicitly changed the viewport.
    pub fn clear_pending_viewport_frequency(&mut self) {
        self.pending_viewport_frequency = None;
    }

    /// Record the canvas figure size so [`CoreCommand::ViewportSet`] can
    /// express center and span in document units. The GUI calls this after
    /// drawing the canvas each frame.
    pub fn note_viewport_canvas_size(&mut self, width: f32, height: f32) {
        if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 {
            self.viewport_canvas_size = Some((width, height));
        }
    }

    fn selection_json(&self) -> Value {
        let clip_ids: Vec<ClipId> = self
            .selected_clips
            .iter()
            .copied()
            .filter(|clip_id| self.document.document.clips.contains_key(clip_id))
            .collect();
        json!({
            "clip_ids": clip_ids,
            "selection_revision": self.selection_revision,
        })
    }

    fn set_selection(&mut self, clip_ids: Vec<ClipId>) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "clip selection is only available in the GUI".to_string(),
            });
        }
        let mut selection = BTreeSet::new();
        for clip_id in clip_ids {
            if !self.document.document.clips.contains_key(&clip_id) {
                return Err(CoreError::not_found("clip", clip_id));
            }
            selection.insert(clip_id);
        }
        self.selected_clips = selection;
        self.selection_revision = self.selection_revision.wrapping_add(1);
        Ok(self.selection_json())
    }

    fn canvas_box_select(
        &mut self,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
        additive: bool,
    ) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "box selection is only available in the GUI".to_string(),
            });
        }
        let Some(selection) = crate::box_select::box_selection_from_document_corners(
            start_time,
            start_frequency,
            end_time,
            end_frequency,
            self.viewport.scale_x.abs(),
            self.viewport.scale_y.abs(),
        ) else {
            return Err(CoreError::invalid(
                "box selection is smaller than the axis threshold",
            ));
        };
        let hits = crate::box_select::clips_in_box_selection(&self.document.document, selection);
        if additive {
            self.selected_clips.extend(hits);
        } else {
            self.selected_clips = hits;
        }
        self.selected_clips
            .retain(|clip_id| self.document.document.clips.contains_key(clip_id));
        self.selection_revision = self.selection_revision.wrapping_add(1);
        let mut value = self.selection_json();
        value["time_range"] = optional_range_json(selection.time_range);
        value["frequency_range"] = optional_range_json(selection.frequency_range);
        value["fully_inside"] = json!(selection.fully_inside);
        Ok(value)
    }

    /// Resolve a within-clip box drag in document-space corners into the
    /// optional time and frequency bounds of a conversion request.
    fn clip_box_bounds(
        &self,
        clip_id: ClipId,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
    ) -> Result<(Option<(f64, f64)>, Option<(f64, f64)>), CoreError> {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "clip box selection is only available in the GUI".to_string(),
            });
        }
        let clip = self
            .document
            .document
            .clips
            .get(&clip_id)
            .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
        let descriptor = &clip.descriptor;
        let clip_time_start = descriptor.time(clip.chunks.start_index() as f64);
        let clip_time_end = descriptor.time(clip.chunks.end_index() as f64);
        crate::box_select::clip_box_bounds_from_document_corners(
            clip_time_start,
            clip_time_end,
            descriptor.freq_min(),
            descriptor.freq_max(),
            start_time,
            start_frequency,
            end_time,
            end_frequency,
            self.viewport.scale_x.abs(),
            self.viewport.scale_y.abs(),
        )
        .ok_or_else(|| CoreError::invalid("clip box selection is smaller than the axis threshold"))
    }

    fn canvas_clip_box_bounds(
        &mut self,
        clip_id: ClipId,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
    ) -> CoreReply {
        let (time_range, frequency_range) = self.clip_box_bounds(
            clip_id,
            start_time,
            start_frequency,
            end_time,
            end_frequency,
        )?;
        Ok(json!({
            "clip_id": clip_id,
            "time_range": optional_range_json(time_range),
            "frequency_range": optional_range_json(frequency_range),
        }))
    }

    fn canvas_clip_box_select(
        &mut self,
        clip_id: ClipId,
        start_time: f64,
        start_frequency: f64,
        end_time: f64,
        end_frequency: f64,
    ) -> CoreReply {
        let (time_range, frequency_range) = self.clip_box_bounds(
            clip_id,
            start_time,
            start_frequency,
            end_time,
            end_frequency,
        )?;
        let clip = self
            .document
            .document
            .clips
            .get(&clip_id)
            .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
        let descriptor = &clip.descriptor;
        let time_a = descriptor.time(clip.chunks.start_index() as f64);
        let time_b = descriptor.time(clip.chunks.end_index() as f64);
        let freq_a = descriptor.freq_min();
        let freq_b = descriptor.freq_max();
        let time_min = time_a.min(time_b);
        let time_max = time_a.max(time_b);
        let freq_min = freq_a.min(freq_b);
        let freq_max = freq_a.max(freq_b);
        let prefill = ConvertPrefill {
            clip_id,
            time_start: Some(time_range.map_or(time_min, |range| range.0)),
            time_end: Some(time_range.map_or(time_max, |range| range.1)),
            frequency_low: Some(frequency_range.map_or(freq_min, |range| range.0)),
            frequency_high: Some(frequency_range.map_or(freq_max, |range| range.1)),
        };
        self.clip_regions.insert(clip_id, prefill);
        Ok(json!({
            "clip_id": clip_id,
            "time_range": optional_range_json(time_range),
            "frequency_range": optional_range_json(frequency_range),
            "region_set": true,
        }))
    }

    /// Store a clip's persistent selection region. Regions for clips that are
    /// not in the document are ignored.
    pub fn set_clip_region(&mut self, region: ConvertPrefill) {
        if self.document.document.clips.contains_key(&region.clip_id) {
            self.clip_regions.insert(region.clip_id, region);
        }
    }

    /// Clear a clip's persistent selection region.
    pub fn clear_clip_region(&mut self, clip_id: ClipId) {
        self.clip_regions.remove(&clip_id);
    }

    fn clip_regions_json(&self) -> Value {
        let regions: Vec<Value> = self
            .clip_regions
            .iter()
            .filter(|(clip_id, _)| self.document.document.clips.contains_key(clip_id))
            .map(|(clip_id, region)| {
                json!({
                    "clip_id": clip_id,
                    "time_start": region.time_start,
                    "time_end": region.time_end,
                    "frequency_low": region.frequency_low,
                    "frequency_high": region.frequency_high,
                })
            })
            .collect();
        json!({ "regions": regions })
    }

    fn convert_dialog_get_state(&self) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "the conversion dialog is only available in the GUI".to_string(),
            });
        }
        Ok(self.convert_dialog_state.clone())
    }

    fn clip_edit_dialog_get_state(&self) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "the clip edit dialog is only available in the GUI".to_string(),
            });
        }
        Ok(self.clip_edit_dialog_state.clone())
    }

    fn viewport_json(&self) -> Value {
        let mut value = json!({
            "mode": self.mode.as_str(),
            "translation_x": self.viewport.translation_x,
            "translation_y": self.viewport.translation_y,
            "scale_x": self.viewport.scale_x,
            "scale_y": self.viewport.scale_y,
        });
        if let Some((width, height)) = self.viewport_canvas_size
            && self.viewport.scale_x > 0.0
            && self.viewport.scale_y > 0.0
        {
            let width = width as f64;
            let height = height as f64;
            value["center_time"] =
                json!((width / 2.0 - self.viewport.translation_x) / self.viewport.scale_x);
            value["time_span"] = json!(width / self.viewport.scale_x);
            value["center_frequency"] =
                json!((self.viewport.translation_y - height / 2.0) / self.viewport.scale_y);
            value["frequency_span"] = json!(height / self.viewport.scale_y);
        }
        value
    }

    /// Apply a GUI viewport edit. Omitted center/span fields keep their
    /// current values, so a caller can zoom without retuning or vice versa.
    fn set_viewport(
        &mut self,
        center_frequency: Option<f64>,
        frequency_span: Option<f64>,
        center_time: Option<f64>,
        time_span: Option<f64>,
    ) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "the viewport is only available in the GUI".to_string(),
            });
        }
        let Some((width, height)) = self.viewport_canvas_size else {
            return Err(CoreError::Unavailable {
                message: "the GUI canvas has not been drawn yet".to_string(),
            });
        };
        if center_frequency.is_none()
            && frequency_span.is_none()
            && center_time.is_none()
            && time_span.is_none()
        {
            return Err(CoreError::invalid(
                "no viewport fields were provided to set",
            ));
        }
        for (name, value) in [
            ("center_frequency", center_frequency),
            ("center_time", center_time),
        ] {
            if let Some(value) = value
                && !value.is_finite()
            {
                return Err(CoreError::invalid(format!("{name} must be finite")));
            }
        }
        for (name, value) in [("frequency_span", frequency_span), ("time_span", time_span)] {
            if let Some(value) = value
                && (!value.is_finite() || value <= 0.0)
            {
                return Err(CoreError::invalid(format!(
                    "{name} must be a positive number"
                )));
            }
        }

        let width = width as f64;
        let height = height as f64;
        let old_center_time = (width / 2.0 - self.viewport.translation_x) / self.viewport.scale_x;
        let old_center_frequency =
            (self.viewport.translation_y - height / 2.0) / self.viewport.scale_y;

        if let Some(span) = time_span {
            self.viewport.scale_x = width / span;
        }
        let center_time = center_time.unwrap_or(old_center_time);
        self.viewport.translation_x = width / 2.0 - center_time * self.viewport.scale_x;

        if frequency_span.is_some() || center_frequency.is_some() {
            self.viewport_frequency_locked = true;
            self.pending_viewport_frequency = None;
        }
        if let Some(span) = frequency_span {
            self.viewport.scale_y = height / span;
        }
        let center_frequency = center_frequency.unwrap_or(old_center_frequency);
        self.viewport.translation_y = center_frequency * self.viewport.scale_y + height / 2.0;

        Ok(self.viewport_json())
    }

    fn map_get_state(&self) -> CoreReply {
        Ok(self.map_state_json())
    }

    fn map_state_json(&self) -> Value {
        let mut value = self.map.state_json();
        value["mode"] = json!(self.mode.as_str());
        value
    }

    fn map_set_open(&mut self, open: bool) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "the map panel is only available in the GUI".to_string(),
            });
        }
        self.map.set_open(open);
        Ok(self.map_state_json())
    }

    fn map_set_view(
        &mut self,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
        scale: Option<f64>,
    ) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "the map panel is only available in the GUI".to_string(),
            });
        }
        self.map
            .set_view(center_lon, center_lat, scale)
            .map_err(CoreError::invalid)?;
        Ok(self.map_state_json())
    }

    fn map_download(&mut self) -> CoreReply {
        let was_running = self.map.download.is_running();
        self.map.download.start();
        let started = !was_running && self.map.download.is_running();
        let mut value = self.map_state_json();
        value["started"] = json!(started);
        Ok(value)
    }

    fn map_render_png(
        &mut self,
        bounds: Option<[f64; 4]>,
        width: Option<u32>,
        height: Option<u32>,
        output: Option<PathBuf>,
    ) -> CoreReply {
        let explicit_bounds = match bounds {
            Some([min_lon, min_lat, max_lon, max_lat]) => {
                if ![min_lon, min_lat, max_lon, max_lat]
                    .iter()
                    .all(|value| value.is_finite())
                {
                    return Err(CoreError::invalid("bounds must contain finite numbers"));
                }
                if min_lon < -180.0
                    || max_lon > 180.0
                    || min_lat < -90.0
                    || max_lat > 90.0
                    || min_lon >= max_lon
                    || min_lat >= max_lat
                {
                    return Err(CoreError::invalid(
                        "bounds must be [min_lon, min_lat, max_lon, max_lat] within \
                         [-180, 180] longitude and [-90, 90] latitude with min < max",
                    ));
                }
                Some([min_lon, min_lat, max_lon, max_lat])
            }
            None => None,
        };
        let ui_view = if explicit_bounds.is_none()
            && self.mode == AppMode::Gui
            && self.map.open
            && self.map.view.has_scale
            && self.map.view.scale > 0.0
        {
            self.map
                .viewport_size
                .map(|(viewport_width, viewport_height)| {
                    (
                        self.map.view.center_lon,
                        self.map.view.center_lat,
                        self.map.view.scale,
                        viewport_width,
                        viewport_height,
                    )
                })
        } else {
            None
        };
        let (default_width, default_height) = if explicit_bounds.is_some() {
            (1024u32, 512u32)
        } else if let Some((_, _, _, viewport_width, viewport_height)) = ui_view {
            (
                viewport_width.round().clamp(16.0, 4096.0) as u32,
                viewport_height.round().clamp(16.0, 4096.0) as u32,
            )
        } else {
            (1024u32, 512u32)
        };
        let width = width.unwrap_or(default_width);
        let height = height.unwrap_or(default_height);
        if !(16..=4096).contains(&width) || !(16..=4096).contains(&height) {
            return Err(CoreError::invalid(
                "width and height must be between 16 and 4096",
            ));
        }

        // Resolve an orthographic globe view: center, pixels per degree at the
        // center, and globe radius in pixels.
        let (center_lon, center_lat, scale, bounds): (f64, f64, f64, [f64; 4]) =
            if let Some([min_lon, min_lat, max_lon, max_lat]) = explicit_bounds {
                let center_lon = (min_lon + max_lon) * 0.5;
                let center_lat = (min_lat + max_lat) * 0.5;
                let half_lon = ((max_lon - min_lon) * 0.5).to_radians();
                let half_lat = ((max_lat - min_lat) * 0.5).to_radians();
                let x_extent = if half_lon >= std::f64::consts::FRAC_PI_2 {
                    1.0
                } else {
                    half_lon.sin().max(1e-6)
                };
                let y_extent = if half_lat >= std::f64::consts::FRAC_PI_2 {
                    1.0
                } else {
                    half_lat.sin().max(1e-6)
                };
                let radius = (width as f64 * 0.5 / x_extent)
                    .min(height as f64 * 0.5 / y_extent)
                    .max(1.0);
                let scale = radius * std::f64::consts::PI / 180.0;
                (
                    center_lon,
                    center_lat,
                    scale,
                    [min_lon, min_lat, max_lon, max_lat],
                )
            } else if let Some((lon, lat, view_scale, viewport_width, viewport_height)) = ui_view {
                let view_radius = view_scale * 180.0 / std::f64::consts::PI;
                let ratio = (width as f64 / viewport_width.max(1.0) as f64)
                    .min(height as f64 / viewport_height.max(1.0) as f64)
                    .max(1e-6);
                let radius = (view_radius * ratio).max(1.0);
                let scale = radius * std::f64::consts::PI / 180.0;
                let half_lon = width as f64 * 0.5 / scale;
                let half_lat = height as f64 * 0.5 / scale;
                let min_lon = (lon - half_lon).clamp(-180.0, 180.0);
                let max_lon = (lon + half_lon).clamp(-180.0, 180.0);
                let min_lat = (lat - half_lat).clamp(-90.0, 90.0);
                let max_lat = (lat + half_lat).clamp(-90.0, 90.0);
                (lon, lat, scale, [min_lon, min_lat, max_lon, max_lat])
            } else {
                let radius = width.min(height) as f64 * 0.5 * 0.96;
                let scale = (radius * std::f64::consts::PI / 180.0).max(0.001);
                (0.0, 0.0, scale, [-180.0, -90.0, 180.0, 90.0])
            };
        let radius_px = scale * 180.0 / std::f64::consts::PI;

        let Some(dir) = crate::map::data_dir() else {
            return Err(CoreError::Unavailable {
                message: "no user config directory is available for map data".to_string(),
            });
        };
        if !crate::map::files_present(&dir) {
            return Err(CoreError::Unavailable {
                message: "map data is not downloaded; call map_download first".to_string(),
            });
        }
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let geometry = crate::map::load_map_geometry(&dir, &cancel).map_err(|error| {
            CoreError::Unavailable {
                message: format!("could not load map data: {error}"),
            }
        })?;
        let Some(analysis) = self.analysis.as_ref() else {
            return Err(CoreError::Unavailable {
                message: "map rendering requires a GPU device".to_string(),
            });
        };
        let view = crate::map::MapViewParams {
            center_lon: center_lon as f32,
            center_lat: center_lat as f32,
            scale: scale as f32,
            pixels_per_point: 1.0,
            viewport_width: width as f32,
            viewport_height: height as f32,
        };
        let png = analysis
            .run_oneshot(move |device, queue| {
                crate::map::render_map_png(device, queue, &geometry, view, width, height)
            })
            .map_err(|error| CoreError::Unavailable {
                message: format!("map render failed: {error}"),
            })?
            .map_err(|error| CoreError::Unavailable {
                message: format!("map render failed: {error}"),
            })?;
        if let Some(path) = &output {
            std::fs::write(path, &png).map_err(|error| CoreError::Io {
                message: format!("could not write {}: {error}", path.display()),
            })?;
        }
        let mut value = json!({
            "width": width,
            "height": height,
            "bounds": bounds,
            "center_lon": center_lon,
            "center_lat": center_lat,
            "scale": scale,
            "radius_px": radius_px,
            "png_bytes": png.len(),
            "png_base64": crate::map::base64_encode(&png),
        });
        if let Some(path) = output {
            value["output"] = json!(path.display().to_string());
        }
        Ok(value)
    }

    /// Execute a command queued by an external frontend or MCP client.
    ///
    /// Queued commands pass the GUI/MCP concurrency policy before executing;
    /// direct [`Core::execute`] calls from the owning GUI are human actions and
    /// are not subject to it.
    fn execute_queued(&mut self, command: CoreCommand) -> CoreReply {
        self.check_gui_concurrency(&command)?;
        self.execute(command)
    }

    /// Conservative GUI/MCP concurrency policy (decision D8).
    ///
    /// When the core runs inside the GUI (`AppMode::Gui`) and a transport
    /// action (playback or recording) is active, an MCP command that would
    /// change state is refused with [`CoreError::Busy`]. Reads, transport
    /// stop, document save, and shutdown stay allowed so a client can observe
    /// and end the session. This avoids interleaving agent edits with a human
    /// capture/playback session; the headless mode keeps the previous
    /// non-interactive behavior because no human shares that session.
    fn check_gui_concurrency(&self, command: &CoreCommand) -> Result<(), CoreError> {
        if self.mode != AppMode::Gui || self.playback_state.is_none() {
            return Ok(());
        }
        let conflicting = matches!(
            command,
            CoreCommand::HardwareConfigure { .. }
                | CoreCommand::HardwareSetActive { .. }
                | CoreCommand::PlaybackStart { .. }
                | CoreCommand::PlaybackSeek { .. }
                | CoreCommand::RecordingStart
                | CoreCommand::DocumentNew
                | CoreCommand::DocumentOpen { .. }
                | CoreCommand::DocumentDeleteClips { .. }
                | CoreCommand::DocumentCutClips { .. }
                | CoreCommand::DocumentPasteClips { .. }
                | CoreCommand::DocumentUndo
                | CoreCommand::DocumentRedo
                | CoreCommand::DocumentSetClipName { .. }
                | CoreCommand::DocumentSetClipDirection { .. }
                | CoreCommand::DocumentMoveClips { .. }
                | CoreCommand::DocumentConvertClip { .. }
                | CoreCommand::DocumentEditClipRegion { .. }
                | CoreCommand::DocumentSetProcessor { .. }
                | CoreCommand::PreferencesSet { .. }
                | CoreCommand::SpectrogramRenderPng { .. }
                | CoreCommand::MapRenderPng { .. }
        );
        if conflicting {
            return Err(CoreError::Busy {
                message: "the GUI has an active playback/recording action; \
                          mutating MCP commands are refused while it runs"
                    .to_string(),
            });
        }
        Ok(())
    }

    fn playback_start(&mut self, start_time: Option<f64>) -> CoreReply {
        if self.playback_state.is_some() {
            return Err(CoreError::Busy {
                message: "a playback or recording action is already active".to_string(),
            });
        }
        if let Some(start_time) = start_time {
            if !start_time.is_finite() || start_time < 0.0 {
                return Err(CoreError::invalid(
                    "start_time must be a non-negative number of seconds",
                ));
            }
            self.playhead = start_time;
        }
        let playback = PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        };
        {
            let mut state = self.shared.lock();
            state.playhead = self.playhead;
            state.playback = Some(playback.clone());
            state.transport.loop_active = false;
        }
        self.playback_state = Some(playback);
        if let Some(analysis) = &self.analysis {
            analysis.wake_coordinator();
        }
        self.agent_transport = true;
        self.transport_token = self.transport_token.wrapping_add(1);
        let mut value = self.playback_json();
        value["transport_token"] = json!(self.transport_token);
        Ok(value)
    }

    /// Stop only if `token` still names the current transport start. A late
    /// job stop leaves a newer action (for example one the human started after
    /// pressing Stop) untouched and reports the observed state.
    fn playback_stop(&mut self, token: Option<u64>) -> CoreReply {
        if let Some(token) = token
            && token != self.transport_token
        {
            let mut value = self.playback_json();
            value["stopped"] = json!(false);
            return Ok(value);
        }
        self.stop();
        let mut value = self.playback_json();
        value["stopped"] = json!(true);
        Ok(value)
    }

    fn playback_seek(&mut self, playhead: f64) -> CoreReply {
        if !playhead.is_finite() || playhead < 0.0 {
            return Err(CoreError::invalid(
                "playhead must be a non-negative number of seconds",
            ));
        }
        if self.playback_state.is_some() {
            return Err(CoreError::Busy {
                message: "cannot move the playhead during playback or recording".to_string(),
            });
        }
        self.playhead = playhead;
        self.shared.lock().playhead = playhead;
        Ok(self.playback_json())
    }

    fn analysis_wait_begin(
        &mut self,
        processor_id: Option<ProcessorId>,
        target_revision: Option<u64>,
    ) -> CoreReply {
        if self.analysis.is_none() {
            return Err(CoreError::Unavailable {
                message: "processor analysis requires a GPU device".to_string(),
            });
        }
        let state = self.shared.lock();
        let target_revision = target_revision.unwrap_or(state.document_id);
        if let Some(processor_id) = processor_id {
            let parameters = state
                .document
                .processors
                .get(&processor_id)
                .ok_or_else(|| CoreError::not_found("processor", processor_id))?;
            if !parameters.enabled {
                return Err(CoreError::invalid(format!(
                    "processor {processor_id} is disabled and has no analysis cursors"
                )));
            }
        }
        let ends = state
            .document
            .clips
            .iter()
            .map(|(clip_id, clip)| (*clip_id, clip.chunks.end_index()))
            .collect();
        let document_id = state.document_id;
        drop(state);
        self.analysis_wait = Some(AnalysisWait {
            processor_id,
            target_revision,
            document_id,
            ends,
        });
        Ok(json!({
            "target_revision": target_revision,
            "processor_id": processor_id,
        }))
    }

    fn analysis_wait_check(&mut self) -> CoreReply {
        let Some(target) = self.analysis_wait.clone() else {
            return Err(CoreError::invalid(
                "no processor wait is in progress; call begin first",
            ));
        };
        if target.document_id != self.document_id {
            self.analysis_wait = None;
            return Err(CoreError::invalid(
                "document was replaced while waiting for processor analysis",
            ));
        }
        if let Some(error) = &self.last_analysis_error {
            return Err(CoreError::Unavailable {
                message: error.to_string(),
            });
        }
        let Some(analysis) = &self.analysis else {
            return Err(CoreError::Unavailable {
                message: "processor analysis requires a GPU device".to_string(),
            });
        };
        let mut removed_clips = Vec::new();
        let mut remaining_ends = BTreeMap::new();
        for (clip_id, end) in &target.ends {
            if self.document.document.clips.contains_key(clip_id) {
                remaining_ends.insert(*clip_id, *end);
            } else {
                removed_clips.push(*clip_id);
            }
        }
        let idle = analysis.processed_through(target.processor_id, &remaining_ends);
        Ok(json!({
            "idle": idle,
            "state": if idle { "idle" } else { "processing" },
            "target_revision": target.target_revision,
            "processor_id": target.processor_id,
            "target_clips": remaining_ends.len(),
            "removed_clips": removed_clips,
        }))
    }

    /// Render a clip's classic spectrogram to a PNG through the headless GPU.
    #[allow(clippy::too_many_arguments)]
    fn render_spectrogram_png(
        &self,
        clip_id: ClipId,
        output: PathBuf,
        time_range: Option<(f64, f64)>,
        frequency_range: Option<(f64, f64)>,
        width: u32,
        height: u32,
        db_range: Option<(f32, f32)>,
    ) -> CoreReply {
        let clip = self
            .shared
            .lock()
            .resolve_clip(clip_id)
            .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
        let analysis = self
            .analysis
            .as_ref()
            .ok_or_else(|| CoreError::Unavailable {
                message: "spectrogram rendering requires a GPU device".to_string(),
            })?;
        let request = crate::spectrogram_render::PngRenderRequest {
            clip_id,
            output,
            time_range,
            frequency_range,
            width,
            height,
            db_range,
        };
        let metadata = analysis
            .run_oneshot(move |device, queue| {
                crate::spectrogram_render::render_clip_png(device, queue, &clip, &request)
            })
            .map_err(|error| CoreError::Unavailable {
                message: format!("spectrogram render failed: {error}"),
            })?
            .map_err(|error| CoreError::invalid(format!("spectrogram render failed: {error}")))?;
        serde_json::to_value(&metadata).map_err(|error| CoreError::Unavailable {
            message: format!("could not serialize render metadata: {error}"),
        })
    }

    /// Resolve a device id, defaulting to the only device when one is present.
    fn resolve_hardware_device(&self, device_id: Option<&str>) -> Result<String, CoreError> {
        match device_id {
            Some(id) => {
                if self.hardware_params.devices.contains_key(id) {
                    Ok(id.to_string())
                } else {
                    Err(CoreError::not_found("hardware_device", id))
                }
            }
            None => {
                let mut ids = self.hardware_params.devices.keys();
                match (ids.next().cloned(), ids.next()) {
                    (Some(id), None) => Ok(id),
                    (None, _) => Err(CoreError::Unavailable {
                        message: "no hardware devices are available; enumerate hardware first"
                            .to_string(),
                    }),
                    (Some(_), Some(_)) => Err(CoreError::invalid(
                        "multiple hardware devices are available; specify device_id",
                    )),
                }
            }
        }
    }

    /// Resolve a stream index in `direction`, defaulting to the only stream.
    fn resolve_hardware_stream(
        &self,
        device_id: &str,
        direction: StreamDirection,
        stream_index: Option<usize>,
    ) -> Result<usize, CoreError> {
        let device = self
            .hardware_params
            .devices
            .get(device_id)
            .ok_or_else(|| CoreError::not_found("hardware_device", device_id))?;
        let (stream_count, label) = match direction {
            StreamDirection::Rx => (device.rx_streams.len(), "receive"),
            StreamDirection::Tx => (device.tx_streams.len(), "transmit"),
        };
        match stream_index {
            Some(index) => {
                if index < stream_count {
                    Ok(index)
                } else {
                    Err(CoreError::not_found("hardware_stream", index))
                }
            }
            None => match stream_count {
                0 => Err(CoreError::Unavailable {
                    message: format!(
                        "device {device_id:?} has no {label} streams; activate the device first"
                    ),
                }),
                1 => Ok(0),
                _ => Err(CoreError::invalid(format!(
                    "device {device_id:?} has multiple {label} streams; specify stream_index"
                ))),
            },
        }
    }

    fn validate_hardware_value(
        field: &str,
        value: f64,
        min: f64,
        max: f64,
    ) -> Result<(), CoreError> {
        if !value.is_finite() {
            return Err(CoreError::invalid(format!(
                "{field} must be a finite number"
            )));
        }
        if value < min || value > max {
            return Err(CoreError::invalid(format!(
                "{field} {value} is outside the supported range [{min}, {max}]"
            )));
        }
        Ok(())
    }

    fn configure_hardware(
        &mut self,
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        patch: HardwareStreamPatch,
    ) -> CoreReply {
        self.ensure_not_recording("change hardware configuration")?;
        let device_id = self.resolve_hardware_device(device_id.as_deref())?;
        if patch.is_empty() {
            return Err(CoreError::invalid(
                "no hardware fields were provided to configure",
            ));
        }
        if direction == StreamDirection::Tx && patch.dc_block.is_some() {
            return Err(CoreError::invalid(
                "dc_block is only supported for receive streams",
            ));
        }
        let has_stream_fields = patch.has_stream_fields();
        let HardwareStreamPatch {
            frequency,
            sample_rate,
            bandwidth,
            gains,
            sample_format,
            full_scale,
            dc_block,
            active,
        } = patch;
        let stream_index = if stream_index.is_some() || has_stream_fields {
            Some(self.resolve_hardware_stream(&device_id, direction, stream_index)?)
        } else {
            None
        };

        // Validate every field before mutating anything.
        let (info, gain_names) = if let Some(index) = stream_index {
            let device = self
                .hardware_params
                .devices
                .get(&device_id)
                .expect("device resolved above");
            match direction {
                StreamDirection::Rx => device
                    .rx_streams
                    .get(index)
                    .map(|stream| {
                        (
                            stream.capabilities().cloned(),
                            stream.gains.keys().cloned().collect::<BTreeSet<_>>(),
                        )
                    })
                    .unwrap_or_default(),
                StreamDirection::Tx => device
                    .tx_streams
                    .get(index)
                    .map(|stream| {
                        (
                            stream.capabilities().cloned(),
                            stream.gains.keys().cloned().collect::<BTreeSet<_>>(),
                        )
                    })
                    .unwrap_or_default(),
            }
        } else {
            (None, BTreeSet::new())
        };
        let mut validated_gains = Vec::new();
        if let Some(index) = stream_index {
            let info = info.as_ref();
            if let Some(value) = frequency {
                if let Some(info) = info {
                    Self::validate_hardware_value(
                        "frequency",
                        value,
                        info.frequency_min,
                        info.frequency_max,
                    )?;
                } else if !value.is_finite() {
                    return Err(CoreError::invalid("frequency must be a finite number"));
                }
            }
            if let Some(value) = sample_rate {
                if let Some(info) = info {
                    Self::validate_hardware_value(
                        "sample_rate",
                        value,
                        info.sample_rate_min,
                        info.sample_rate_max,
                    )?;
                } else if !value.is_finite() || value <= 0.0 {
                    return Err(CoreError::invalid(
                        "sample_rate must be a finite positive number",
                    ));
                }
            }
            if let Some(value) = bandwidth {
                if let Some(info) = info {
                    Self::validate_hardware_value(
                        "bandwidth",
                        value,
                        info.bandwidth_min,
                        info.bandwidth_max,
                    )?;
                } else if !value.is_finite() || value <= 0.0 {
                    return Err(CoreError::invalid(
                        "bandwidth must be a finite positive number",
                    ));
                }
            }
            if let Some(gains) = &gains {
                for (name, value) in gains {
                    if !gain_names.contains(name) {
                        return Err(CoreError::invalid(format!(
                            "unsupported gain {name:?} for device {device_id:?} \
                             stream {index}"
                        )));
                    }
                    if let Some(range) = info.and_then(|info| info.gains.get(name)) {
                        Self::validate_hardware_value(
                            &format!("gain {name:?}"),
                            *value,
                            range.min,
                            range.max,
                        )?;
                    } else if !value.is_finite() {
                        return Err(CoreError::invalid(format!(
                            "gain {name:?} must be a finite number"
                        )));
                    }
                    validated_gains.push((name.clone(), *value));
                }
            }
            if let Some(format) = sample_format
                && let Some(info) = info
                && !info.available_sample_formats.is_empty()
                && !info.available_sample_formats.contains(&format)
            {
                return Err(CoreError::invalid(format!(
                    "sample format {} is not available on device {device_id:?} \
                     stream {index}",
                    format.as_str()
                )));
            }
            if let Some(value) = full_scale
                && (!value.is_finite() || value <= 0.0)
            {
                return Err(CoreError::invalid(
                    "full_scale must be a finite positive number",
                ));
            }
        }

        if stream_index.is_none() && active == Some(true) {
            self.seed_hardware_params_from_state();
        }
        let device = self
            .hardware_params
            .devices
            .get_mut(&device_id)
            .expect("device resolved above");
        if let Some(index) = stream_index {
            let device_was_active = device.active;
            if active == Some(true) {
                device.active = true;
            }
            let mut reset_device_state = false;
            match direction {
                StreamDirection::Rx => {
                    let stream = &mut device.rx_streams[index];
                    if let Some(value) = frequency {
                        stream.frequency = Some(value);
                    }
                    if let Some(value) = sample_rate {
                        stream.sample_rate = Some(value);
                    }
                    if let Some(value) = bandwidth {
                        stream.bandwidth = Some(value);
                    }
                    if let Some(format) = sample_format {
                        let format_changed = stream.sample_format != Some(format);
                        let (native_format, native_full_scale) = stream
                            .capabilities()
                            .map(|info| (info.native_sample_format, info.native_full_scale))
                            .unwrap_or((None, None));
                        stream.sample_format = Some(format);
                        if format_changed && full_scale.is_none() {
                            stream.full_scale = Some(effective_full_scale(
                                format,
                                None,
                                native_format,
                                native_full_scale,
                            ));
                        }
                    }
                    if let Some(value) = full_scale {
                        stream.full_scale = Some(value);
                    }
                    if let Some(value) = dc_block {
                        stream.dc_block = value;
                    }
                    for (name, value) in validated_gains {
                        if let Some(gain) = stream.gains.get_mut(&name) {
                            *gain = value;
                        }
                    }
                    if let Some(active) = active {
                        let changed = stream.active != active
                            || matches!(stream.runtime.state, HardwareStreamState::Error(_));
                        stream.active = active;
                        if changed {
                            stream.runtime.state = HardwareStreamState::Inactive;
                            stream.runtime.reconfiguring = false;
                            reset_device_state = !device_was_active && active;
                        }
                    }
                }
                StreamDirection::Tx => {
                    let stream = &mut device.tx_streams[index];
                    if let Some(value) = frequency {
                        stream.frequency = Some(value);
                    }
                    if let Some(value) = sample_rate {
                        stream.sample_rate = Some(value);
                    }
                    if let Some(value) = bandwidth {
                        stream.bandwidth = Some(value);
                    }
                    if let Some(format) = sample_format {
                        let format_changed = stream.sample_format != Some(format);
                        let (native_format, native_full_scale) = stream
                            .capabilities()
                            .map(|info| (info.native_sample_format, info.native_full_scale))
                            .unwrap_or((None, None));
                        stream.sample_format = Some(format);
                        if format_changed && full_scale.is_none() {
                            stream.full_scale = Some(effective_full_scale(
                                format,
                                None,
                                native_format,
                                native_full_scale,
                            ));
                        }
                    }
                    if let Some(value) = full_scale {
                        stream.full_scale = Some(value);
                    }
                    for (name, value) in validated_gains {
                        if let Some(gain) = stream.gains.get_mut(&name) {
                            *gain = value;
                        }
                    }
                    if let Some(active) = active {
                        let changed = stream.active != active
                            || matches!(stream.runtime.state, HardwareStreamState::Error(_));
                        stream.active = active;
                        if changed {
                            stream.runtime.state = HardwareStreamState::Inactive;
                            stream.runtime.reconfiguring = false;
                            reset_device_state = !device_was_active && active;
                        }
                    }
                }
            }
            if reset_device_state {
                device.state = HardwareDeviceState::Inactive;
            }
        } else if let Some(active) = active {
            // No stream fields or index: the flag targets the device.
            let changed =
                device.active != active || matches!(device.state, HardwareDeviceState::Error(_));
            device.active = active;
            if changed {
                device.state = HardwareDeviceState::Inactive;
            }
            if !active {
                for stream in &mut device.rx_streams {
                    stream.active = false;
                    stream.runtime.state = HardwareStreamState::Inactive;
                    stream.runtime.reconfiguring = false;
                }
                for stream in &mut device.tx_streams {
                    stream.active = false;
                    stream.runtime.state = HardwareStreamState::Inactive;
                    stream.runtime.reconfiguring = false;
                }
            }
        }
        self.sync_and_persist_state(true);

        Ok(self.hardware_state_json())
    }

    fn set_hardware_active(
        &mut self,
        direction: StreamDirection,
        device_id: Option<String>,
        stream_index: Option<usize>,
        active: bool,
    ) -> CoreReply {
        self.ensure_not_recording("change hardware stream state")?;
        let device_id = self.resolve_hardware_device(device_id.as_deref())?;
        if stream_index.is_none() && active {
            self.seed_hardware_params_from_state();
        }
        if let Some(stream_index) = stream_index {
            let index = self.resolve_hardware_stream(&device_id, direction, Some(stream_index))?;
            let device = self
                .hardware_params
                .devices
                .get_mut(&device_id)
                .expect("device resolved above");
            let device_was_active = device.active;
            if active {
                device.active = true;
            }
            let mut reset_device_state = false;
            match direction {
                StreamDirection::Rx => {
                    let stream = &mut device.rx_streams[index];
                    let changed = stream.active != active
                        || matches!(stream.runtime.state, HardwareStreamState::Error(_));
                    stream.active = active;
                    if changed {
                        stream.runtime.state = HardwareStreamState::Inactive;
                        stream.runtime.reconfiguring = false;
                        reset_device_state = !device_was_active && active;
                    }
                }
                StreamDirection::Tx => {
                    let stream = &mut device.tx_streams[index];
                    let changed = stream.active != active
                        || matches!(stream.runtime.state, HardwareStreamState::Error(_));
                    stream.active = active;
                    if changed {
                        stream.runtime.state = HardwareStreamState::Inactive;
                        stream.runtime.reconfiguring = false;
                        reset_device_state = !device_was_active && active;
                    }
                }
            }
            if reset_device_state {
                device.state = HardwareDeviceState::Inactive;
            }
        } else {
            let device = self
                .hardware_params
                .devices
                .get_mut(&device_id)
                .expect("device resolved above");
            let changed =
                device.active != active || matches!(device.state, HardwareDeviceState::Error(_));
            device.active = active;
            if changed {
                device.state = HardwareDeviceState::Inactive;
            }
            if !active {
                for stream in &mut device.rx_streams {
                    stream.active = false;
                    stream.runtime.state = HardwareStreamState::Inactive;
                    stream.runtime.reconfiguring = false;
                }
                for stream in &mut device.tx_streams {
                    stream.active = false;
                    stream.runtime.state = HardwareStreamState::Inactive;
                    stream.runtime.reconfiguring = false;
                }
            }
        }
        self.sync_and_persist_state(true);
        Ok(self.hardware_state_json())
    }

    /// Apply one typed GUI hardware edit through the same validation and
    /// defaulting path as the hardware commands.
    pub fn apply_hardware_edit(&mut self, edit: HardwareEditIntent) -> Result<(), CoreError> {
        match edit {
            HardwareEditIntent::Configure {
                direction,
                device_id,
                stream_index,
                patch,
            } => self
                .configure_hardware(direction, device_id, stream_index, patch)
                .map(|_| ()),
            HardwareEditIntent::SetActive {
                direction,
                device_id,
                stream_index,
                active,
            } => self
                .set_hardware_active(direction, device_id, stream_index, active)
                .map(|_| ()),
            HardwareEditIntent::Enumerate => {
                self.ensure_not_recording("enumerate hardware")?;
                self.hardware_params.enumerate = true;
                Ok(())
            }
        }
    }

    fn start_recording_command(&mut self) -> CoreReply {
        if self.is_recording() {
            return Err(CoreError::invalid("a recording is already in progress"));
        }
        let recording_id = self.start_recording();
        self.agent_transport = true;
        self.transport_token = self.transport_token.wrapping_add(1);
        Ok(json!({
            "recording_id": recording_id,
            "playhead": self.playhead,
            "transport_token": self.transport_token,
        }))
    }

    fn stop_recording_command(
        &mut self,
        name: Option<String>,
        path: Option<PathBuf>,
        requested_recording: Option<RecordingId>,
    ) -> CoreReply {
        let active_recording = match self.playback_state.as_ref().map(|state| &state.action) {
            Some(PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id)) => Some(*id),
            Some(PlaybackAction::Play) | None => None,
        };

        match (active_recording, requested_recording) {
            (Some(active), Some(requested)) if active != requested => {
                // A newer transport action owns the core; do not tear it down.
                let mut value = self.playback_json();
                value["stopped"] = json!(false);
                value["recording_id"] = json!(requested);
                value["active_recording_id"] = json!(active);
                return Ok(value);
            }
            (None, Some(requested)) => {
                // The job's recording was stopped externally (for example by
                // the GUI Stop button). Return the clips it finalized so the
                // caller still learns their ids.
                if let Some((stopped_id, clip_ids)) = self.last_stopped_recording.take()
                    && stopped_id == requested
                {
                    return self.recording_result(requested, &clip_ids, name, path);
                }
                return Err(CoreError::invalid(format!(
                    "recording {requested} is not in progress"
                )));
            }
            (None, None) => {
                return Err(CoreError::invalid("no recording is in progress"));
            }
            _ => {}
        }

        let recording_id = active_recording.expect("matched an active recording above");
        self.stop();
        let mut clip_ids = match self.last_stopped_recording.take() {
            Some((stopped_id, clip_ids)) if stopped_id == recording_id => clip_ids,
            _ => Vec::new(),
        };
        clip_ids.sort_unstable();
        self.recording_result(recording_id, &clip_ids, name, path)
    }

    /// Apply an optional name, optionally save, and describe one finalized
    /// recording's clips. Shared by the normal stop and the external-stop
    /// salvage path.
    fn recording_result(
        &mut self,
        recording_id: RecordingId,
        clip_ids: &[ClipId],
        name: Option<String>,
        path: Option<PathBuf>,
    ) -> CoreReply {
        let mut renamed = false;
        if let Some(name) = &name {
            let mut state = self.shared.lock();
            for (index, clip_id) in clip_ids.iter().enumerate() {
                let Some(clip) = state.document.clips.get(clip_id) else {
                    continue;
                };
                let value = if clip_ids.len() == 1 {
                    name.clone()
                } else {
                    format!("{name} {}", index + 1)
                };
                let mut descriptor = clip.descriptor.clone();
                descriptor.name = value;
                if state.update_clip_descriptor(*clip_id, descriptor) == Some(true) {
                    renamed = true;
                }
            }
        }
        if renamed {
            self.finish_state_change(true);
        }

        let mut clips = Vec::new();
        let mut start_time: Option<f64> = None;
        let mut end_time: Option<f64> = None;
        {
            let state = self.shared.lock();
            for clip_id in clip_ids {
                let Some(clip) = state.document.clips.get(clip_id) else {
                    continue;
                };
                let start = clip.descriptor.time(clip.chunks.start_index() as f64);
                let end = clip.descriptor.time(clip.chunks.end_index() as f64);
                start_time = Some(start_time.map_or(start, |value| value.min(start)));
                end_time = Some(end_time.map_or(end, |value| value.max(end)));
                clips.push(clip_json_from_state(&state, *clip_id, clip, false));
            }
        }

        let saved = path
            .as_ref()
            .map(|path| {
                self.save_document(path)
                    .map(|()| path.display().to_string())
            })
            .transpose()?;

        Ok(json!({
            "recording_id": recording_id,
            "clips": clips,
            "start_time": start_time,
            "end_time": end_time,
            "duration_seconds": match (start_time, end_time) {
                (Some(start), Some(end)) => Some(end - start),
                _ => None,
            },
            "saved": saved,
            "stopped": true,
        }))
    }

    fn set_processor(&mut self, processor_id: Option<ProcessorId>, patch: Value) -> CoreReply {
        #[derive(Deserialize, Default)]
        #[serde(default)]
        struct ProcessorPatch {
            name: Option<String>,
            enabled: Option<bool>,
            // An omitted field is `None` (leave the association unchanged) while
            // an explicit JSON `null` deserializes to `Some(None)` (clear it).
            #[serde(deserialize_with = "deserialize_optional_clip")]
            associated_clip: Option<Option<ClipId>>,
            #[serde(deserialize_with = "deserialize_optional_f64")]
            start_time: Option<Option<f64>>,
            #[serde(deserialize_with = "deserialize_optional_f64")]
            end_time: Option<Option<f64>>,
            processor_type: Option<String>,
        }
        let patch: ProcessorPatch = serde_json::from_value(patch)
            .map_err(|error| CoreError::invalid(format!("invalid processor patch: {error}")))?;

        for (field, value) in [
            ("start_time", patch.start_time),
            ("end_time", patch.end_time),
        ] {
            if let Some(Some(value)) = value
                && !value.is_finite()
            {
                return Err(CoreError::invalid(format!(
                    "{field} must be a finite number"
                )));
            }
        }

        self.mirror_controls_to_state();
        let continuous_start_time = self.loop_enabled.then_some(self.playhead);
        let (processor_id, changed, processor) = {
            let mut state = self.shared.lock();
            if let Some(Some(clip_id)) = patch.associated_clip
                && !state.document.clips.contains_key(&clip_id)
            {
                return Err(CoreError::not_found("clip", clip_id));
            }
            let before_document = state.document.clone();
            let mut created = false;
            let processor_id = match processor_id {
                Some(id) => {
                    if !state.document.processors.contains_key(&id) {
                        return Err(CoreError::not_found("processor", id));
                    }
                    id
                }
                None => {
                    let requested = patch.processor_type.as_deref().unwrap_or("FM Demodulator");
                    let parameters = SpecificProcessorParameters::from_name_or_key(requested)
                        .ok_or_else(|| {
                            CoreError::invalid(format!("unknown processor type {requested:?}"))
                        })?;
                    created = true;
                    let start_time = match patch.start_time {
                        Some(value) => value,
                        None => self.loop_enabled.then_some(self.playhead),
                    };
                    state.add_processor(ProcessorParameters {
                        name: patch.name.clone().unwrap_or_default(),
                        enabled: patch.enabled.unwrap_or(true),
                        specific_parameters: parameters,
                        associated_clip: patch.associated_clip.flatten(),
                        start_time,
                        end_time: patch.end_time.flatten(),
                    })
                }
            };

            let mut changed = created;
            let processor = if created {
                processor_json(
                    processor_id,
                    &state
                        .document
                        .processors
                        .get(&processor_id)
                        .unwrap()
                        .parameters,
                )
            } else {
                let before_parameters = state
                    .document
                    .processors
                    .get(&processor_id)
                    .unwrap()
                    .parameters
                    .clone();
                let mut parameters = before_parameters.clone();
                if let Some(name) = patch.name {
                    if parameters.name != name {
                        changed = true;
                    }
                    parameters.name = name;
                }
                if let Some(enabled) = patch.enabled {
                    if parameters.enabled != enabled {
                        changed = true;
                    }
                    parameters.enabled = enabled;
                }
                if let Some(associated) = patch.associated_clip {
                    if parameters.associated_clip != associated {
                        changed = true;
                    }
                    parameters.associated_clip = associated;
                }
                if let Some(start_time) = patch.start_time {
                    if parameters.start_time != start_time {
                        changed = true;
                    }
                    parameters.start_time = start_time;
                }
                if let Some(end_time) = patch.end_time {
                    if parameters.end_time != end_time {
                        changed = true;
                    }
                    parameters.end_time = end_time;
                }
                if patch.start_time.is_none()
                    && before_parameters.start_time == parameters.start_time
                    && before_parameters.end_time == parameters.end_time
                    && before_parameters.invalidates_processing_state(&parameters)
                    && let Some(start_time) = continuous_start_time
                {
                    parameters.start_time = Some(start_time);
                    changed = true;
                }
                if changed {
                    let _ = state.set_processor_parameters(processor_id, parameters);
                }
                processor_json(
                    processor_id,
                    &state
                        .document
                        .processors
                        .get(&processor_id)
                        .unwrap()
                        .parameters,
                )
            };
            if changed {
                state.history.record_before(before_document);
            }
            (processor_id, changed, processor)
        };

        if changed {
            self.finish_state_change(true);
        }
        Ok(json!({
            "processor_id": processor_id,
            "processor": processor,
        }))
    }

    // ------------------------------------------------------------------
    // Snapshots
    // ------------------------------------------------------------------

    /// Whether processor analysis is running. A worker failure disables
    /// processing until the document (and therefore `Analysis`) is reset.
    pub fn analysis_status_json(&self) -> Value {
        match &self.last_analysis_error {
            None => json!({ "status": "running" }),
            Some(AnalysisError::Unavailable { message }) => json!({
                "status": "unavailable",
                "error": message,
            }),
            Some(error) => json!({
                "status": "failed",
                "error": error.to_string(),
            }),
        }
    }

    pub fn playback_json(&self) -> Value {
        let (state, looping) = match &self.playback_state {
            None => ("stopped", false),
            Some(state) => {
                let name = match state.action {
                    PlaybackAction::Play => "playing",
                    PlaybackAction::Record(_) => "recording",
                    PlaybackAction::PlayAndRecord(_) => "playing_and_recording",
                };
                (name, state.r#loop)
            }
        };
        json!({
            "state": state,
            "loop": looping,
            "playhead": self.playhead,
        })
    }

    pub fn hardware_state_json(&self) -> Value {
        let device_names = minimal_device_names(&self.hardware_params.devices);
        let devices: Vec<Value> = self
            .hardware_params
            .devices
            .iter()
            .map(|(id, device)| {
                let streams: Vec<Value> = device
                    .rx_streams
                    .iter()
                    .enumerate()
                    .map(|(index, stream)| {
                        let capabilities = stream.capabilities();
                        let selected_format = stream.sample_format;
                        let full_scale = selected_format.map(|format| {
                            effective_full_scale(
                                format,
                                stream.full_scale,
                                capabilities.and_then(|info| info.native_sample_format),
                                capabilities.and_then(|info| info.native_full_scale),
                            )
                        });
                        json!({
                            "index": index,
                            "active": stream.active,
                            "state": serde_json::to_value(&stream.runtime.state)
                                .unwrap_or(Value::Null),
                            "reconfiguring": stream.runtime.reconfiguring,
                            "capabilities": serde_json::to_value(&stream.runtime.capabilities)
                                .unwrap_or(Value::Null),
                            "sample_rate": stream.sample_rate,
                            "frequency": stream.frequency,
                            "bandwidth": stream.bandwidth,
                            "gains": stream.gains,
                            "sample_format": selected_format.map(IqSampleFormat::as_str),
                            "full_scale": full_scale,
                            "dc_block": stream.dc_block,
                        })
                    })
                    .collect();
                let tx_streams: Vec<Value> = device
                    .tx_streams
                    .iter()
                    .enumerate()
                    .map(|(index, stream)| {
                        let capabilities = stream.capabilities();
                        let selected_format = stream.sample_format;
                        let full_scale = selected_format.map(|format| {
                            effective_full_scale(
                                format,
                                stream.full_scale,
                                capabilities.and_then(|info| info.native_sample_format),
                                capabilities.and_then(|info| info.native_full_scale),
                            )
                        });
                        json!({
                            "index": index,
                            "active": stream.active,
                            "state": serde_json::to_value(&stream.runtime.state)
                                .unwrap_or(Value::Null),
                            "reconfiguring": stream.runtime.reconfiguring,
                            "capabilities": serde_json::to_value(&stream.runtime.capabilities)
                                .unwrap_or(Value::Null),
                            "sample_rate": stream.sample_rate,
                            "frequency": stream.frequency,
                            "bandwidth": stream.bandwidth,
                            "gains": stream.gains,
                            "sample_format": selected_format.map(IqSampleFormat::as_str),
                            "full_scale": full_scale,
                        })
                    })
                    .collect();
                json!({
                    "id": id,
                    "name": device_names.get(id).cloned().unwrap_or_else(|| id.clone()),
                    "device_type": device.info.device_type,
                    "product": device.info.product,
                    "serial": device.info.serial,
                    "active": device.active,
                    "state": serde_json::to_value(&device.state).unwrap_or(Value::Null),
                    "rx_streams": streams,
                    "tx_streams": tx_streams,
                })
            })
            .collect();

        let active_streams: Vec<Value> = self
            .last_active_streams
            .iter()
            .map(|(stream_id, descriptor)| {
                json!({
                    "stream_id": stream_id,
                    "device_id": descriptor.device_id,
                    "stream_index": descriptor.stream_index,
                    "frequency": descriptor.frequency,
                    "sample_rate": descriptor.sample_rate,
                    "chunk_size": descriptor.chunk_size,
                })
            })
            .collect();

        json!({
            "devices": devices,
            "active_streams": active_streams,
            "last_error": self.last_hardware_error,
        })
    }

    pub fn clips_json(&self) -> Vec<Value> {
        let state = self.shared.lock();
        let active = state.active_clips();
        state
            .document
            .clips
            .iter()
            .map(|(clip_id, clip)| {
                clip_json_from_state(&state, *clip_id, clip, active.contains(clip_id))
            })
            .collect()
    }

    pub fn processors_json(&self) -> Vec<Value> {
        let state = self.shared.lock();
        state
            .document
            .processors
            .iter()
            .map(|(processor_id, entry)| processor_json(*processor_id, &entry.parameters))
            .collect()
    }

    pub fn document_state_json(&self) -> Value {
        json!({
            "document_id": self.document_id,
            "clips": self.clips_json(),
            "processors": self.processors_json(),
            "spectrogram_targets": {
                "target_bin_width_hz": self.document.spectrogram_targets.target_bin_width,
                "averaging_count": self.document.spectrogram_targets.averaging_count,
            },
            "playback": self.playback_json(),
            "can_undo": self.can_undo(),
            "can_redo": self.can_redo(),
            "clipboard_clip_count": self.clipboard.clip_count(),
        })
    }

    pub fn app_status_json(&self) -> Value {
        json!({
            "mode": self.mode.as_str(),
            "document_id": self.document_id,
            "document": {
                "clip_count": self.document.document.clips.len(),
                "processor_count": self.document.document.processors.len(),
            },
            "playback": self.playback_json(),
            "hardware": self.hardware_state_json(),
            "analysis": self.analysis_status_json(),
            "preferences": preferences_json(&self.preferences),
            "running_jobs": [],
            "shutdown_requested": self.shutdown_requested,
        })
    }
}

fn clip_sample_format(
    state: &CoreState,
    clip: &crate::document::Clip,
) -> (Option<&'static str>, Option<f64>) {
    match clip
        .chunks
        .front()
        .and_then(|chunk_id| state.chunks.get(state.document_id, *chunk_id))
    {
        Some(chunk) => (Some(chunk.format().as_str()), Some(chunk.full_scale())),
        None => (None, None),
    }
}

fn clip_json_from_state(
    state: &CoreState,
    clip_id: ClipId,
    clip: &crate::document::Clip,
    active: bool,
) -> Value {
    let (format, full_scale) = clip_sample_format(state, clip);
    clip_json(clip_id, clip, active, format, full_scale)
}

fn clip_json(
    clip_id: ClipId,
    clip: &crate::document::Clip,
    active: bool,
    sample_format: Option<&'static str>,
    full_scale: Option<f64>,
) -> Value {
    let descriptor = &clip.descriptor;
    json!({
        "clip_id": clip_id,
        "name": descriptor.name,
        "direction": descriptor.direction.as_str(),
        "frequency": descriptor.frequency,
        "sample_rate": descriptor.sample_rate,
        "reference_time": descriptor.reference_time,
        "chunk_size": descriptor.chunk_size,
        "fft_size": descriptor.fft_size,
        "averaging_count": descriptor.averaging_count,
        "chunk_count": clip.chunks.len(),
        "start_time": descriptor.time(clip.chunks.start_index() as f64),
        "end_time": descriptor.time(clip.chunks.end_index() as f64),
        "active": active,
        "sample_format": sample_format,
        "full_scale": full_scale,
    })
}

fn optional_range_json(range: Option<(f64, f64)>) -> Value {
    match range {
        Some((low, high)) => json!([low, high]),
        None => Value::Null,
    }
}

fn processor_json(processor_id: ProcessorId, parameters: &ProcessorParameters) -> Value {
    json!({
        "processor_id": processor_id,
        "name": parameters.display_title(),
        "enabled": parameters.enabled,
        "type": parameters.specific_parameters.type_name(),
        "associated_clip": parameters.associated_clip,
        "start_time": parameters.start_time,
        "end_time": parameters.end_time,
    })
}

pub fn preferences_json(preferences: &Preferences) -> Value {
    json!({
        "version": preferences.version,
        "spectrogram": {
            "target_bin_width_hz": preferences.spectrogram.target_bin_width_hz,
            "averaging_count": preferences.spectrogram.averaging_count,
            "retained_row_mb_per_s_per_msps":
                retained_row_mb_per_s_per_msps(preferences.spectrogram.averaging_count),
        },
        "processor_target_bin_width_hz": preferences.effective_processor_target_bin_width_hz(),
        "processing_batch_target_ms": preferences.effective_processing_batch_target_ms(),
        "continuous_recording_duration_seconds":
            preferences.effective_continuous_recording_duration_seconds(),
        "continuous_recording_duration_bounds_seconds": {
            "min": crate::preferences::MIN_CONTINUOUS_RECORDING_DURATION_SECONDS,
            "max": crate::preferences::MAX_CONTINUOUS_RECORDING_DURATION_SECONDS,
        },
        "processing_batch_target_bounds_ms": {
            "min": crate::preferences::MIN_PROCESSING_BATCH_TARGET_MS,
            "max": crate::preferences::MAX_PROCESSING_BATCH_TARGET_MS,
        },
        "transmit_buffer_size_ms": preferences.effective_transmit_buffer_size_ms(),
        "transmit_buffer_size_bounds_ms": {
            "min": crate::preferences::MIN_TRANSMIT_BUFFER_SIZE_MS,
            "max": crate::preferences::MAX_TRANSMIT_BUFFER_SIZE_MS,
        },
    })
}

/// Deserialize `associated_clip` so that an explicit JSON `null` becomes
/// `Some(None)` (clear the association), while an omitted field stays `None`
/// (leave it unchanged). A plain `Option<Option<ClipId>>` cannot tell the two
/// apart because serde maps both to the outer `None`.
fn deserialize_optional_clip<'de, D>(deserializer: D) -> Result<Option<Option<ClipId>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<ClipId>::deserialize(deserializer).map(Some)
}

fn deserialize_optional_f64<'de, D>(deserializer: D) -> Result<Option<Option<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<f64>::deserialize(deserializer).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::AnalysisError;
    use crate::hardware::SyntheticSource;

    fn test_descriptor(name: &str, reference_time: f64) -> crate::document::ClipDescriptor {
        crate::document::ClipDescriptor {
            name: name.to_string(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn insert_descriptor(core: &mut Core, descriptor: crate::document::ClipDescriptor) -> ClipId {
        let clip_id = core.shared.lock().insert_clip_data(ClipData {
            descriptor,
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        });
        core.refresh_view();
        clip_id
    }

    fn gpu_core(source: Option<Box<dyn SignalSource>>) -> Option<Core> {
        let analysis = Analysis::new().ok()?;
        Some(Core::new(
            AppMode::Headless,
            source,
            Some(analysis),
            None,
            None,
        ))
    }

    #[test]
    fn timed_out_command_is_cancelled_before_the_owner_runs_it() {
        let (sender, receiver) = mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut core = Core::without_gpu(None);

        let error = handle
            .call_with_timeout(CoreCommand::DocumentNew, Duration::from_millis(20))
            .unwrap_err();
        match error {
            CoreError::Unavailable { message } => assert!(
                message.contains("cancelled before execution"),
                "unexpected message: {message}"
            ),
            other => panic!("expected Unavailable, got {other:?}"),
        }

        // The owner drains after the caller gave up: the job must be skipped.
        assert_eq!(drain_commands(&receiver, &mut core), 0);
        assert!(core.document.document.clips.is_empty());
    }

    #[test]
    fn timed_out_command_already_running_reports_outcome_unknown() {
        let (sender, receiver) = mpsc::channel();
        let handle = CoreHandle::new(sender);
        let owner = std::thread::spawn(move || {
            let job = receiver.recv().unwrap();
            // Claim the job first, as the owner does before executing.
            job.state.store(JOB_RUNNING, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(60));
            let mut core = Core::without_gpu(None);
            let reply = core.execute(job.command);
            let _ = job.reply.send(reply);
        });

        let error = handle
            .call_with_timeout(CoreCommand::DocumentNew, Duration::from_millis(10))
            .unwrap_err();
        match error {
            CoreError::Unavailable { message } => assert!(
                message.contains("outcome unknown"),
                "unexpected message: {message}"
            ),
            other => panic!("expected Unavailable, got {other:?}"),
        }
        owner.join().unwrap();
    }

    #[test]
    fn analysis_failure_is_reported_in_app_status() {
        let mut core = Core::without_gpu(None);
        assert_eq!(core.app_status_json()["analysis"]["status"], "running");

        core.last_analysis_error = Some(AnalysisError::WorkerPanicked {
            message: "wgpu validation failed".to_string(),
        });
        let status = core.app_status_json();
        assert_eq!(status["analysis"]["status"], "failed");
        assert!(
            status["analysis"]["error"]
                .as_str()
                .unwrap()
                .contains("wgpu validation failed")
        );
    }

    #[test]
    fn unavailable_gpu_is_reported_as_unavailable_analysis() {
        let mut core = Core::without_gpu(None);
        core.mark_analysis_unavailable("no GPU adapter available for headless mode");

        let status = core.app_status_json();
        assert_eq!(status["analysis"]["status"], "unavailable");
        assert!(
            status["analysis"]["error"]
                .as_str()
                .unwrap()
                .contains("no GPU adapter")
        );

        // The core must keep ticking without an analysis pipeline.
        core.tick();
        assert_eq!(core.app_status_json()["analysis"]["status"], "unavailable");
    }

    #[test]
    fn synthetic_tick_records_chunks_from_one_stream() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::new(256)))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        let _recording = core.start_recording();
        let start = core.prev_time;
        // Capture and processing run on their own threads, so tick until the
        // background capture has delivered its first clip chunk.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut tick = 0;
        while core.document.document.clips.is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the synthetic source did not create a clip"
            );
            tick += 1;
            core.tick_at(start + chrono::Duration::milliseconds(5 * tick));
            std::thread::sleep(Duration::from_millis(5));
        }
        core.stop();

        let clips: Vec<_> = core.document.document.clips.values().collect();
        assert_eq!(
            clips.len(),
            1,
            "the synthetic source should create one clip"
        );
        assert_eq!(
            clips[0].descriptor.sample_rate,
            SyntheticSource::SAMPLE_RATE
        );
        assert_eq!(
            clips[0].descriptor.chunk_size, 32_768,
            "capture rechunks samples to the nearest power of two for 15 ms"
        );
        assert!(!clips[0].chunks.is_empty());
        assert_eq!(clips[0].descriptor.name, "Clip 1");
        let state = core.shared.lock();
        let first_chunk_id = *clips[0].chunks.front().unwrap();
        assert_eq!(
            state
                .chunks
                .get(state.document_id, first_chunk_id)
                .unwrap()
                .len(),
            32_768
        );
    }

    #[test]
    fn coordinator_advances_the_playhead_without_core_ticks() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::realtime()))) else {
            eprintln!("no GPU adapter, skipping coordinator playhead test");
            return;
        };
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        }));
        std::thread::sleep(Duration::from_millis(150));
        let independent = core.shared.lock().playhead;
        assert!(
            independent > 0.05,
            "coordinator should advance playback independently, got {independent}"
        );
        // Core has not ticked yet; it reads the coordinator's playhead when it
        // refreshes its frame snapshot.
        core.tick();
        assert!(
            core.playhead >= independent,
            "core snapshot {} should reflect coordinator playhead {independent}",
            core.playhead
        );
        core.set_playback_state(None);
        core.analysis.as_mut().unwrap().shutdown_worker();
    }

    fn gain_map(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), *value))
            .collect()
    }

    #[test]
    fn hardware_configure_updates_the_synthetic_stream() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();

        let state = core
            .execute(CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: Some(110_000_000.0),
                sample_rate: Some(20_000_000.0),
                bandwidth: Some(20_000_000.0),
                gains: Some(gain_map(&[("LNA", 24.0), ("VGA", 30.0), ("AMP", 10.0)])),
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: Some(true),
            })
            .unwrap();

        let stream = &state["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 110_000_000.0);
        assert_eq!(stream["sample_rate"], 20_000_000.0);
        assert_eq!(stream["bandwidth"], 20_000_000.0);
        assert_eq!(stream["gains"]["LNA"], 24.0);
        assert_eq!(stream["gains"]["VGA"], 30.0);
        assert_eq!(stream["gains"]["AMP"], 10.0);
        assert_eq!(stream["active"], true);
        assert_eq!(stream["state"], "active");
        assert_eq!(stream["reconfiguring"], false);
        assert_eq!(stream["capabilities"]["native_sample_format"], "f32");

        // The next tick applies the configuration to the emitted descriptor.
        core.tick();
        assert_eq!(core.last_active_streams[0].1.frequency, 110_000_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 20_000_000.0);

        // Deactivating the requested stream keeps the cached capabilities so
        // the UI can keep showing requested controls.
        let state = core
            .execute(CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: None,
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: Some(false),
            })
            .unwrap();
        let stream = &state["devices"][0]["rx_streams"][0];
        assert_eq!(stream["active"], false);
        assert_eq!(stream["state"], "inactive");
        assert!(stream["capabilities"].is_object());
    }

    #[test]
    fn hardware_configure_validation_leaves_state_unchanged() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();
        core.execute(CoreCommand::HardwareConfigure {
            direction: StreamDirection::Rx,
            device_id: None,
            stream_index: Some(0),
            frequency: Some(110_000_000.0),
            sample_rate: Some(20_000_000.0),
            bandwidth: Some(20_000_000.0),
            gains: Some(gain_map(&[("LNA", 24.0)])),
            sample_format: None,
            full_scale: None,
            dc_block: None,
            active: Some(true),
        })
        .unwrap();
        let before = core.hardware_state_json();

        let attempts = [
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: Some("missing-device".to_string()),
                stream_index: None,
                frequency: Some(110_000_000.0),
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(9),
                frequency: Some(110_000_000.0),
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: None,
                sample_rate: None,
                bandwidth: None,
                gains: Some(gain_map(&[("NOT_A_GAIN", 1.0)])),
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: Some(1.0e12),
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: None,
                sample_rate: Some(0.0),
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                frequency: None,
                sample_rate: None,
                bandwidth: None,
                gains: Some(gain_map(&[("LNA", 100.0)])),
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
            CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: None,
                frequency: None,
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            },
        ];

        for (index, command) in attempts.into_iter().enumerate() {
            let result = core.execute(command);
            assert!(
                matches!(
                    result,
                    Err(CoreError::InvalidArgument { .. })
                        | Err(CoreError::NotFound { .. })
                        | Err(CoreError::Unavailable { .. })
                ),
                "attempt {index} did not return a structured error: {result:?}"
            );
            assert_eq!(
                core.hardware_state_json(),
                before,
                "attempt {index} mutated hardware state"
            );
        }
    }

    #[test]
    fn hardware_set_active_toggles_a_stream() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();
        assert_eq!(core.last_active_streams.len(), 1);

        let state = core
            .execute(CoreCommand::HardwareSetActive {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                active: false,
            })
            .unwrap();
        assert_eq!(state["devices"][0]["rx_streams"][0]["active"], false);
        core.tick();
        assert!(core.last_active_streams.is_empty());

        let state = core
            .execute(CoreCommand::HardwareSetActive {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: Some(0),
                active: true,
            })
            .unwrap();
        assert_eq!(state["devices"][0]["rx_streams"][0]["active"], true);
        core.tick();
        assert_eq!(core.last_active_streams.len(), 1);
    }

    #[test]
    fn hardware_tx_streams_configure_activate_and_validate() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();

        let state = core.hardware_state_json();
        let tx = &state["devices"][0]["tx_streams"][0];
        assert_eq!(tx["active"], false);
        assert_eq!(tx["state"], "inactive");
        assert_eq!(tx["frequency"], SyntheticSource::FREQUENCY);
        assert_eq!(tx["sample_rate"], SyntheticSource::SAMPLE_RATE);
        assert_eq!(tx["capabilities"]["native_sample_format"], "f32");
        assert_eq!(tx["gains"]["LNA"], 16.0);

        core.execute(CoreCommand::HardwareConfigure {
            direction: StreamDirection::Tx,
            device_id: None,
            stream_index: Some(0),
            frequency: Some(104_900_000.0),
            sample_rate: Some(1_500_000.0),
            bandwidth: Some(1_000_000.0),
            gains: Some(gain_map(&[("AMP", 12.5)])),
            sample_format: Some(IqSampleFormat::I16),
            full_scale: None,
            dc_block: None,
            active: Some(true),
        })
        .unwrap();
        core.tick();
        let state = core.hardware_state_json();
        let tx = &state["devices"][0]["tx_streams"][0];
        assert_eq!(tx["active"], true);
        assert_eq!(tx["state"], "active");
        assert_eq!(tx["frequency"], 104_900_000.0);
        assert_eq!(tx["sample_rate"], 1_500_000.0);
        assert_eq!(tx["bandwidth"], 1_000_000.0);
        assert_eq!(tx["gains"]["AMP"], 12.5);
        assert_eq!(tx["sample_format"], "i16");
        assert_eq!(tx["full_scale"], 32768.0);
        assert_eq!(
            state["devices"][0]["rx_streams"][0]["frequency"],
            SyntheticSource::FREQUENCY
        );

        let before = core.hardware_state_json();
        let error = core
            .execute(CoreCommand::HardwareConfigure {
                direction: StreamDirection::Tx,
                device_id: None,
                stream_index: Some(0),
                frequency: None,
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: Some(true),
                active: None,
            })
            .unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));
        let error = core
            .execute(CoreCommand::HardwareConfigure {
                direction: StreamDirection::Tx,
                device_id: None,
                stream_index: Some(0),
                frequency: Some(7_000_000_000.0),
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            })
            .unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));
        assert_eq!(core.hardware_state_json(), before);

        let state = core
            .execute(CoreCommand::HardwareSetActive {
                direction: StreamDirection::Tx,
                device_id: None,
                stream_index: Some(0),
                active: false,
            })
            .unwrap();
        assert_eq!(state["devices"][0]["tx_streams"][0]["active"], false);
        assert_eq!(state["devices"][0]["tx_streams"][0]["state"], "inactive");
    }

    #[test]
    fn state_file_restores_hardware_settings_on_startup() {
        use crate::state::{DeviceState, HardwareState, RxStreamState, State, StateStore};

        let dir = temp_document_dir("state-restore");
        let store = StateStore::at(dir.join(crate::state::STATE_FILE_NAME));
        let saved = State {
            version: crate::state::CURRENT_VERSION,
            hardware: HardwareState {
                devices: BTreeMap::from([(
                    SyntheticSource::DEVICE_ID.to_string(),
                    DeviceState {
                        active: true,
                        info: crate::hardware::HardwareDeviceInfo::synthetic(),
                        rx_streams: vec![RxStreamState {
                            active: true,
                            sample_rate: Some(1_200_000.0),
                            frequency: Some(101_500_000.0),
                            bandwidth: Some(1_000_000.0),
                            gains: BTreeMap::from([("LNA".to_string(), 25.0)]),
                            sample_format: Some(IqSampleFormat::F32),
                            full_scale: Some(1.0),
                            dc_block: true,
                        }],
                        tx_streams: Vec::new(),
                    },
                )]),
            },
            viewport: crate::state::ViewportState {
                frequency: Some(crate::state::FrequencyViewport {
                    center: 101_500_000.0,
                    span: 1_000_000.0,
                }),
            },
            preferences: None,
        };
        store.save(&saved).unwrap();

        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(SyntheticSource::new(256))),
            None,
            None,
            Some(store.clone()),
        );
        assert_eq!(
            core.pending_viewport_frequency,
            Some((101_500_000.0, 1_000_000.0))
        );
        assert_eq!(core.viewport.scale_x, Viewport::new().scale_x);
        assert_eq!(core.viewport.scale_y, Viewport::new().scale_y);
        core.tick();

        let state = core.hardware_state_json();
        let stream = &state["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 101_500_000.0);
        assert_eq!(stream["sample_rate"], 1_200_000.0);
        assert_eq!(stream["bandwidth"], 1_000_000.0);
        assert_eq!(stream["sample_format"], "f32");
        assert_eq!(stream["dc_block"], true);
        assert_eq!(stream["gains"]["LNA"], 25.0);
        assert_eq!(state["devices"][0]["active"], true);

        assert_eq!(core.last_active_streams.len(), 1);
        assert_eq!(core.last_active_streams[0].1.frequency, 101_500_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 1_200_000.0);

        // The restored values remain the persisted state.
        let reloaded = store.load().state;
        let restored = &reloaded.hardware.devices[SyntheticSource::DEVICE_ID];
        let saved_device = &saved.hardware.devices[SyntheticSource::DEVICE_ID];
        assert_eq!(restored.active, saved_device.active);
        assert_eq!(restored.info, saved_device.info);
        let restored_stream = &restored.rx_streams[0];
        let saved_stream = &saved_device.rx_streams[0];
        assert_eq!(restored_stream.sample_rate, saved_stream.sample_rate);
        assert_eq!(restored_stream.frequency, saved_stream.frequency);
        assert_eq!(restored_stream.bandwidth, saved_stream.bandwidth);
        assert_eq!(restored_stream.sample_format, saved_stream.sample_format);
        assert_eq!(restored_stream.full_scale, saved_stream.full_scale);
        assert_eq!(restored_stream.dc_block, saved_stream.dc_block);
        for (name, value) in &saved_stream.gains {
            assert_eq!(restored_stream.gains.get(name), Some(value));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hardware_changes_persist_and_the_next_session_restores_them() {
        use crate::state::StateStore;

        let dir = temp_document_dir("state-persist");
        let store = StateStore::at(dir.join(crate::state::STATE_FILE_NAME));

        let make_core = || {
            Core::new(
                AppMode::Headless,
                Some(Box::new(SyntheticSource::new(256))),
                None,
                None,
                Some(store.clone()),
            )
        };

        let mut core = make_core();
        core.tick();
        assert!(store.path().exists(), "discovery must write the state file");

        core.execute(CoreCommand::HardwareConfigure {
            direction: StreamDirection::Rx,
            device_id: None,
            stream_index: Some(0),
            frequency: Some(120_000_000.0),
            sample_rate: Some(2_000_000.0),
            bandwidth: Some(1_500_000.0),
            gains: Some(gain_map(&[("LNA", 33.0)])),
            sample_format: None,
            full_scale: None,
            dc_block: None,
            active: None,
        })
        .unwrap();

        let persisted = store.load().state;
        let stream = &persisted.hardware.devices[SyntheticSource::DEVICE_ID].rx_streams[0];
        assert_eq!(stream.frequency, Some(120_000_000.0));
        assert_eq!(stream.sample_rate, Some(2_000_000.0));
        assert_eq!(stream.bandwidth, Some(1_500_000.0));
        assert_eq!(stream.gains.get("LNA"), Some(&33.0));

        // Deactivate the device; its stream settings stay remembered.
        core.execute(CoreCommand::HardwareSetActive {
            direction: StreamDirection::Rx,
            device_id: None,
            stream_index: None,
            active: false,
        })
        .unwrap();
        core.tick();
        assert!(core.last_active_streams.is_empty());
        let persisted = store.load().state;
        assert!(!persisted.hardware.devices[SyntheticSource::DEVICE_ID].active);
        assert_eq!(
            persisted.hardware.devices[SyntheticSource::DEVICE_ID].rx_streams[0].frequency,
            Some(120_000_000.0)
        );
        core.shutdown();

        // A fresh core with the same state file restores the inactive device
        // and its settings, then opens with them when reactivated.
        let mut restored = make_core();
        restored.tick();
        assert!(restored.last_active_streams.is_empty());
        let state = restored.hardware_state_json();
        assert_eq!(state["devices"][0]["active"], false);
        assert_eq!(
            state["devices"][0]["rx_streams"][0]["frequency"],
            120_000_000.0
        );

        restored
            .execute(CoreCommand::HardwareSetActive {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: None,
                active: true,
            })
            .unwrap();
        restored.tick();
        assert_eq!(restored.last_active_streams.len(), 1);
        assert_eq!(restored.last_active_streams[0].1.frequency, 120_000_000.0);
        assert_eq!(restored.last_active_streams[0].1.sample_rate, 2_000_000.0);
        restored.shutdown();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_stream_settings_are_reseeded_after_a_device_reports_no_streams() {
        use crate::state::{DeviceState, HardwareState, RxStreamState, State, StateStore};

        let dir = temp_document_dir("state-reseed");
        let store = StateStore::at(dir.join(crate::state::STATE_FILE_NAME));
        let saved = State {
            version: crate::state::CURRENT_VERSION,
            hardware: HardwareState {
                devices: BTreeMap::from([
                    (
                        "radio".to_string(),
                        DeviceState {
                            active: false,
                            info: Default::default(),
                            rx_streams: vec![RxStreamState {
                                active: true,
                                sample_rate: Some(1_500_000.0),
                                frequency: Some(95_000_000.0),
                                bandwidth: Some(1_000_000.0),
                                gains: BTreeMap::new(),
                                sample_format: Some(IqSampleFormat::F32),
                                full_scale: None,
                                dc_block: false,
                            }],
                            tx_streams: Vec::new(),
                        },
                    ),
                    (
                        "disconnected-radio".to_string(),
                        DeviceState {
                            active: false,
                            info: Default::default(),
                            rx_streams: vec![RxStreamState {
                                active: true,
                                sample_rate: Some(2_000_000.0),
                                frequency: Some(100_000_000.0),
                                bandwidth: None,
                                gains: BTreeMap::new(),
                                sample_format: None,
                                full_scale: None,
                                dc_block: false,
                            }],
                            tx_streams: Vec::new(),
                        },
                    ),
                ]),
            },
            viewport: Default::default(),
            preferences: None,
        };
        store.save(&saved).unwrap();

        let mut core = Core::new(AppMode::Headless, None, None, None, Some(store));
        // The source reports only the connected radio.
        core.hardware_params.devices.remove("disconnected-radio");
        // Hardware clears stream parameters while a device is inactive.
        let device = core.hardware_params.devices.get_mut("radio").unwrap();
        device.rx_streams.clear();
        core.seed_hardware_params_from_state();

        let device = &core.hardware_params.devices["radio"];
        assert_eq!(device.rx_streams.len(), 1);
        assert_eq!(device.rx_streams[0].frequency, Some(95_000_000.0));
        assert_eq!(device.rx_streams[0].sample_rate, Some(1_500_000.0));
        assert!(device.rx_streams[0].active);
        assert!(
            !core
                .hardware_params
                .devices
                .contains_key("disconnected-radio"),
            "saved settings for an absent radio must not add it to the device list"
        );

        // Activating a device whose streams were cleared restores the saved
        // stream settings for the next source update.
        core.hardware_params
            .devices
            .get_mut("radio")
            .unwrap()
            .rx_streams
            .clear();
        core.execute(CoreCommand::HardwareSetActive {
            direction: StreamDirection::Rx,
            device_id: Some("radio".to_string()),
            stream_index: None,
            active: true,
        })
        .unwrap();
        let device = &core.hardware_params.devices["radio"];
        assert!(device.active);
        assert_eq!(device.rx_streams.len(), 1);
        assert_eq!(device.rx_streams[0].frequency, Some(95_000_000.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn preferences_are_saved_with_hardware_state_and_restored() {
        use crate::preferences::{PREFERENCES_FILE_NAME, PreferencesStore};
        use crate::state::{STATE_FILE_NAME, StateStore};

        let dir = temp_document_dir("state-preferences");
        let state_store = StateStore::at(dir.join(STATE_FILE_NAME));
        let preferences_path = dir.join(PREFERENCES_FILE_NAME);
        let preferences_store = PreferencesStore::at(&preferences_path);

        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(SyntheticSource::new(256))),
            None,
            Some(preferences_store.clone()),
            Some(state_store.clone()),
        );
        core.tick();
        core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: Some(250.0),
            averaging_count: Some(4),
            processor_target_bin_width_hz: Some(1250.0),
            processing_batch_target_ms: Some(30.0),
            continuous_recording_duration_seconds: None,
            transmit_buffer_size_ms: None,
        })
        .unwrap();

        let persisted = state_store
            .load()
            .state
            .preferences
            .expect("preferences are mirrored into state");
        assert_eq!(persisted.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(persisted.spectrogram.averaging_count, 4);
        assert_eq!(persisted.processor_target_bin_width_hz, 1250.0);
        assert_eq!(persisted.processing_batch_target_ms, 30.0);
        assert!(preferences_path.exists());

        // A hardware edit saves the current preferences alongside it.
        core.execute(CoreCommand::HardwareConfigure {
            direction: StreamDirection::Rx,
            device_id: None,
            stream_index: Some(0),
            frequency: Some(120_000_000.0),
            sample_rate: None,
            bandwidth: None,
            gains: None,
            sample_format: None,
            full_scale: None,
            dc_block: None,
            active: None,
        })
        .unwrap();
        let persisted = state_store
            .load()
            .state
            .preferences
            .expect("hardware save retains preferences");
        assert_eq!(persisted.spectrogram.target_bin_width_hz, 250.0);
        core.shutdown();

        // State restores preferences even when preferences.json is missing.
        std::fs::remove_file(&preferences_path).unwrap();
        let restored = Core::new(
            AppMode::Headless,
            Some(Box::new(SyntheticSource::new(256))),
            None,
            Some(preferences_store),
            Some(state_store),
        );
        assert_eq!(restored.preferences.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(restored.preferences.spectrogram.averaging_count, 4);
        assert_eq!(restored.preferences.processor_target_bin_width_hz, 1250.0);
        assert_eq!(restored.preferences.processing_batch_target_ms, 30.0);
        assert_eq!(restored.shared.lock().processor_target_bin_width_hz, 1250.0);
        assert_eq!(
            restored.document.spectrogram_targets.target_bin_width,
            250.0
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn record_start_and_stop_return_clips_and_duration() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::realtime()))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        core.execute(CoreCommand::RecordingStart).unwrap();
        assert!(core.is_recording());

        let deadline = std::time::Instant::now() + Duration::from_secs_f64(2.0);
        while std::time::Instant::now() < deadline {
            core.tick();
            std::thread::sleep(core.tick_interval());
        }

        let result = core
            .execute(CoreCommand::RecordingStop {
                name: Some("Capture".to_string()),
                path: None,
                recording_id: None,
            })
            .unwrap();
        assert!(!core.is_recording());

        let clips = result["clips"].as_array().unwrap();
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0]["name"], "Capture");
        let duration = result["duration_seconds"].as_f64().unwrap();
        assert!(
            (duration - 2.0).abs() < 0.15,
            "recorded {duration} s for a 2.0 s request"
        );
        assert!(result["start_time"].is_number());
        assert!(result["end_time"].is_number());

        let second = core.execute(CoreCommand::RecordingStop {
            name: None,
            path: None,
            recording_id: None,
        });
        assert!(matches!(second, Err(CoreError::InvalidArgument { .. })));
    }

    #[test]
    fn record_start_is_rejected_while_recording() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.execute(CoreCommand::RecordingStart).unwrap();
        let second = core.execute(CoreCommand::RecordingStart);
        assert!(matches!(second, Err(CoreError::InvalidArgument { .. })));
    }

    #[test]
    fn loop_playback_does_not_expire_non_recording_clips() {
        use std::sync::atomic::Ordering;

        let mut core = Core::without_gpu(None);
        let clip_id = insert_descriptor(&mut core, test_descriptor("Clip", 0.0));
        core.set_playhead(122.5);
        core.set_playback_state(Some(PlaybackState {
            r#loop: true,
            action: PlaybackAction::Play,
        }));

        let calls_before = crate::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        let start = core.prev_time;
        core.tick_at(start + chrono::Duration::milliseconds(1));
        let calls_after = crate::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);

        assert_eq!(
            core.document.document.clips[&clip_id].chunks.start_index(),
            0,
            "non-recording clips must not be expired"
        );
        assert_eq!(
            calls_before, calls_after,
            "the core tick must not touch graphics"
        );
    }

    #[test]
    fn tick_does_not_compute_spectrograms() {
        let before = crate::SPECTROGRAM_PROCESS_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(128))));
        let start = core.prev_time;
        for i in 1..=10 {
            core.tick_at(start + chrono::Duration::milliseconds(i));
        }
        let after = crate::SPECTROGRAM_PROCESS_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(before, after, "the core tick must never touch graphics");
    }

    #[test]
    fn preferences_set_validates_and_applies_targets() {
        let mut core = Core::without_gpu(None);
        let reply = core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: Some(250.0),
            averaging_count: Some(4),
            processor_target_bin_width_hz: Some(1250.0),
            processing_batch_target_ms: Some(30.0),
            continuous_recording_duration_seconds: None,
            transmit_buffer_size_ms: Some(120.0),
        });
        assert!(reply.is_ok());
        assert_eq!(core.document.spectrogram_targets.target_bin_width, 250.0);
        assert_eq!(core.document.spectrogram_targets.averaging_count, 4);
        assert_eq!(core.preferences.processor_target_bin_width_hz, 1250.0);
        assert_eq!(core.preferences.processing_batch_target_ms, 30.0);
        assert_eq!(core.preferences.transmit_buffer_size_ms, 120.0);
        assert_eq!(core.shared.lock().transmit_buffer_size_ms, 120.0);

        // The batch target is not document state: changing it adds no undo
        // entry.
        let undo_steps = core.history.undo_len();
        assert!(
            core.execute(CoreCommand::PreferencesSet {
                target_bin_width_hz: None,
                averaging_count: None,
                processor_target_bin_width_hz: None,
                processing_batch_target_ms: Some(5.0),
                continuous_recording_duration_seconds: None,
                transmit_buffer_size_ms: None,
            })
            .is_ok()
        );
        assert_eq!(core.history.undo_len(), undo_steps);
        assert_eq!(core.preferences.processing_batch_target_ms, 5.0);

        let bad = core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: Some(0.0),
            averaging_count: None,
            processor_target_bin_width_hz: None,
            processing_batch_target_ms: None,
            continuous_recording_duration_seconds: None,
            transmit_buffer_size_ms: None,
        });
        assert!(matches!(bad, Err(CoreError::InvalidArgument { .. })));
        assert_eq!(core.document.spectrogram_targets.target_bin_width, 250.0);

        let bad_bin = core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: None,
            averaging_count: None,
            processor_target_bin_width_hz: Some(0.0),
            processing_batch_target_ms: None,
            continuous_recording_duration_seconds: None,
            transmit_buffer_size_ms: None,
        });
        assert!(matches!(bad_bin, Err(CoreError::InvalidArgument { .. })));
        assert_eq!(core.preferences.processor_target_bin_width_hz, 1250.0);
    }

    #[test]
    fn remove_processor_records_undo_only_on_removal() {
        use crate::processor::SpecificProcessorParameters;

        let mut core = Core::without_gpu(None);
        let processor_id =
            core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        let undo_steps = core.history.undo_len();

        assert!(core.remove_processor(999).is_none());
        assert_eq!(core.history.undo_len(), undo_steps);

        assert!(core.remove_processor(processor_id).is_some());
        assert_eq!(core.history.undo_len(), undo_steps + 1);
        assert!(core.document.document.processors.is_empty());
    }

    #[test]
    fn loop_recording_clear_keeps_processors_for_all_clips() {
        use crate::processor::SpecificProcessorParameters;

        let mut core = Core::without_gpu(None);
        let clip_id = insert_descriptor(&mut core, test_descriptor("Clip", 0.0));
        let all_clips =
            core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        let specific =
            core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        core.edit_processor(specific, |parameters| {
            parameters.associated_clip = Some(clip_id);
        });
        core.set_playhead(12.0);

        core.clear_clips_for_loop_recording();

        assert!(core.document.document.clips.is_empty());
        assert!(core.document.active_clips.is_empty());
        assert!(core.document.document.processors.contains_key(&all_clips));
        assert!(!core.document.document.processors.contains_key(&specific));
        assert_eq!(core.document.document.processors.len(), 1);
        assert_eq!(core.playhead, 0.0);
    }

    #[test]
    fn deleting_clips_removes_their_associated_processors() {
        use crate::processor::SpecificProcessorParameters;

        let mut core = Core::without_gpu(None);
        let first_clip = insert_descriptor(&mut core, test_descriptor("Clip 1", 0.0));
        let second_clip = insert_descriptor(&mut core, test_descriptor("Clip 2", 0.0));
        let all_clips =
            core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        let first = core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        let second = core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        core.edit_processor(first, |parameters| {
            parameters.associated_clip = Some(first_clip);
        });
        core.edit_processor(second, |parameters| {
            parameters.associated_clip = Some(second_clip);
        });

        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![first_clip],
        })
        .unwrap();

        assert!(!core.document.document.clips.contains_key(&first_clip));
        assert!(!core.document.document.processors.contains_key(&first));
        assert!(core.document.document.processors.contains_key(&all_clips));
        assert!(core.document.document.processors.contains_key(&second));

        let mut selection = std::collections::BTreeSet::from([second_clip]);
        assert!(core.delete_selected_clips(&mut selection));
        assert!(core.document.document.clips.is_empty());
        assert!(!core.document.document.processors.contains_key(&second));
        assert!(core.document.document.processors.contains_key(&all_clips));
    }

    #[test]
    fn processors_can_be_added_and_updated_through_commands() {
        let mut core = Core::without_gpu(None);
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "FM Demodulator" }),
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap();
        assert_eq!(processor_id, 1);

        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id as usize),
            patch: json!({ "name": "Renamed", "enabled": false }),
        })
        .unwrap();
        let parameters = &core.document.document.processors[&(processor_id as usize)];
        assert_eq!(parameters.name, "Renamed");
        assert!(!parameters.enabled);

        // Repeating the identical patch is a no-op: it adds no undo entry.
        let undo_steps = core.history.undo_len();
        let unchanged = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "name": "Renamed", "enabled": false }),
            })
            .unwrap();
        assert_eq!(unchanged["processor"]["name"], "Renamed");
        assert_eq!(core.history.undo_len(), undo_steps);

        // AM processors are selectable by display name or shorthand key.
        let am = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "AM Demodulator" }),
            })
            .unwrap();
        let am_id = am["processor_id"].as_u64().unwrap();
        assert_eq!(am["processor"]["type"], "AM Demodulator");
        let shorthand = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "am" }),
            })
            .unwrap();
        assert_eq!(shorthand["processor"]["type"], "AM Demodulator");
        assert_eq!(
            core.document.document.processors.len(),
            3,
            "both AM requests create processors"
        );
        assert_ne!(am_id, processor_id);
    }

    #[test]
    fn processor_type_lookup_rejects_partial_substrings() {
        let mut core = Core::without_gpu(None);
        for requested in [
            "program",
            "gamma",
            "FM Demodulator Extra",
            "amx",
            "fm-radio",
        ] {
            let error = core
                .execute(CoreCommand::DocumentSetProcessor {
                    processor_id: None,
                    patch: json!({ "processor_type": requested }),
                })
                .unwrap_err();
            assert!(
                matches!(error, CoreError::InvalidArgument { .. }),
                "expected invalid argument for {requested:?}, got {error:?}"
            );
        }
        assert!(core.document.document.processors.is_empty());

        for (requested, expected) in [
            ("fm", "FM Demodulator"),
            ("FM", "FM Demodulator"),
            ("fm demodulator", "FM Demodulator"),
            ("am", "AM Demodulator"),
            ("AM", "AM Demodulator"),
            ("AM Demodulator", "AM Demodulator"),
            ("adsb", "ADSB Receiver"),
            ("ADSB", "ADSB Receiver"),
            ("ADSB Receiver", "ADSB Receiver"),
        ] {
            let added = core
                .execute(CoreCommand::DocumentSetProcessor {
                    processor_id: None,
                    patch: json!({ "processor_type": requested }),
                })
                .unwrap();
            assert_eq!(added["processor"]["type"], expected);
        }
        assert_eq!(core.document.document.processors.len(), 9);
    }

    #[test]
    fn failed_processor_create_with_missing_clip_leaves_no_trace() {
        let mut core = Core::without_gpu(None);

        let error = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "associated_clip": 999 }),
            })
            .unwrap_err();
        assert!(matches!(
            error,
            CoreError::NotFound { ref kind, .. } if kind == "clip"
        ));

        assert!(core.document.document.processors.is_empty());
        assert_eq!(core.history.undo_len(), 0);

        // The id counter must not have advanced either: a successful retry
        // gets the first processor ID and does not leak a phantom processor.
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({}),
            })
            .unwrap();
        assert_eq!(added["processor_id"], 1);
        assert_eq!(core.document.document.processors.len(), 1);
    }

    #[test]
    fn delete_clips_returns_deleted_ids() {
        let mut core = Core::without_gpu(None);
        core.new_document().unwrap();
        let error = core
            .execute(CoreCommand::DocumentDeleteClips { clip_ids: vec![7] })
            .unwrap_err();
        assert!(matches!(
            error,
            CoreError::NotFound { ref kind, .. } if kind == "clip"
        ));
    }

    #[test]
    fn no_op_clip_rename_and_empty_delete_leave_history_unchanged() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);
        assert_eq!(core.history.undo_len(), 0);

        let renamed = core
            .execute(CoreCommand::DocumentSetClipName {
                clip_id,
                name: "Original".into(),
            })
            .unwrap();
        assert_eq!(renamed["name"], "Original");
        assert_eq!(core.history.undo_len(), 0);

        let deleted_empty = core
            .execute(CoreCommand::DocumentDeleteClips { clip_ids: vec![] })
            .unwrap();
        assert_eq!(deleted_empty["deleted"], json!([]));
        assert_eq!(core.history.undo_len(), 0);

        // A real rename records one undo step.
        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Renamed".into(),
        })
        .unwrap();
        assert_eq!(core.history.undo_len(), 1);
        assert!(core.can_undo());

        // A real delete records another undo step.
        let deleted = core
            .execute(CoreCommand::DocumentDeleteClips {
                clip_ids: vec![clip_id],
            })
            .unwrap();
        assert_eq!(deleted["deleted"], json!([clip_id]));
        assert_eq!(core.history.undo_len(), 2);
    }

    fn start_recording(core: &mut Core) {
        let recording_id = core.start_recording();
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        }));
    }

    fn temp_document_dir(name: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sdr-core-{name}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_empty_document(path: &std::path::Path) {
        crate::document::write_stored_document(&crate::document::StoredDocument::default(), path)
            .unwrap();
    }

    #[test]
    fn document_replacement_allocates_a_fresh_document_id() {
        let mut core = Core::without_gpu(None);
        let initial = core.document_id;

        core.execute(CoreCommand::DocumentNew).unwrap();
        let after_new = core.document_id;
        assert_ne!(after_new, initial);

        // Ordinary mutations keep the same document identity.
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: None,
            patch: json!({}),
        })
        .unwrap();
        assert_eq!(core.document_id, after_new);

        let dir = temp_document_dir("document-id");
        let path = dir.join("document.sdr");
        write_empty_document(&path);
        core.execute(CoreCommand::DocumentOpen { path }).unwrap();
        assert_ne!(core.document_id, after_new);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn new_document_while_recording_stops_and_resets() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::new(256)))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        start_recording(&mut core);
        let start = core.prev_time;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut tick = 0;
        while core.document.document.clips.is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the synthetic source did not create a clip"
            );
            tick += 1;
            core.tick_at(start + chrono::Duration::milliseconds(5 * tick));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(core.is_recording());
        assert_eq!(core.document.document.clips.len(), 1);

        let previous_document = core.document_id;
        let state = core.execute(CoreCommand::DocumentNew).unwrap();

        assert_eq!(state["playback"]["state"], "stopped");
        assert!(core.playback_state.is_none());
        assert!(!core.is_recording());
        assert_eq!(core.playhead, 0.0);
        assert!(core.last_active_streams.is_empty());
        assert!(core.document.document.clips.is_empty());
        assert_ne!(core.document_id, previous_document);

        // The next tick must not panic and must stay stopped.
        core.tick_at(start + chrono::Duration::milliseconds(20));
        assert!(core.playback_state.is_none());
    }

    #[test]
    fn open_document_while_recording_stops_and_resets() {
        let dir = temp_document_dir("open-while-recording");
        let path = dir.join("document.sdr");
        write_empty_document(&path);

        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::new(256)))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        let recording_id = core.start_recording();
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::PlayAndRecord(recording_id),
        }));
        let start = core.prev_time;
        core.tick_at(start + chrono::Duration::milliseconds(5));
        assert!(core.is_recording());

        core.execute(CoreCommand::DocumentOpen { path: path.clone() })
            .unwrap();
        assert!(core.playback_state.is_none());
        assert_eq!(core.playhead, 0.0);
        assert!(core.last_active_streams.is_empty());
        assert!(core.document.document.clips.is_empty());

        core.tick_at(start + chrono::Duration::milliseconds(10));
        assert!(core.playback_state.is_none());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn open_document_rejects_settings_that_would_panic_graphics() {
        use crate::document::{ClipDescriptor, StoredClip, StoredDocument};

        fn write_document(path: &std::path::Path, fft_size: usize, averaging_count: usize) {
            let mut document = StoredDocument::default();
            document.clips.insert(
                0,
                StoredClip {
                    descriptor: ClipDescriptor {
                        name: "Clip 0".into(),
                        direction: crate::document::ClipDirection::Receive,
                        frequency: 100e6,
                        sample_rate: 2.4e6,
                        reference_time: 0.0,
                        chunk_size: 128,
                        fft_size,
                        averaging_count,
                    },
                    chunks: crate::chunked_deque::ChunkedDeque::new(),
                },
            );
            crate::document::write_stored_document(&document, path).unwrap();
        }

        let dir = temp_document_dir("open-bad-settings");
        let path = dir.join("document.sdr");
        let mut core = Core::without_gpu(None);
        let initial_document = core.document_id;

        write_document(&path, 4, 8_000_000);
        let error = core
            .execute(CoreCommand::DocumentOpen { path: path.clone() })
            .unwrap_err();
        assert!(
            matches!(error, CoreError::Io { ref message } if message.contains("averaging_count")),
            "unexpected error: {error:?}"
        );

        write_document(&path, 1 << 20, 8);
        let error = core
            .execute(CoreCommand::DocumentOpen { path })
            .unwrap_err();
        assert!(
            matches!(error, CoreError::Io { ref message } if message.contains("fft_size")),
            "unexpected error: {error:?}"
        );

        // Neither document was installed.
        assert_eq!(core.document_id, initial_document);
        assert!(core.document.document.clips.is_empty());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn failed_open_keeps_the_active_recording() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::new(256)))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        start_recording(&mut core);
        let start = core.prev_time;
        core.tick_at(start + chrono::Duration::milliseconds(5));

        let missing = std::env::temp_dir().join("sdr-core-definitely-missing.sdr");
        let result = core.execute(CoreCommand::DocumentOpen { path: missing });
        assert!(matches!(result, Err(CoreError::Io { .. })));

        // A failed open is non-lossy: the capture continues.
        assert!(core.is_recording());
        assert!(core.playback_state.is_some());
        core.tick_at(start + chrono::Duration::milliseconds(10));
        assert!(core.is_recording());
    }

    #[test]
    fn dangling_recording_refuses_replacement_then_tick_recovers() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        // Simulate playback state left pointing at a recording that the
        // document does not contain.
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(4242),
        });
        let document_before = core.document_id;

        let result = core.execute(CoreCommand::DocumentNew);
        match result {
            Err(CoreError::RecordingNotFinalized { .. }) => {}
            other => panic!("expected structured refusal, got {other:?}"),
        }

        // Refusal must leave the document and playback state untouched.
        assert!(core.playback_state.is_some());
        assert_eq!(core.document_id, document_before);

        // The next tick recovers instead of panicking.
        let start = core.prev_time;
        core.tick_at(start + chrono::Duration::milliseconds(5));
        assert!(core.playback_state.is_none());
    }

    #[test]
    fn playback_start_stop_and_seek_use_the_gui_state() {
        let mut core = Core::without_gpu(None);
        let started = core
            .execute(CoreCommand::PlaybackStart {
                start_time: Some(2.5),
            })
            .unwrap();
        assert_eq!(started["state"], "playing");
        assert_eq!(started["playhead"], 2.5);

        // A second transport start is refused until the first stops.
        let busy = core.execute(CoreCommand::PlaybackStart { start_time: None });
        assert!(matches!(busy, Err(CoreError::Busy { .. })));

        let stopped = core
            .execute(CoreCommand::PlaybackStop { token: None })
            .unwrap();
        assert_eq!(stopped["state"], "stopped");
        assert!(core.playback_state.is_none());

        let bad = core.execute(CoreCommand::PlaybackSeek { playhead: -1.0 });
        assert!(matches!(bad, Err(CoreError::InvalidArgument { .. })));
        core.execute(CoreCommand::PlaybackSeek { playhead: 4.0 })
            .unwrap();
        assert_eq!(core.playhead, 4.0);
    }

    #[test]
    fn gui_mode_refuses_queued_mutations_during_a_transport_action() {
        let mut core = Core::new(AppMode::Gui, None, None, None, None);
        core.execute(CoreCommand::PlaybackStart { start_time: None })
            .unwrap();

        let busy = core.execute_queued(CoreCommand::DocumentNew);
        assert!(matches!(busy, Err(CoreError::Busy { .. })));
        let busy = core.execute_queued(CoreCommand::HardwareSetActive {
            direction: StreamDirection::Rx,
            device_id: None,
            stream_index: None,
            active: false,
        });
        assert!(matches!(busy, Err(CoreError::Busy { .. })));

        // Direct GUI actions are not MCP commands and stay available while
        // the human owns the transport action.
        assert!(
            core.execute(CoreCommand::PreferencesSet {
                target_bin_width_hz: Some(250.0),
                averaging_count: None,
                processor_target_bin_width_hz: None,
                processing_batch_target_ms: None,
                continuous_recording_duration_seconds: None,
                transmit_buffer_size_ms: None,
            })
            .is_ok()
        );

        // Reads and the transport stop stay available through the queue too.
        assert!(core.execute_queued(CoreCommand::AppStatus).is_ok());
        assert!(core.execute_queued(CoreCommand::DocumentGetState).is_ok());
        core.execute_queued(CoreCommand::PlaybackStop { token: None })
            .unwrap();
        assert!(core.execute_queued(CoreCommand::DocumentNew).is_ok());

        // Headless sessions are not restricted (no human shares them).
        let mut headless = Core::without_gpu(None);
        headless
            .execute(CoreCommand::PlaybackStart { start_time: None })
            .unwrap();
        assert!(headless.execute_queued(CoreCommand::DocumentNew).is_ok());
    }

    #[test]
    fn headless_refuses_gui_only_clip_box_tools() {
        let mut core = Core::without_gpu(None);
        for command in [
            CoreCommand::CanvasClipBoxBounds {
                clip_id: 0,
                start_time: 0.0,
                start_frequency: 0.0,
                end_time: 1.0,
                end_frequency: 1.0,
            },
            CoreCommand::CanvasClipBoxSelect {
                clip_id: 0,
                start_time: 0.0,
                start_frequency: 0.0,
                end_time: 1.0,
                end_frequency: 1.0,
            },
        ] {
            let error = core.execute(command).unwrap_err();
            assert!(matches!(error, CoreError::Unavailable { .. }));
        }
        assert!(core.clip_regions.is_empty());
    }

    #[test]
    fn analysis_wait_ignores_a_clip_deleted_after_begin() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Chunk, ClipDescriptor};
        use crate::hardware::RawIqSamples;
        use num_complex::Complex;

        let Ok(analysis) = Analysis::new() else {
            eprintln!("no GPU adapter, skipping analysis wait deletion test");
            return;
        };
        let device = analysis.device().clone();
        let queue = analysis.queue().clone();

        let mut core = Core::new(AppMode::Headless, None, Some(analysis), None, None);
        let mut clip_ids = Vec::new();
        for reference_time in [0.0, 10.0] {
            let descriptor = ClipDescriptor {
                name: format!("Clip {}", clip_ids.len() + 1),
                direction: crate::document::ClipDirection::Receive,
                frequency: 100e6,
                sample_rate: 2.4e6,
                reference_time,
                chunk_size: 8,
                fft_size: 8192,
                averaging_count: 1,
            };
            let mut chunks = ChunkedDeque::new();
            for seed in 0..2 {
                let samples = (0..descriptor.chunk_size)
                    .map(|index| Complex::new((seed * descriptor.chunk_size + index) as f32, 0.0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                chunks.push_back(Chunk::upload(&device, &queue, &RawIqSamples::CF32(samples)));
            }
            let clip_id = core
                .shared
                .lock()
                .insert_clip_data(ClipData { descriptor, chunks });
            clip_ids.push(clip_id);
        }
        core.refresh_view();
        core.add_processor(SpecificProcessorParameters::Fm(Default::default()), None);
        let first_clip = clip_ids[0];
        let deleted_clip = clip_ids[1];

        // Capture the target before the worker has seen the document, then
        // delete one target clip so the wait must notice it is gone.
        core.execute(CoreCommand::AnalysisWaitBegin {
            processor_id: None,
            target_revision: None,
        })
        .unwrap();
        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![deleted_clip],
        })
        .unwrap();

        // The worker publishes positions without the deleted clip. The
        // filtered target must become idle once the remaining clip is
        // processed.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            core.tick();
            let check = core.execute(CoreCommand::AnalysisWaitCheck).unwrap();
            if check["idle"].as_bool() == Some(true) {
                assert_eq!(check["removed_clips"], json!([deleted_clip]));
                assert_eq!(check["target_clips"], 1);
                assert_eq!(core.document.document.clips.len(), 1);
                assert!(core.document.document.clips.contains_key(&first_clip));
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "wait did not finish after a target clip was deleted: {check}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        // The worker keeps GPU resources; join it before the test drops the
        // device so teardown cannot race it.
        core.analysis.as_mut().unwrap().shutdown_worker();
    }

    #[test]
    fn a_late_transport_stop_does_not_stop_a_newer_action() {
        let mut core = Core::without_gpu(None);
        let started = core
            .execute(CoreCommand::PlaybackStart { start_time: None })
            .unwrap();
        let token = started["transport_token"].as_u64().unwrap();

        // The human presses Stop, then starts a new Play.
        core.execute(CoreCommand::PlaybackStop { token: None })
            .unwrap();
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        }));

        // The job's late stop must leave the new action alone.
        let observed = core
            .execute(CoreCommand::PlaybackStop { token: Some(token) })
            .unwrap();
        assert_eq!(observed["stopped"], false);
        assert_eq!(observed["state"], "playing");
        assert!(core.playback_state.is_some());

        // The token from the current action still stops it.
        let current = core.transport_token;
        let stopped = core
            .execute(CoreCommand::PlaybackStop {
                token: Some(current),
            })
            .unwrap();
        assert_eq!(stopped["stopped"], true);
        assert!(core.playback_state.is_none());
    }

    #[test]
    fn recording_stop_returns_clips_after_an_external_stop() {
        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::realtime()))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        let started = core.execute(CoreCommand::RecordingStart).unwrap();
        let recording_id = started["recording_id"].as_u64().unwrap() as usize;

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while core.document.document.clips.is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the synthetic recording did not create a clip"
            );
            core.tick();
            std::thread::sleep(core.tick_interval());
        }

        // Simulate the GUI Stop button: it stops without the MCP job's stop.
        core.stop();
        // A later tick drops the recording bookkeeping; the stashed clip ids
        // must still let the job report them.
        core.tick();

        let result = core
            .execute(CoreCommand::RecordingStop {
                name: Some("External".to_string()),
                path: None,
                recording_id: Some(recording_id),
            })
            .unwrap();
        assert_eq!(result["stopped"], true);
        assert_eq!(result["recording_id"], recording_id);
        let clips = result["clips"].as_array().unwrap();
        assert!(!clips.is_empty());
        assert_eq!(clips[0]["name"], "External");
        assert_eq!(clips[0]["direction"], "receive");
    }

    #[test]
    fn gui_transport_controls_refuse_to_join_an_agent_job() {
        let mut core = Core::new(AppMode::Gui, None, None, None, None);
        core.execute(CoreCommand::PlaybackStart { start_time: None })
            .unwrap();
        assert!(core.agent_transport_active());
        // The GUI Record/Play handlers check this before starting or joining.
        assert!(!core.gui_can_start_transport());
        assert!(matches!(
            core.execute(CoreCommand::PlaybackStart { start_time: None }),
            Err(CoreError::Busy { .. })
        ));

        // The GUI Stop button takes ownership instead.
        core.stop();
        assert!(!core.agent_transport_active());
        assert!(core.gui_can_start_transport());
    }

    #[test]
    fn analysis_wait_requires_a_gpu_and_reports_structured_unavailable() {
        let mut core = Core::without_gpu(None);
        let error = core
            .execute(CoreCommand::AnalysisWaitBegin {
                processor_id: None,
                target_revision: None,
            })
            .unwrap_err();
        assert!(matches!(error, CoreError::Unavailable { .. }));

        // Checking without a begin is an invalid argument, not a panic.
        let error = core.execute(CoreCommand::AnalysisWaitCheck).unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));
    }

    fn insert_test_clip(core: &mut Core, name: &str, reference_time: f64) -> ClipId {
        insert_descriptor(core, test_descriptor(name, reference_time))
    }

    #[test]
    fn undo_and_redo_restore_whole_document_edits() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);

        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Renamed".into(),
        })
        .unwrap();
        assert!(core.can_undo());

        let undone = core.execute(CoreCommand::DocumentUndo).unwrap();
        assert_eq!(undone["undone"], true);
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.name,
            "Original"
        );
        assert!(core.can_redo());

        let redone = core.execute(CoreCommand::DocumentRedo).unwrap();
        assert_eq!(redone["redone"], true);
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.name,
            "Renamed"
        );

        // Deleting the clip is one whole-document step and undo restores both
        // the clip and its processor association.
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({}),
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap() as ProcessorId;
        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![clip_id],
        })
        .unwrap();
        assert!(core.document.document.clips.is_empty());
        core.execute(CoreCommand::DocumentUndo).unwrap();
        assert_eq!(core.document.document.clips.len(), 1);
        assert!(
            core.document
                .document
                .processors
                .contains_key(&processor_id)
        );

        // A new edit clears the redo branch.
        core.execute(CoreCommand::DocumentUndo).unwrap();
        assert!(core.can_redo());
        let clip_id = *core.document.document.clips.keys().next().unwrap();
        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Branch".into(),
        })
        .unwrap();
        assert!(!core.can_redo());
    }

    #[test]
    fn clip_direction_defaults_receive_and_toggles_with_undo() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Clip", 0.0);
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.direction,
            ClipDirection::Receive
        );

        let unchanged = core
            .execute(CoreCommand::DocumentSetClipDirection {
                clip_id,
                direction: ClipDirection::Receive,
            })
            .unwrap();
        assert_eq!(unchanged["direction"], "receive");
        assert_eq!(core.history.undo_len(), 0);

        let changed = core
            .execute(CoreCommand::DocumentSetClipDirection {
                clip_id,
                direction: ClipDirection::Transmit,
            })
            .unwrap();
        assert_eq!(changed["direction"], "transmit");
        assert_eq!(core.history.undo_len(), 1);
        let clip = core
            .execute(CoreCommand::DocumentGetClip { clip_id })
            .unwrap();
        assert_eq!(clip["direction"], "transmit");
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.direction,
            ClipDirection::Transmit
        );

        core.execute(CoreCommand::DocumentUndo).unwrap();
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.direction,
            ClipDirection::Receive
        );
    }

    #[test]
    fn clipboard_commands_copy_cut_and_paste_relative_to_time() {
        let mut core = Core::without_gpu(None);
        let first = insert_test_clip(&mut core, "First", 1.0);
        let second = insert_test_clip(&mut core, "Second", 3.0);

        let copied = core
            .execute(CoreCommand::DocumentCopyClips {
                clip_ids: vec![first, second],
            })
            .unwrap();
        assert_eq!(copied["copied"], json!([first, second]));
        assert_eq!(core.clipboard.clip_count(), 2);

        let pasted = core
            .execute(CoreCommand::DocumentPasteClips { time: Some(10.0) })
            .unwrap();
        let pasted_ids = pasted["pasted"].as_array().unwrap();
        assert_eq!(pasted_ids.len(), 2);
        let pasted_first = pasted_ids[0].as_u64().unwrap() as ClipId;
        let pasted_second = pasted_ids[1].as_u64().unwrap() as ClipId;
        assert_eq!(
            core.document.document.clips[&pasted_first]
                .descriptor
                .reference_time,
            10.0
        );
        assert_eq!(
            core.document.document.clips[&pasted_second]
                .descriptor
                .reference_time,
            12.0
        );

        let cut = core
            .execute(CoreCommand::DocumentCutClips {
                clip_ids: vec![first],
            })
            .unwrap();
        assert_eq!(cut["cut"], json!([first]));
        assert!(!core.document.document.clips.contains_key(&first));
        assert_eq!(core.clipboard.clip_count(), 1);

        // Cut is undoable as one document edit.
        core.execute(CoreCommand::DocumentUndo).unwrap();
        assert!(core.document.document.clips.contains_key(&first));

        // Copy rejects missing IDs and is a no-op without clips.
        let error = core
            .execute(CoreCommand::DocumentCopyClips {
                clip_ids: vec![999],
            })
            .unwrap_err();
        assert!(matches!(error, CoreError::NotFound { .. }));
    }

    #[test]
    fn history_is_cleared_when_the_document_or_capture_changes_it() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);
        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Renamed".into(),
        })
        .unwrap();
        assert!(core.can_undo());

        // Replacing the document discards history.
        core.execute(CoreCommand::DocumentNew).unwrap();
        assert!(!core.can_undo());
        assert!(!core.can_redo());

        // Starting a recording also starts history fresh, and undo is refused
        // while capture is active.
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);
        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Renamed".into(),
        })
        .unwrap();
        assert!(core.can_undo());
        let recording_id = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
        assert!(!core.can_undo());
        assert!(matches!(
            core.execute(CoreCommand::DocumentUndo),
            Err(CoreError::Busy { .. })
        ));
    }
    #[test]
    fn processor_start_time_defaults_to_playhead_in_continuous_mode() {
        let mut core = Core::without_gpu(None);
        core.loop_enabled = true;
        core.playhead = 42.5;
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "AM Demodulator" }),
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap();
        assert_eq!(added["processor"]["start_time"], 42.5);
        assert_eq!(
            core.document.document.processors[&(processor_id as usize)].start_time,
            Some(42.5)
        );

        // An explicit time range overrides the continuous-mode default.
        let explicit = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "FM Demodulator", "start_time": 7.0, "end_time": 9.0 }),
            })
            .unwrap();
        assert_eq!(explicit["processor"]["start_time"], 7.0);
        assert_eq!(explicit["processor"]["end_time"], 9.0);

        // Updating and clearing the field through a patch.
        let updated = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "start_time": 3.25 }),
            })
            .unwrap();
        assert_eq!(updated["processor"]["start_time"], 3.25);
        let cleared = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "start_time": null, "end_time": null }),
            })
            .unwrap();
        assert!(cleared["processor"]["start_time"].is_null());
        assert!(cleared["processor"]["end_time"].is_null());
    }
    #[test]
    fn continuous_mode_invalidating_edits_advance_start_time() {
        let mut core = Core::without_gpu(None);
        core.loop_enabled = true;
        core.playhead = 10.0;
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "AM Demodulator" }),
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap() as usize;
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(10.0)
        );

        // Renaming does not invalidate processing, so start time is kept.
        core.playhead = 20.0;
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id),
            patch: json!({ "name": "Renamed" }),
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(10.0)
        );

        // An invalidating edit advances start time to the playhead.
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id),
            patch: json!({ "enabled": false }),
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(20.0)
        );

        // An explicit range in the same patch is preserved.
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id),
            patch: json!({ "enabled": true, "start_time": 5.0, "end_time": 30.0 }),
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(5.0)
        );
        assert_eq!(
            core.document.document.processors[&processor_id].end_time,
            Some(30.0)
        );

        // Invalidating edits advance only the start bound, keeping the end.
        core.playhead = 35.0;
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id),
            patch: json!({ "enabled": false }),
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(35.0)
        );
        assert_eq!(
            core.document.document.processors[&processor_id].end_time,
            Some(30.0)
        );

        // Outside continuous mode, invalidating edits keep the existing time.
        core.loop_enabled = false;
        core.playhead = 50.0;
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id),
            patch: json!({ "enabled": true }),
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(35.0)
        );
    }

    #[test]
    fn transmit_clips_are_locked_during_playback() {
        let mut core = Core::without_gpu(None);
        let tx = insert_test_clip(&mut core, "TX", 0.0);
        let rx = insert_test_clip(&mut core, "RX", 0.0);
        core.set_clip_direction(tx, crate::document::ClipDirection::Transmit)
            .unwrap();
        core.execute(CoreCommand::DocumentSetClipName {
            clip_id: tx,
            name: "TX renamed".into(),
        })
        .unwrap();
        core.copy_selected_clips(&BTreeSet::from([tx]));
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        }));
        assert!(matches!(
            core.set_clip_direction(tx, crate::document::ClipDirection::Receive),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.move_clips_by(&[tx], Some(1.0), None),
            Err(CoreError::Busy { .. })
        ));
        assert!(core.paste_at(0.0).is_err());
        assert!(matches!(
            core.execute(CoreCommand::DocumentDeleteClips { clip_ids: vec![tx] }),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::DocumentSetClipName {
                clip_id: tx,
                name: "Nope".into(),
            }),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::DocumentUndo),
            Err(CoreError::Busy { .. })
        ));
        assert!(core.move_clips_by(&[rx], Some(1.0), None).is_ok());
        let mut selection = BTreeSet::from([tx]);
        assert!(!core.delete_selected_clips(&mut selection));
        assert!(!core.cut_selection(&mut selection));
    }

    #[test]
    fn recording_refuses_preferences_hardware_and_active_clip_edits() {
        let mut core = Core::without_gpu(None);
        let clip = insert_test_clip(&mut core, "Recording", 0.0);
        let recording_id = core.start_recording();
        core.shared
            .lock()
            .recordings
            .get_mut(&recording_id)
            .unwrap()
            .stream_to_clip
            .insert(1, clip);
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
        core.refresh_view();
        let preferences = core.preferences.clone();
        assert!(matches!(
            core.set_preferences(preferences),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::HardwareEnumerate),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::HardwareConfigure {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: None,
                frequency: Some(100e6),
                sample_rate: None,
                bandwidth: None,
                gains: None,
                sample_format: None,
                full_scale: None,
                dc_block: None,
                active: None,
            }),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::HardwareSetActive {
                direction: StreamDirection::Rx,
                device_id: None,
                stream_index: None,
                active: true,
            }),
            Err(CoreError::Busy { .. })
        ));
        assert!(matches!(
            core.execute(CoreCommand::DocumentEditClipRegion {
                clip_id: clip,
                kind: ClipEditKind::Zero,
                time_start: None,
                time_end: None,
                frequency_low: None,
                frequency_high: None,
                stft_size: None,
                seed: None,
            }),
            Err(CoreError::InvalidArgument { .. })
        ));
    }
}
