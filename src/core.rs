//! Frontend-agnostic application core.
//!
//! The core owns the document, preferences, playback/recording state, the
//! playhead, and the tick clock. Frontends (the eframe GUI, the MCP server,
//! and `sdr-cli`) drive it either by calling methods or by sending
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
//! reply. This keeps all mutations serialized without a mutex and avoids
//! making the core `Send` (the playback state uses `Rc`).
//!
//! When a GPU device is available, the signal source and all signal processing
//! live on the background runtime in `processing`: the capture
//! thread owns the source and polls it independently, the coordinator records
//! live chunks into its own document mirror and dispatches snapshots to
//! independent processor, spectrogram, and meter threads. A core tick applies
//! recording events published by that runtime, mirrors authored document and
//! hardware-parameter changes to it, and updates the playhead; it does not
//! time or drive capture, analysis, spectrogram generation, or metering.
//! GPU-less cores used by tests keep the inline source-polling fallback.

use crate::analysis::{Analysis, AnalysisError, DocumentContext};
use crate::clip_convert::{ClipEditKind, ClipEditRequest, ConvertPrefill};
use crate::clipboard::{self, ClipClipboard};
use crate::document::{
    ActiveDocument, Clip, ClipId, Document, ProcessorId, RecordingId, RecordingUpdateError,
};
use crate::hardware::{
    HardwareParams, IqSampleFormat, SignalSource, StreamId, effective_full_scale,
};
use crate::history::DocumentHistory;
use crate::preferences::{Preferences, PreferencesStore};
use crate::processor::{ProcessorParameters, SpecificProcessorParameters};
use crate::spectrogram_config::retained_row_mb_per_s_per_msps;
use crate::state::{DeviceState, State, StateStore};
use crate::viewport::Viewport;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::rc::Rc;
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

#[derive(Debug, Clone)]
pub enum PlaybackAction {
    Play,
    Record(Rc<RecordingId>),
    PlayAndRecord(Rc<RecordingId>),
}

#[derive(Debug, Clone)]
pub struct PlaybackState {
    pub r#loop: bool,
    pub action: PlaybackAction,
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
    StaleDocument {
        expected_generation: u64,
        generation: u64,
    },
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
    /// Activate or deactivate a device, or one of its receive streams.
    HardwareSetActive {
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
        generation: Option<u64>,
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
    /// [`CoreCommand::AnalysisWaitCheck`] poll. `target_revision` defaults to
    /// the current generation and may not be newer than it.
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
        generation: Option<u64>,
    },
    /// Copy clips into the session clipboard without changing the document.
    DocumentCopyClips {
        clip_ids: Vec<ClipId>,
    },
    /// Copy clips into the session clipboard and delete them from the document.
    DocumentCutClips {
        clip_ids: Vec<ClipId>,
        generation: Option<u64>,
    },
    /// Paste the clips currently in the session clipboard. `time` defaults to
    /// the playhead; the earliest copied clip starts at that time.
    DocumentPasteClips {
        time: Option<f64>,
        generation: Option<u64>,
    },
    /// Revert the document to the previous undo snapshot.
    DocumentUndo,
    /// Reapply the document snapshot most recently undone.
    DocumentRedo,
    DocumentSetClipName {
        clip_id: ClipId,
        name: String,
        generation: Option<u64>,
    },
    /// Move one or more clips by the same time and/or frequency delta.
    DocumentMoveClips {
        clip_ids: Vec<ClipId>,
        time_delta: Option<f64>,
        frequency_delta: Option<f64>,
        generation: Option<u64>,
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
        source_clip: Option<Arc<Clip>>,
        generation: Option<u64>,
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
        generation: Option<u64>,
    },
    DocumentGetProcessors,
    DocumentSetProcessor {
        processor_id: Option<ProcessorId>,
        patch: Value,
        generation: Option<u64>,
    },
    PreferencesGet,
    PreferencesSet {
        target_bin_width_hz: Option<f64>,
        averaging_count: Option<usize>,
        processing_batch_target_ms: Option<f64>,
        continuous_recording_duration_seconds: Option<f64>,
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
/// Applying one intent records a single undo snapshot, advances the document
/// generation once, and invalidates processor analysis when the edit changes
/// processing inputs. A no-op intent changes nothing.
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
    MoveClips {
        clip_ids: Vec<ClipId>,
        time_delta: Option<f64>,
        frequency_delta: Option<f64>,
    },
}

/// Receive-stream configuration fields for one hardware edit.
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
    /// Whether any receive-stream field (as opposed to only `active`) is set.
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
        device_id: Option<String>,
        stream_index: Option<usize>,
        patch: HardwareStreamPatch,
    },
    SetActive {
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
    generation_at_start: u64,
    document_epoch: u64,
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
    pub document: ActiveDocument,
    /// `None` for GPU-less tests; the real GUI and headless runners always
    /// provide an `Analysis`.
    pub analysis: Option<Analysis>,
    pub playback_state: Option<PlaybackState>,
    pub loop_enabled: bool,
    pub playhead: f64,
    /// GUI canvas transform. It is document-independent and persists across
    /// document replacement; `viewport_set` updates it through the command
    /// path so the GUI and MCP see the same value.
    pub viewport: Viewport,
    /// Canvas figure size in pixels, reported by the GUI after each draw.
    /// `None` until a GUI frame has run; headless cores never set it.
    viewport_canvas_size: Option<(f32, f32)>,
    pub preferences: Preferences,
    pub preferences_store: Option<PreferencesStore>,
    /// Persisted hardware settings for known radios, restored when a device
    /// is present and kept in sync as live settings change.
    pub state: State,
    pub state_store: Option<StateStore>,
    pub prev_time: DateTime<Utc>,
    /// Monotonic revision of document structure (clips and processors). MCP
    /// writes pass the generation they read; a mismatch is `stale_document`.
    /// This is the single revision authority for both the GUI and MCP paths.
    pub generation: u64,
    /// GUI clip selection mirrored here so MCP can inspect and set it.
    pub selected_clips: BTreeSet<ClipId>,
    /// Bumped whenever an MCP command changes `selected_clips`; the GUI
    /// applies the selection when it sees a new revision.
    pub selection_revision: u64,
    /// Persistent per-clip box-selection regions in document coordinates.
    /// Used for overlays and as the default bounds for Convert, Zero, and
    /// Noise dialogs.
    pub clip_regions: BTreeMap<ClipId, ConvertPrefill>,
    /// GUI conversion dialog snapshot mirrored here for MCP inspection.
    pub convert_dialog_state: Value,
    /// GUI in-place clip edit dialog snapshot mirrored here for MCP
    /// inspection.
    pub clip_edit_dialog_state: Value,
    /// Monotonic counter bumped only when the document is replaced (new or
    /// open). Clip and processor ids restart at 0/1 per document, so frontends
    /// use this to detect a replacement and reset per-document UI state.
    pub document_epoch: u64,
    pub shutdown_requested: bool,
    pub last_hardware_error: Option<String>,
    /// Set when the analysis worker dies. Processing is disabled until a new
    /// document resets the analysis pipeline; the core itself keeps running.
    pub last_analysis_error: Option<AnalysisError>,
    pub last_active_streams: Vec<(
        usize,
        std::sync::Arc<crate::hardware::ReceiveStreamDescriptor>,
    )>,
    /// Revision of the hardware parameter snapshot sent to the capture thread.
    hardware_revision: u64,
    /// Last hardware parameter snapshot sent to the capture thread. Comparing
    /// it with `hardware_params` detects both command edits and direct writes.
    last_sent_hardware_params: Option<HardwareParams>,
    /// Recording announced to the background processing runtime.
    announced_recording: Option<RecordingId>,
    /// Clip count at the end of the previous tick. A live recording adds
    /// clips without a command, so a change bumps the generation.
    last_clip_count: usize,
    /// Device storage-buffer binding limit applied when a recording creates a
    /// clip. GPU-less cores use wgpu's conservative default.
    pub max_storage_buffer_binding_size: u64,
    /// Target captured by `AnalysisWaitBegin`, consumed by `AnalysisWaitCheck`.
    analysis_wait: Option<AnalysisWait>,
    /// Token of the current transport start. Every start and every stop
    /// advances it, so a late job stop can prove it still owns the action.
    transport_token: u64,
    /// True while a long-running MCP transport job owns playback/recording.
    /// The GUI transport controls refuse to join or replace it (D8, both
    /// directions); the GUI Stop button takes ownership by stopping.
    agent_transport: bool,
    /// Clips from a recording that was stopped outside its owning job, so the
    /// job's late `RecordingStop` can still return the finalized clips.
    last_stopped_recording: Option<(RecordingId, Vec<ClipId>)>,
    /// Whole-document undo/redo stack.
    pub history: DocumentHistory,
    /// Cached `(generation, history revision, history memory bytes)`.
    history_memory_cache: std::cell::Cell<Option<(u64, u64, u64)>>,
    /// Session clipboard shared by the GUI and MCP paths.
    pub clipboard: ClipClipboard,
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
        // State mirrors preferences alongside hardware settings; fall back to
        // preferences.json for older state files that have no preferences.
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
        for (device_id, saved) in &state.hardware.devices {
            hardware_params
                .devices
                .insert(device_id.clone(), saved.to_params());
        }
        let mut viewport = Viewport::new();
        if let Some(scale_x) = state.viewport.scale_x {
            viewport.scale_x = scale_x;
        }
        let mut document = ActiveDocument::new();
        document.spectrogram_targets = preferences.spectrogram_targets();
        crate::batch::set_processing_batch_target_ms(
            preferences.effective_processing_batch_target_ms(),
        );
        let max_storage_buffer_binding_size = match &analysis {
            Some(analysis) => analysis.max_storage_buffer_binding_size(),
            None => wgpu::Limits::default().max_storage_buffer_binding_size,
        };
        let mut analysis = analysis;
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

        Core {
            mode,
            source,
            hardware_params,
            document,
            analysis,
            playback_state: None,
            loop_enabled: false,
            playhead: 0.0,
            viewport,
            viewport_canvas_size: None,
            preferences,
            preferences_store,
            state,
            state_store,
            prev_time: Utc::now(),
            generation: 0,
            selected_clips: BTreeSet::new(),
            selection_revision: 0,
            clip_regions: BTreeMap::new(),
            convert_dialog_state: json!({ "open": false, "dialogs": [] }),
            clip_edit_dialog_state: json!({ "open": false, "dialogs": [] }),
            document_epoch: 0,
            shutdown_requested: false,
            last_hardware_error: None,
            last_analysis_error: initial_analysis_error,
            last_active_streams: Vec::new(),
            hardware_revision,
            last_sent_hardware_params,
            announced_recording: None,
            last_clip_count: 0,
            max_storage_buffer_binding_size,
            analysis_wait: None,
            transport_token: 0,
            agent_transport: false,
            last_stopped_recording: None,
            history: DocumentHistory::new(),
            history_memory_cache: std::cell::Cell::new(None),
            clipboard: ClipClipboard::new(),
        }
    }

    /// A core with no GPU device, used by unit tests that only exercise the
    /// document/tick/MCP paths.
    pub fn without_gpu(source: Option<Box<dyn SignalSource>>) -> Core {
        Core::new(AppMode::Headless, source, None, None, None)
    }

    pub fn tick(&mut self) -> f64 {
        self.tick_at(Utc::now())
    }

    /// One core tick: apply background-runtime events, mirror authored
    /// document/hardware state to the runtime, advance the playhead, and
    /// publish document updates for processor analysis. GPU-less cores poll
    /// their inline source directly. Returns the elapsed seconds since the
    /// previous tick.
    pub fn tick_at(&mut self, now: DateTime<Utc>) -> f64 {
        let dt = now.signed_duration_since(self.prev_time).as_seconds_f64();
        self.prev_time = now;

        // Live capture appends chunks outside user edits; history snapshots
        // would no longer match the document, so undo is unavailable while
        // recording and starts fresh afterwards.
        if self.is_recording() {
            self.history.clear();
        }

        let tracks_state = self.state_store.is_some();
        let runtime_attached = self.runtime_attached();
        if runtime_attached {
            if tracks_state {
                self.seed_hardware_params_from_state();
            }
            self.sync_runtime_hardware();
            self.sync_runtime_recording();
            if let Some(analysis) = &mut self.analysis {
                let loop_active = self
                    .playback_state
                    .as_ref()
                    .is_some_and(|state| state.r#loop);
                let retain_seconds = self
                    .preferences
                    .effective_continuous_recording_duration_seconds();
                analysis.set_transport(loop_active, retain_seconds);
            }
            self.apply_document_events();
            if self.playback_state.is_some() {
                self.playhead += dt;
            }
            if tracks_state {
                // A hardware open failure turns the live device inactive for
                // the rest of the session; keep the saved intent active so the
                // next startup tries the radio again.
                self.sync_and_persist_state(false);
            }
        } else {
            if tracks_state {
                self.seed_hardware_params_from_state();
            }
            if let Some(source) = &mut self.source {
                let hardware_results = source.update(&mut self.hardware_params);
                self.last_hardware_error = source.last_error();
                self.last_active_streams = hardware_results.active_streams.clone();
                let recording_id =
                    self.playback_state
                        .as_ref()
                        .and_then(|state| match &state.action {
                            PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id) => {
                                Some(Rc::clone(id))
                            }
                            PlaybackAction::Play => None,
                        });
                if recording_id.is_some() {
                    log::error!("recording stopped: a GPU device is required to store IQ samples");
                    self.stop();
                }
                // Advance the playhead during any playback state.
                if self.playback_state.is_some() {
                    self.playhead += dt;
                }
            }
            if tracks_state {
                self.sync_and_persist_state(false);
            }
        }

        self.clip_regions
            .retain(|clip_id, _| self.document.document.clips.contains_key(clip_id));

        self.document.update();

        // A recording creates clips without going through a command; make
        // that structural change visible to MCP clients.
        if self.document.document.clips.len() != self.last_clip_count {
            self.last_clip_count = self.document.document.clips.len();
            self.bump_generation();
        }

        if let Some(analysis) = &mut self.analysis {
            let document = &self.document.document;
            let active_clips = &self.document.active_clips;
            let result = analysis.process(document, active_clips, self.generation);
            if let Err(error) = result {
                self.report_analysis_error(error);
            }
        }

        if let Some(state) = &self.playback_state
            && state.r#loop
        {
            let retain_time = self.playhead
                - self
                    .preferences
                    .effective_continuous_recording_duration_seconds();
            if runtime_attached {
                // The processing runtime trims its own live mirror and
                // publishes trims as runtime events, so expiry no longer
                // depends on UI tick cadence.
            } else {
                if self.document.expire(retain_time) {
                    // Expiry trims retained clip data, which would make an
                    // older snapshot resurrect expired chunks or drop recent
                    // ones; start history fresh from the trimmed document.
                    self.history.clear();
                }
                if let Some(analysis) = &mut self.analysis {
                    let result = analysis.process_expiry(
                        &self.document.document,
                        &self.document.active_clips,
                        retain_time,
                        self.generation,
                    );
                    if let Err(error) = result {
                        self.report_analysis_error(error);
                    }
                }
            }
        }

        dt
    }

    /// Whether all capture and processing work runs on the background
    /// signal-processing runtime (a GPU device plus a signal source).
    pub(crate) fn runtime_attached(&self) -> bool {
        self.analysis
            .as_ref()
            .is_some_and(|analysis| analysis.has_source())
    }

    /// Whether this core has any signal source, inline or attached to the
    /// background runtime.
    pub fn has_source(&self) -> bool {
        self.source.is_some() || self.runtime_attached()
    }

    fn active_recording_id(&self) -> Option<RecordingId> {
        self.playback_state
            .as_ref()
            .and_then(|state| match &state.action {
                PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id) => Some(**id),
                PlaybackAction::Play => None,
            })
    }

    fn document_context(&self) -> DocumentContext {
        DocumentContext {
            spectrogram_targets: self.document.spectrogram_targets,
            allocators: self.document.allocators(),
            max_storage_buffer_binding_size: self.max_storage_buffer_binding_size,
        }
    }

    /// Mirror hardware settings to the capture thread and read its normalized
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
            if self.hardware_params != status.params {
                self.hardware_params = status.params.clone();
            }
            self.last_sent_hardware_params = Some(status.params);
            self.last_hardware_error = status.last_error;
        }
        self.last_active_streams = status.active_streams;
    }

    /// Start/stop the runtime recording session as playback state changes.
    fn sync_runtime_recording(&mut self) {
        let current = self.active_recording_id();
        if self.announced_recording == current {
            return;
        }
        if let Some(old) = self.announced_recording.take() {
            if let Some(analysis) = &mut self.analysis
                && analysis.has_source()
                && let Err(error) = analysis.stop_recording(old)
            {
                self.report_analysis_error(error);
            }
            self.apply_document_events();
        }
        if let Some(new) = current {
            let (wall_clock_start_time, document_start_time, stream_to_clip) = self
                .document
                .recording_start_info(new)
                .unwrap_or_else(|| (Utc::now(), self.playhead, BTreeMap::new()));
            let context = self.document_context();
            if let Some(analysis) = &mut self.analysis
                && analysis.has_source()
            {
                analysis.start_recording(
                    new,
                    wall_clock_start_time,
                    document_start_time,
                    stream_to_clip,
                    context,
                );
            }
            self.announced_recording = Some(new);
        }
    }

    /// Apply recording chunks and trims published by the processing runtime.
    fn apply_document_events(&mut self) {
        let events: Vec<_> = {
            let Some(analysis) = &mut self.analysis else {
                return;
            };
            let session = analysis.current_session();
            analysis
                .drain_events()
                .into_iter()
                .filter(|event| event.session() == session)
                .collect()
        };
        if events.is_empty() {
            return;
        }
        let mut unknown_recording = None;
        for event in events {
            match event {
                crate::processing::RuntimeEvent::RecordingBatch {
                    recording_id,
                    updates,
                    ..
                } => match self.document.apply_recorded_chunks(recording_id, updates) {
                    Ok(_) => {}
                    Err(RecordingUpdateError::UnknownRecording(_)) => {
                        unknown_recording = Some(recording_id);
                    }
                    Err(RecordingUpdateError::ClipCreationFailed(message)) => {
                        log::error!("recording stopped: {message}");
                        unknown_recording = Some(recording_id);
                    }
                },
                crate::processing::RuntimeEvent::RecordingTrim {
                    clip_id,
                    start_index,
                    ..
                } => {
                    if self.document.trim_recorded_clip(clip_id, start_index) {
                        self.history.clear();
                    }
                }
            }
        }
        if let Some(recording_id) = unknown_recording
            && self.active_recording_id() == Some(recording_id)
            && self.announced_recording == Some(recording_id)
        {
            log::warn!("recording {recording_id} is missing from the document; stopping playback");
            self.stop();
        }
    }

    /// Public read-only view of a receive stream's filtered meter reading.
    pub fn meter_reading(&self, stream_id: StreamId) -> Option<crate::receive_meter::MeterReading> {
        self.analysis
            .as_ref()
            .and_then(|analysis| analysis.meter_reading(stream_id))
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

    /// Advance the document revision. Every structural edit must bump exactly
    /// once, whether it originates from a core command, the GUI, or MCP; MCP
    /// clients use the value to reject writes based on a stale document.
    pub fn bump_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    /// Remove a processor and bump the document revision when one was removed.
    pub fn remove_processor(&mut self, processor_id: ProcessorId) -> Option<ProcessorParameters> {
        let before = self.document.document.clone();
        let removed = self.document.remove_processor(processor_id);
        if removed.is_some() {
            self.record_document_change(before);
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
        let before = self.document.document.clone();
        let processor_id = self
            .document
            .add_processor_at_named(parameters, start_time, name);
        self.record_document_change(before);
        processor_id
    }

    /// Apply an edit to one processor as a single document revision.
    ///
    /// In continuous mode, an edit that invalidates processing state also moves
    /// the processor's start time to the current playhead, matching the
    /// command path. Returns whether the processor changed.
    pub fn edit_processor(
        &mut self,
        processor_id: ProcessorId,
        edit: impl FnOnce(&mut ProcessorParameters),
    ) -> bool {
        let Some(before_parameters) = self
            .document
            .document
            .processors
            .get(&processor_id)
            .cloned()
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
        let invalidates = before_parameters.invalidates_processing_state(&updated);
        let before_document = self.document.document.clone();
        if let Some(parameters) = self.document.document.processors.get_mut(&processor_id) {
            *parameters = updated;
        }
        self.record_document_change(before_document);
        if invalidates && let Some(analysis) = &mut self.analysis {
            analysis.invalidate("processor edit");
        }
        true
    }

    /// Apply one typed GUI document edit through the Core revision and analysis
    /// commit path. Returns the new processor ID when an add created one.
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

    /// Record a completed GUI or command edit: push `before` onto the undo
    /// stack and advance the document generation exactly once.
    pub fn record_document_change(&mut self, before: Document) {
        self.history.record_before(before);
        self.bump_generation();
    }

    /// Whether there is a document snapshot to undo right now.
    pub fn can_undo(&self) -> bool {
        !self.is_recording() && self.history.can_undo()
    }

    /// Whether there is an undone document snapshot to redo right now.
    pub fn can_redo(&self) -> bool {
        !self.is_recording() && self.history.can_redo()
    }

    /// Undo the most recent document edit. Returns whether anything was
    /// undone. Undo is refused while recording because capture mutates the
    /// document outside edit snapshots.
    pub fn undo_document(&mut self) -> Result<bool, CoreError> {
        if self.is_recording() {
            return Err(CoreError::Busy {
                message: "cannot undo while recording".to_string(),
            });
        }
        let Some(previous) = self.history.undo(&self.document.document) else {
            return Ok(false);
        };
        self.install_document_snapshot(previous);
        Ok(true)
    }

    /// Payload bytes held only by the undo/redo stack, excluding sample chunks
    /// referenced by the live document.
    pub fn history_memory_bytes(&self) -> u64 {
        let key = (self.generation, self.history.revision());
        if let Some((generation, revision, bytes)) = self.history_memory_cache.get()
            && (generation, revision) == key
        {
            return bytes;
        }
        let bytes = self.history.memory_bytes(&self.document.document);
        self.history_memory_cache.set(Some((key.0, key.1, bytes)));
        bytes
    }

    /// Discard every undo and redo snapshot. The live document is unchanged.
    pub fn clear_history(&mut self) {
        self.history.clear();
        self.history_memory_cache.set(None);
    }

    /// Redo the most recently undone document edit. Returns whether anything
    /// was redone.
    pub fn redo_document(&mut self) -> Result<bool, CoreError> {
        if self.is_recording() {
            return Err(CoreError::Busy {
                message: "cannot redo while recording".to_string(),
            });
        }
        let Some(next) = self.history.redo(&self.document.document) else {
            return Ok(false);
        };
        self.install_document_snapshot(next);
        Ok(true)
    }

    /// Replace the live document with a history snapshot, refreshing runtime
    /// state and invalidating both graphics and analysis.
    fn install_document_snapshot(&mut self, snapshot: Document) {
        self.document.document = snapshot;
        self.document.update();
        self.last_clip_count = self.document.document.clips.len();
        self.analysis_wait = None;
        if let Some(analysis) = &mut self.analysis {
            analysis.invalidate("document undo/redo");
        }
        self.bump_generation();
    }

    /// Copy the selected clips into the session clipboard. Returns the IDs
    /// actually copied (missing IDs are ignored).
    pub fn copy_selected_clips(
        &mut self,
        selection: &std::collections::BTreeSet<ClipId>,
    ) -> Vec<ClipId> {
        self.clipboard.copy(&self.document.document, selection)
    }

    /// Cut inactive selected clips into the session clipboard and remove them
    /// from the document. Active clips stay selected and are not copied.
    pub fn cut_selected_clips(
        &mut self,
        selection: &mut std::collections::BTreeSet<ClipId>,
    ) -> bool {
        clipboard::cut_selection(&mut self.document, &mut self.clipboard, selection)
    }

    /// Paste the session clipboard's clips with their earliest retained data
    /// start at `at_time`. Returns the new clip IDs.
    pub fn paste_clips_at(&mut self, at_time: f64) -> Vec<ClipId> {
        self.clipboard.paste(&mut self.document, at_time)
    }

    /// Cut the selected inactive clips as one document revision.
    pub fn cut_selection(&mut self, selection: &mut BTreeSet<ClipId>) -> bool {
        let before = self.document.document.clone();
        let changed = self.cut_selected_clips(selection);
        if changed {
            self.record_document_change(before);
        }
        changed
    }

    /// Paste the session clipboard as one document revision.
    pub fn paste_at(&mut self, at_time: f64) -> Vec<ClipId> {
        let before = self.document.document.clone();
        let pasted = self.paste_clips_at(at_time);
        if !pasted.is_empty() {
            self.record_document_change(before);
        }
        pasted
    }

    /// Delete the selected clips that are not actively recording as one
    /// document revision. Active clips stay selected and are kept.
    pub fn delete_selected_clips(&mut self, selection: &mut BTreeSet<ClipId>) -> bool {
        let before = self.document.document.clone();
        let changed = self.document.delete_selection(selection);
        if changed {
            self.record_document_change(before);
            if let Some(analysis) = &mut self.analysis {
                analysis.invalidate("clips deleted");
            }
        }
        changed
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
        for &clip_id in &ids {
            let clip = self
                .document
                .document
                .clips
                .get(&clip_id)
                .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
            if self.document.active_clips.contains(&clip_id) {
                return Err(CoreError::invalid(format!(
                    "clip {clip_id} is still recording"
                )));
            }
            let reference_time = clip.descriptor.reference_time + time_delta;
            let frequency = clip.descriptor.frequency + frequency_delta;
            if !reference_time.is_finite() || !frequency.is_finite() {
                return Err(CoreError::invalid(format!(
                    "moving clip {clip_id} would produce a non-finite position"
                )));
            }
        }
        let before = self.document.document.clone();
        for &clip_id in &ids {
            let clip = self
                .document
                .document
                .clips
                .get_mut(&clip_id)
                .expect("clip validated above");
            let descriptor = &mut Arc::make_mut(clip).descriptor;
            descriptor.reference_time += time_delta;
            descriptor.frequency += frequency_delta;
        }
        self.record_document_change(before);
        if let Some(analysis) = &mut self.analysis {
            analysis.invalidate("clip move");
        }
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

    fn check_generation(&self, expected: Option<u64>) -> Result<(), CoreError> {
        match expected {
            Some(expected) if expected != self.generation => Err(CoreError::StaleDocument {
                expected_generation: expected,
                generation: self.generation,
            }),
            _ => Ok(()),
        }
    }

    /// Apply the system preferences to clips created from now on. Existing
    /// clips keep the settings baked at creation.
    pub fn apply_preferences_to_document(&mut self) {
        self.document.spectrogram_targets = self.preferences.spectrogram_targets();
        // The batch target is a system scheduling preference, not document
        // state: it applies to subsequent batches without touching the
        // document or resetting processing.
        crate::batch::set_processing_batch_target_ms(
            self.preferences.effective_processing_batch_target_ms(),
        );
    }

    pub fn persist_preferences(&self) {
        let Some(store) = &self.preferences_store else {
            return;
        };
        if let Err(error) = store.save(&self.preferences) {
            log::warn!("failed to save preferences: {}", error);
        }
    }

    /// Ensure saved stream settings are present in live params before the
    /// source updates, so a newly enumerated or reactivated device opens with
    /// them instead of defaults.
    fn seed_hardware_params_from_state(&mut self) {
        for (device_id, saved) in &self.state.hardware.devices {
            match self.hardware_params.devices.entry(device_id.clone()) {
                Entry::Vacant(entry) => {
                    entry.insert(saved.to_params());
                }
                Entry::Occupied(mut entry) => {
                    let device = entry.get_mut();
                    if device.rx_streams.is_empty() && !saved.rx_streams.is_empty() {
                        device.rx_streams = saved.to_params().rx_streams;
                    }
                }
            }
        }
    }

    /// Merge live hardware settings into the persisted state, keeping saved
    /// stream settings when an inactive device temporarily reports no
    /// streams and retaining devices that are not currently connected.
    ///
    /// `authoritative_device_active` is true for explicit user/MCP commands,
    /// where `active` is an intentional choice. Ticks pass false so a failed
    /// hardware activation does not erase a saved active intent.
    fn sync_hardware_state(&mut self, authoritative_device_active: bool) -> bool {
        let updates: Vec<(String, DeviceState)> = self
            .hardware_params
            .devices
            .iter()
            .map(|(device_id, params)| {
                let mut saved = DeviceState::from_params(params);
                if let Some(previous) = self.state.hardware.devices.get(device_id) {
                    if !authoritative_device_active && previous.active && !saved.active {
                        saved.active = true;
                    }
                    if saved.rx_streams.is_empty() {
                        saved.rx_streams = previous.rx_streams.clone();
                    } else if !params.active {
                        // Shutting a device down forces every live stream
                        // inactive; remember the per-stream choices so
                        // reactivating the device restores them.
                        for (live, prior) in saved.rx_streams.iter_mut().zip(&previous.rx_streams) {
                            live.active = prior.active;
                        }
                    }
                }
                (device_id.clone(), saved)
            })
            .collect();
        let mut changed = false;
        for (device_id, saved) in updates {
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
        self.state.viewport.scale_x = (self.viewport.scale_x.is_finite()
            && self.viewport.scale_x > 0.0)
            .then_some(self.viewport.scale_x);
        let Some(store) = &self.state_store else {
            return;
        };
        if let Err(error) = store.save(&self.state) {
            log::warn!("failed to save state: {}", error);
        }
    }

    /// Validate, normalize, apply, and persist a complete preferences update.
    ///
    /// Spectrogram values are validated, the processing batch target must be
    /// finite and is clamped to its supported range, and the stored preferences
    /// change only after every value passes validation.
    pub fn set_preferences(&mut self, mut preferences: Preferences) -> Result<Value, CoreError> {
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
        preferences
            .validate()
            .map_err(|error| CoreError::invalid(format!("invalid preference: {error}")))?;
        self.preferences = preferences;
        self.apply_preferences_to_document();
        self.persist_preferences();
        self.persist_state();
        Ok(preferences_json(&self.preferences))
    }

    /// Stop an active recording and finalize it in the current document.
    ///
    /// If playback state names a recording that this document no longer
    /// contains, the recording cannot be finalized cleanly, so the caller must
    /// refuse the document replacement rather than drop the capture.
    fn finalize_recording_before_document_switch(&mut self) -> Result<(), CoreError> {
        if !self.is_recording() {
            return Ok(());
        }
        let recording_id = match self.playback_state.as_ref().map(|state| &state.action) {
            Some(PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id)) => **id,
            Some(PlaybackAction::Play) | None => return Ok(()),
        };
        if !self.document.is_recording_known(recording_id) {
            return Err(CoreError::RecordingNotFinalized {
                message: format!(
                    "active recording {recording_id} is not present in the document; \
                     refusing to replace the document and lose the capture"
                ),
            });
        }
        // Dropping the playback state releases the recording's last strong
        // reference, so the old document can finalize it (remove its metadata
        // and clear its active-clip markers).
        self.stop();
        self.document.update();
        Ok(())
    }

    fn replace_document(&mut self, document: ActiveDocument) {
        self.document = document;
        self.history.clear();
        self.apply_preferences_to_document();
        if let Some(analysis) = &mut self.analysis {
            analysis.reset();
        }
        self.announced_recording = None;
        // Playback state referred to the old document; reset everything that
        // can outlive the swap so the next tick starts from a clean slate.
        self.playback_state = None;
        self.loop_enabled = false;
        self.playhead = 0.0;
        self.last_clip_count = 0;
        self.analysis_wait = None;
        self.last_active_streams.clear();
        // Transport ownership and any externally finalized recording belong to
        // the replaced document.
        self.agent_transport = false;
        self.transport_token = self.transport_token.wrapping_add(1);
        self.last_stopped_recording = None;
        // Regions are document-scoped and clip IDs restart per document.
        self.clip_regions.clear();
        // A replaced document also gets a fresh analysis worker.
        self.last_analysis_error = None;
        self.document_epoch = self.document_epoch.wrapping_add(1);
        self.bump_generation();
    }

    pub fn new_document(&mut self) -> Result<(), CoreError> {
        self.finalize_recording_before_document_switch()?;
        self.replace_document(ActiveDocument::new());
        Ok(())
    }

    /// Clear all clips and the processors bound to specific clips, keeping
    /// processors that apply to all matching clips. Resets the playhead and
    /// analysis for a fresh continuous recording without replacing the document or
    /// restarting IDs.
    pub fn clear_clips_for_loop_recording(&mut self) {
        self.document.clear_clips_and_specific_processors();
        self.history.clear();
        if let Some(analysis) = &mut self.analysis {
            analysis.reset();
        }
        self.announced_recording = None;
        self.playback_state = None;
        self.playhead = 0.0;
        self.last_clip_count = 0;
        self.analysis_wait = None;
        self.last_active_streams.clear();
        self.agent_transport = false;
        self.transport_token = self.transport_token.wrapping_add(1);
        self.last_stopped_recording = None;
        self.bump_generation();
    }

    pub fn open_document(&mut self, path: &std::path::Path) -> Result<(), CoreError> {
        // Load before stopping so a bad path leaves an active recording alone.
        let loaded = match &self.analysis {
            Some(analysis) => {
                ActiveDocument::load_from_file(path, analysis.device(), analysis.queue())
            }
            None => ActiveDocument::load_from_file_without_gpu(path),
        };
        let document = loaded.map_err(|error| match error {
            crate::document::LoadError::GpuUnavailable => CoreError::Unavailable {
                message: format!("failed to open {}: {error}", path.display()),
            },
            error => CoreError::Io {
                message: format!("failed to open {}: {error}", path.display()),
            },
        })?;
        // The loader cannot know the device. Reject descriptors whose baked
        // spectrogram settings would panic in `ClipGraphics` before installing
        // the document.
        document
            .validate_for_device(self.max_storage_buffer_binding_size)
            .map_err(|error| CoreError::Io {
                message: format!("failed to open {}: {error}", path.display()),
            })?;
        self.finalize_recording_before_document_switch()?;
        self.replace_document(document);
        Ok(())
    }

    pub fn save_document(&self, path: &std::path::Path) -> Result<(), CoreError> {
        self.document
            .save_to_file(path)
            .map_err(|error| CoreError::Io {
                message: format!("failed to save {}: {error}", path.display()),
            })
    }

    /// Start recording from the current playhead. Returns the recording ID;
    /// callers keep it alive in `playback_state`.
    pub fn start_recording(&mut self) -> Rc<RecordingId> {
        self.history.clear();
        let now = Utc::now();
        let recording_id = self.document.record(now, self.playhead);
        let recording_id_value = *recording_id;
        let (wall_clock_start_time, document_start_time, stream_to_clip) = self
            .document
            .recording_start_info(recording_id_value)
            .unwrap_or_else(|| (now, self.playhead, BTreeMap::new()));
        let context = self.document_context();
        if let Some(analysis) = &mut self.analysis
            && analysis.has_source()
        {
            analysis.start_recording(
                recording_id_value,
                wall_clock_start_time,
                document_start_time,
                stream_to_clip,
                context,
            );
            self.announced_recording = Some(recording_id_value);
        }
        self.bump_generation();
        recording_id
    }

    pub fn stop(&mut self) {
        let recording_id = self.active_recording_id();
        if let Some(recording_id) = recording_id
            && self.announced_recording == Some(recording_id)
        {
            if let Some(analysis) = &mut self.analysis
                && analysis.has_source()
                && let Err(error) = analysis.stop_recording(recording_id)
            {
                self.report_analysis_error(error);
            }
            self.announced_recording = None;
            // Apply the chunks committed before the stop barrier so the
            // finalized clip ids below include every captured clip.
            self.apply_document_events();
        }
        // Preserve a recording's clip ids before dropping its last strong
        // reference, so a job whose recording was stopped externally can still
        // return the finalized clips.
        let was_recording = if let Some(recording_id) = recording_id {
            let clip_ids = self.document.recording_clip_ids(recording_id);
            self.last_stopped_recording = Some((recording_id, clip_ids));
            true
        } else {
            false
        };
        if was_recording {
            // Finalize capture before any new edit can be undone; snapshots
            // recorded during capture may predate appended chunks.
            self.history.clear();
        }
        self.loop_enabled = false;
        self.playback_state = None;
        self.agent_transport = false;
        self.transport_token = self.transport_token.wrapping_add(1);
        self.bump_generation();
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
        match command {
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
                self.hardware_params.enumerate = true;
                Ok(json!({ "enumerate_requested": true }))
            }
            CoreCommand::HardwareGetState => Ok(self.hardware_state_json()),
            CoreCommand::HardwareConfigure {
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
                device_id,
                stream_index,
                active,
            } => self.set_hardware_active(device_id, stream_index, active),
            CoreCommand::ViewportGet => Ok(self.viewport_json()),
            CoreCommand::ViewportSet {
                center_frequency,
                frequency_span,
                center_time,
                time_span,
            } => self.set_viewport(center_frequency, frequency_span, center_time, time_span),
            CoreCommand::SelectionGet => Ok(self.selection_json()),
            CoreCommand::SelectionSet {
                clip_ids,
                generation,
            } => self.set_selection(clip_ids, generation),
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
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentGetState => Ok(self.document_state_json()),
            CoreCommand::DocumentListClips => Ok(json!({
                "generation": self.generation,
                "clips": self.clips_json(),
            })),
            CoreCommand::DocumentGetClip { clip_id } => {
                let clip = self
                    .document
                    .document
                    .clips
                    .get(&clip_id)
                    .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
                Ok(clip_json(
                    clip_id,
                    clip,
                    self.document.active_clips.contains(&clip_id),
                ))
            }
            CoreCommand::DocumentDeleteClips {
                clip_ids,
                generation,
            } => {
                self.check_generation(generation)?;
                let mut deleted = Vec::new();
                for clip_id in clip_ids {
                    if !self.document.document.clips.contains_key(&clip_id) {
                        return Err(CoreError::not_found("clip", clip_id));
                    }
                    if self.document.active_clips.contains(&clip_id) {
                        return Err(CoreError::invalid(format!(
                            "clip {clip_id} is still recording"
                        )));
                    }
                    deleted.push(clip_id);
                }
                let before = self.document.document.clone();
                for clip_id in &deleted {
                    self.document.document.clips.remove(clip_id);
                }
                let removed_processors =
                    self.document.document.remove_processors_for_missing_clips();
                if !deleted.is_empty() || removed_processors {
                    self.record_document_change(before);
                }
                Ok(json!({
                    "deleted": deleted,
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentCopyClips { clip_ids } => {
                let mut ids = Vec::with_capacity(clip_ids.len());
                for clip_id in clip_ids {
                    if !self.document.document.clips.contains_key(&clip_id) {
                        return Err(CoreError::not_found("clip", clip_id));
                    }
                    ids.push(clip_id);
                }
                let selection: std::collections::BTreeSet<ClipId> = ids.into_iter().collect();
                let copied = self.copy_selected_clips(&selection);
                Ok(json!({
                    "copied": copied,
                    "clipboard_count": self.clipboard.clip_count(),
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentCutClips {
                clip_ids,
                generation,
            } => {
                self.check_generation(generation)?;
                let mut ids = Vec::with_capacity(clip_ids.len());
                for clip_id in clip_ids {
                    if !self.document.document.clips.contains_key(&clip_id) {
                        return Err(CoreError::not_found("clip", clip_id));
                    }
                    if self.document.active_clips.contains(&clip_id) {
                        return Err(CoreError::invalid(format!(
                            "clip {clip_id} is still recording"
                        )));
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
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentPasteClips { time, generation } => {
                self.check_generation(generation)?;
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
                        "generation": self.generation,
                    }));
                }
                let pasted = self.paste_at(at_time);
                let clips: Vec<Value> = pasted
                    .iter()
                    .filter_map(|clip_id| {
                        self.document
                            .document
                            .clips
                            .get(clip_id)
                            .map(|clip| clip_json(*clip_id, clip, false))
                    })
                    .collect();
                Ok(json!({
                    "pasted": pasted,
                    "clips": clips,
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentUndo => {
                let undone = self.undo_document()?;
                Ok(json!({
                    "undone": undone,
                    "generation": self.generation,
                    "can_undo": self.can_undo(),
                    "can_redo": self.can_redo(),
                }))
            }
            CoreCommand::DocumentRedo => {
                let redone = self.redo_document()?;
                Ok(json!({
                    "redone": redone,
                    "generation": self.generation,
                    "can_undo": self.can_undo(),
                    "can_redo": self.can_redo(),
                }))
            }
            CoreCommand::DocumentSetClipName {
                clip_id,
                name,
                generation,
            } => {
                self.check_generation(generation)?;
                let before = self.document.document.clone();
                let changed = {
                    let clip = self
                        .document
                        .document
                        .clips
                        .get_mut(&clip_id)
                        .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
                    let clip = std::sync::Arc::make_mut(clip);
                    let changed = clip.descriptor.name != name;
                    clip.descriptor.name = name.clone();
                    changed
                };
                if changed {
                    self.record_document_change(before);
                }
                Ok(json!({
                    "clip_id": clip_id,
                    "name": name,
                    "generation": self.generation,
                }))
            }
            CoreCommand::DocumentMoveClips {
                clip_ids,
                time_delta,
                frequency_delta,
                generation,
            } => {
                self.check_generation(generation)?;
                let ids = self.move_clips_by(&clip_ids, time_delta, frequency_delta)?;
                let clips: Vec<Value> = ids
                    .iter()
                    .filter_map(|clip_id| {
                        self.document
                            .document
                            .clips
                            .get(clip_id)
                            .map(|clip| clip_json(*clip_id, clip, false))
                    })
                    .collect();
                Ok(json!({
                    "moved": ids,
                    "clips": clips,
                    "generation": self.generation,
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
                generation,
            } => {
                self.check_generation(generation)?;
                let clip = match source_clip {
                    Some(clip) => clip,
                    None => self
                        .document
                        .document
                        .clips
                        .get(&clip_id)
                        .cloned()
                        .ok_or_else(|| CoreError::not_found("clip", clip_id))?,
                };
                if !keep_original
                    && self.document.document.clips.contains_key(&clip_id)
                    && self.document.active_clips.contains(&clip_id)
                {
                    return Err(CoreError::invalid(format!(
                        "clip {clip_id} is still recording"
                    )));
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
                let (mut converted, metadata) = crate::clip_convert::convert_clip(
                    analysis.device(),
                    analysis.queue(),
                    &clip,
                    String::new(),
                    &request,
                    self.document.spectrogram_targets,
                    self.max_storage_buffer_binding_size,
                )
                .map_err(|error| match error {
                    crate::clip_convert::ConvertError::Gpu(_) => {
                        CoreError::invalid(error.to_string())
                    }
                    other => CoreError::invalid(other.to_string()),
                })?;
                let name = self.document.allocate_clip_name().ok_or_else(|| {
                    CoreError::invalid("clip name counter overflow; cannot create converted clip")
                })?;
                converted.descriptor.name = name;
                let before = self.document.document.clone();
                let new_clip_id = self
                    .document
                    .insert_clip(std::sync::Arc::new(converted.clone()));
                let mut deleted_original = false;
                if !keep_original && self.document.document.clips.remove(&clip_id).is_some() {
                    self.document.document.remove_processors_for_missing_clips();
                    deleted_original = true;
                }
                self.record_document_change(before);
                let clip_value = clip_json(
                    new_clip_id,
                    self.document
                        .document
                        .clips
                        .get(&new_clip_id)
                        .expect("converted clip inserted"),
                    false,
                );
                Ok(json!({
                    "clip_id": new_clip_id,
                    "clip": clip_value,
                    "generation": self.generation,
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
                generation,
            } => {
                self.check_generation(generation)?;
                let clip = self
                    .document
                    .document
                    .clips
                    .get(&clip_id)
                    .cloned()
                    .ok_or_else(|| CoreError::not_found("clip", clip_id))?;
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
                    crate::clip_convert::edit_clip_region(
                        analysis.device(),
                        analysis.queue(),
                        clip.as_ref(),
                        &request,
                        kind,
                        seed,
                    )
                    .map_err(|error| CoreError::invalid(error.to_string()))?
                };
                let before = self.document.document.clone();
                if let Some(slot) = self.document.document.clips.get_mut(&clip_id) {
                    *slot = std::sync::Arc::new(edited.clone());
                }
                self.record_document_change(before);
                if let Some(analysis) = &mut self.analysis {
                    analysis.invalidate("clip region edit");
                }
                let clip_value = clip_json(
                    clip_id,
                    self.document
                        .document
                        .clips
                        .get(&clip_id)
                        .expect("edited clip stored"),
                    false,
                );
                Ok(json!({
                    "clip_id": clip_id,
                    "clip": clip_value,
                    "generation": self.generation,
                    "edit": metadata,
                }))
            }
            CoreCommand::DocumentGetProcessors => Ok(json!({
                "generation": self.generation,
                "processors": self.processors_json(),
            })),
            CoreCommand::DocumentSetProcessor {
                processor_id,
                patch,
                generation,
            } => {
                self.check_generation(generation)?;
                self.set_processor(processor_id, patch)
            }
            CoreCommand::PreferencesGet => Ok(preferences_json(&self.preferences)),
            CoreCommand::PreferencesSet {
                target_bin_width_hz,
                averaging_count,
                processing_batch_target_ms,
                continuous_recording_duration_seconds,
            } => {
                let mut preferences = self.preferences.clone();
                if let Some(value) = target_bin_width_hz {
                    preferences.spectrogram.target_bin_width_hz = value;
                }
                if let Some(value) = averaging_count {
                    preferences.spectrogram.averaging_count = value;
                }
                if let Some(value) = processing_batch_target_ms {
                    preferences.processing_batch_target_ms = value;
                }
                if let Some(value) = continuous_recording_duration_seconds {
                    preferences.continuous_recording_duration_seconds = value;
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
        }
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

    fn set_selection(&mut self, clip_ids: Vec<ClipId>, generation: Option<u64>) -> CoreReply {
        if self.mode != AppMode::Gui {
            return Err(CoreError::Unavailable {
                message: "clip selection is only available in the GUI".to_string(),
            });
        }
        self.check_generation(generation)?;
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

        if let Some(span) = frequency_span {
            self.viewport.scale_y = height / span;
        }
        let center_frequency = center_frequency.unwrap_or(old_center_frequency);
        self.viewport.translation_y = center_frequency * self.viewport.scale_y + height / 2.0;

        Ok(self.viewport_json())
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
                | CoreCommand::DocumentMoveClips { .. }
                | CoreCommand::DocumentConvertClip { .. }
                | CoreCommand::DocumentEditClipRegion { .. }
                | CoreCommand::DocumentSetProcessor { .. }
                | CoreCommand::PreferencesSet { .. }
                | CoreCommand::SpectrogramRenderPng { .. }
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
        self.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        });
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
        let target_revision = target_revision.unwrap_or(self.generation);
        if target_revision > self.generation {
            return Err(CoreError::invalid(format!(
                "target_revision {target_revision} is newer than the current \
                 document generation {}",
                self.generation
            )));
        }
        if let Some(processor_id) = processor_id {
            let parameters = self
                .document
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
        let ends = self
            .document
            .document
            .clips
            .iter()
            .map(|(clip_id, clip)| (*clip_id, clip.chunks.end_index()))
            .collect();
        self.analysis_wait = Some(AnalysisWait {
            processor_id,
            target_revision,
            generation_at_start: self.generation,
            document_epoch: self.document_epoch,
            ends,
        });
        Ok(json!({
            "target_revision": target_revision,
            "generation": self.generation,
            "processor_id": processor_id,
        }))
    }

    fn analysis_wait_check(&mut self) -> CoreReply {
        let Some(target) = self.analysis_wait.clone() else {
            return Err(CoreError::invalid(
                "no processor wait is in progress; call begin first",
            ));
        };
        if target.document_epoch != self.document_epoch {
            self.analysis_wait = None;
            return Err(CoreError::StaleDocument {
                expected_generation: target.target_revision,
                generation: self.generation,
            });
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
        // Clip deletion bumps the generation but not the document epoch, so a
        // captured clip can vanish while the wait is in progress. Drop those
        // targets: the worker no longer publishes a position for them, and
        // keeping them would make `processed_through` return false until the
        // wait timed out even though no work remains for them.
        let mut removed_clips = Vec::new();
        let mut remaining_ends = BTreeMap::new();
        for (clip_id, end) in &target.ends {
            if self.document.document.clips.contains_key(clip_id) {
                remaining_ends.insert(*clip_id, *end);
            } else {
                removed_clips.push(*clip_id);
            }
        }
        let idle = analysis.processed_through(
            target.processor_id,
            &remaining_ends,
            target.generation_at_start,
        );
        Ok(json!({
            "idle": idle,
            "state": if idle { "idle" } else { "processing" },
            "target_revision": target.target_revision,
            "generation": self.generation,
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
            .document
            .document
            .clips
            .get(&clip_id)
            .cloned()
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
        let metadata = crate::spectrogram_render::render_clip_png(
            analysis.device(),
            analysis.queue(),
            &clip,
            &request,
        )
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

    /// Resolve a receive stream index, defaulting to the only stream.
    fn resolve_hardware_stream(
        &self,
        device_id: &str,
        stream_index: Option<usize>,
    ) -> Result<usize, CoreError> {
        let device = self
            .hardware_params
            .devices
            .get(device_id)
            .ok_or_else(|| CoreError::not_found("hardware_device", device_id))?;
        match stream_index {
            Some(index) => {
                if index < device.rx_streams.len() {
                    Ok(index)
                } else {
                    Err(CoreError::not_found("hardware_stream", index))
                }
            }
            None => match device.rx_streams.len() {
                0 => Err(CoreError::Unavailable {
                    message: format!(
                        "device {device_id:?} has no receive streams; activate the device first"
                    ),
                }),
                1 => Ok(0),
                _ => Err(CoreError::invalid(format!(
                    "device {device_id:?} has multiple receive streams; specify stream_index"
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
        device_id: Option<String>,
        stream_index: Option<usize>,
        patch: HardwareStreamPatch,
    ) -> CoreReply {
        let device_id = self.resolve_hardware_device(device_id.as_deref())?;
        if patch.is_empty() {
            return Err(CoreError::invalid(
                "no hardware fields were provided to configure",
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
            Some(self.resolve_hardware_stream(&device_id, stream_index)?)
        } else {
            None
        };

        // Validate every field before mutating anything.
        let mut validated_gains = Vec::new();
        {
            let stream = stream_index.and_then(|index| {
                self.hardware_params
                    .devices
                    .get(&device_id)
                    .and_then(|device| device.rx_streams.get(index))
            });
            if let Some(stream) = stream {
                let index = stream_index.expect("stream resolved above");
                if let Some(value) = frequency {
                    Self::validate_hardware_value(
                        "frequency",
                        value,
                        stream.frequency_min,
                        stream.frequency_max,
                    )?;
                }
                if let Some(value) = sample_rate {
                    Self::validate_hardware_value(
                        "sample_rate",
                        value,
                        stream.sample_rate_min,
                        stream.sample_rate_max,
                    )?;
                }
                if let Some(value) = bandwidth {
                    Self::validate_hardware_value(
                        "bandwidth",
                        value,
                        stream.bandwidth_min,
                        stream.bandwidth_max,
                    )?;
                }
                if let Some(gains) = &gains {
                    for (name, value) in gains {
                        let gain = stream.gains.get(name).ok_or_else(|| {
                            CoreError::invalid(format!(
                                "unsupported gain {name:?} for device {device_id:?} \
                                 stream {index}"
                            ))
                        })?;
                        Self::validate_hardware_value(
                            &format!("gain {name:?}"),
                            *value,
                            gain.min,
                            gain.max,
                        )?;
                        validated_gains.push((name.clone(), *value));
                    }
                }
                if let Some(format) = sample_format
                    && !stream.available_sample_formats.is_empty()
                    && !stream.available_sample_formats.contains(&format)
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
        }

        let device = self
            .hardware_params
            .devices
            .get_mut(&device_id)
            .expect("device resolved above");
        if let Some(index) = stream_index {
            if active == Some(true) {
                device.active = true;
            }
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
                stream.sample_format = Some(format);
                if format_changed && full_scale.is_none() {
                    stream.full_scale = Some(effective_full_scale(
                        format,
                        None,
                        stream.native_sample_format,
                        stream.native_full_scale,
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
                    gain.value = value;
                }
            }
            if let Some(active) = active {
                stream.active = active;
            }
        } else if let Some(active) = active {
            // No stream fields or index: the flag targets the device.
            device.active = active;
            if !active {
                for stream in &mut device.rx_streams {
                    stream.active = false;
                }
            }
        }
        self.sync_and_persist_state(true);

        Ok(self.hardware_state_json())
    }

    fn set_hardware_active(
        &mut self,
        device_id: Option<String>,
        stream_index: Option<usize>,
        active: bool,
    ) -> CoreReply {
        let device_id = self.resolve_hardware_device(device_id.as_deref())?;
        if let Some(stream_index) = stream_index {
            let index = self.resolve_hardware_stream(&device_id, Some(stream_index))?;
            let device = self
                .hardware_params
                .devices
                .get_mut(&device_id)
                .expect("device resolved above");
            if active {
                device.active = true;
            }
            device.rx_streams[index].active = active;
        } else {
            let device = self
                .hardware_params
                .devices
                .get_mut(&device_id)
                .expect("device resolved above");
            device.active = active;
            if !active {
                for stream in &mut device.rx_streams {
                    stream.active = false;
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
                device_id,
                stream_index,
                patch,
            } => self
                .configure_hardware(device_id, stream_index, patch)
                .map(|_| ()),
            HardwareEditIntent::SetActive {
                device_id,
                stream_index,
                active,
            } => self
                .set_hardware_active(device_id, stream_index, active)
                .map(|_| ()),
            HardwareEditIntent::Enumerate => {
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
        let recording_id_value = *recording_id;
        self.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
        self.agent_transport = true;
        self.transport_token = self.transport_token.wrapping_add(1);
        Ok(json!({
            "recording_id": recording_id_value,
            "generation": self.generation,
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
            Some(PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id)) => Some(**id),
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
        // Collect the recording's clips while the recording canary is alive;
        // stopping drops it and the recording bookkeeping.
        let mut clip_ids = self.document.recording_clip_ids(recording_id);
        clip_ids.sort_unstable();
        self.stop();
        // The normal path finalizes here; do not leave an external-stop
        // salvage entry for the same recording.
        self.last_stopped_recording = None;
        self.document.update();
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
        if let Some(name) = &name {
            for (index, clip_id) in clip_ids.iter().enumerate() {
                let Some(clip) = self.document.document.clips.get_mut(clip_id) else {
                    continue;
                };
                let value = if clip_ids.len() == 1 {
                    name.clone()
                } else {
                    format!("{name} {}", index + 1)
                };
                std::sync::Arc::make_mut(clip).descriptor.name = value;
            }
            self.bump_generation();
        }

        let mut clips = Vec::new();
        let mut start_time: Option<f64> = None;
        let mut end_time: Option<f64> = None;
        for clip_id in clip_ids {
            let Some(clip) = self.document.document.clips.get(clip_id) else {
                continue;
            };
            let start = clip.descriptor.time(clip.chunks.start_index() as f64);
            let end = clip.descriptor.time(clip.chunks.end_index() as f64);
            start_time = Some(start_time.map_or(start, |value| value.min(start)));
            end_time = Some(end_time.map_or(end, |value| value.max(end)));
            clips.push(clip_json(*clip_id, clip, false));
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
            "generation": self.generation,
            "saved": saved,
            "stopped": true,
        }))
    }

    fn set_processor(&mut self, processor_id: Option<ProcessorId>, patch: Value) -> CoreReply {
        #[derive(Deserialize)]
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
        impl Default for ProcessorPatch {
            fn default() -> Self {
                ProcessorPatch {
                    name: None,
                    enabled: None,
                    associated_clip: None,
                    start_time: None,
                    end_time: None,
                    processor_type: None,
                }
            }
        }

        let patch: ProcessorPatch = serde_json::from_value(patch)
            .map_err(|error| CoreError::invalid(format!("invalid processor patch: {error}")))?;

        // Validate the association before mutating anything. Creating the
        // processor first and validating afterwards would leave a phantom
        // processor, an advanced id counter, and an unchanged generation when
        // the clip is missing.
        if let Some(Some(clip_id)) = patch.associated_clip {
            if !self.document.document.clips.contains_key(&clip_id) {
                return Err(CoreError::not_found("clip", clip_id));
            }
        }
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

        let before = self.document.document.clone();
        let continuous_start_time = self.loop_enabled.then_some(self.playhead);
        let mut created = false;
        let processor_id = match processor_id {
            Some(id) => {
                if !self.document.document.processors.contains_key(&id) {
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
                let processor_id = self.document.add_processor_at(parameters, start_time);
                if let Some(end_time) = patch.end_time
                    && let Some(parameters) =
                        self.document.document.processors.get_mut(&processor_id)
                {
                    parameters.end_time = end_time;
                }
                processor_id
            }
        };

        let mut changed = created;
        let processor = {
            let parameters = self
                .document
                .document
                .processors
                .get_mut(&processor_id)
                .expect("processor existence checked above");
            let before_parameters = parameters.clone();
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
            if !created
                && patch.start_time.is_none()
                && before_parameters.start_time == parameters.start_time
                && before_parameters.end_time == parameters.end_time
                && before_parameters.invalidates_processing_state(parameters)
                && let Some(start_time) = continuous_start_time
            {
                parameters.start_time = Some(start_time);
                changed = true;
            }
            processor_json(processor_id, parameters)
        };

        if changed {
            self.record_document_change(before);
        }
        Ok(json!({
            "processor_id": processor_id,
            "generation": self.generation,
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
                        let gains: BTreeMap<String, Value> = stream
                            .gains
                            .iter()
                            .map(|(name, gain)| {
                                (
                                    name.clone(),
                                    json!({ "value": gain.value, "min": gain.min, "max": gain.max }),
                                )
                            })
                            .collect();
                        let selected_format = stream.sample_format;
                        let full_scale = selected_format.map(|format| {
                            effective_full_scale(
                                format,
                                stream.full_scale,
                                stream.native_sample_format,
                                stream.native_full_scale,
                            )
                        });
                        json!({
                            "index": index,
                            "active": stream.active,
                            "sample_rate": stream.sample_rate,
                            "frequency": stream.frequency,
                            "bandwidth": stream.bandwidth,
                            "gains": gains,
                            "sample_format": selected_format.map(IqSampleFormat::as_str),
                            "full_scale": full_scale,
                            "dc_block": stream.dc_block,
                            "native_sample_format": stream
                                .native_sample_format
                                .map(IqSampleFormat::as_str),
                            "native_full_scale": stream.native_full_scale,
                            "available_sample_formats": stream
                                .available_sample_formats
                                .iter()
                                .map(|format| format.as_str())
                                .collect::<Vec<_>>(),
                        })
                    })
                    .collect();
                json!({
                    "id": id,
                    "active": device.active,
                    "rx_streams": streams,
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
        self.document
            .document
            .clips
            .iter()
            .map(|(clip_id, clip)| {
                clip_json(*clip_id, clip, self.document.active_clips.contains(clip_id))
            })
            .collect()
    }

    pub fn processors_json(&self) -> Vec<Value> {
        self.document
            .document
            .processors
            .iter()
            .map(|(processor_id, parameters)| processor_json(*processor_id, parameters))
            .collect()
    }

    pub fn document_state_json(&self) -> Value {
        json!({
            "generation": self.generation,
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
            "generation": self.generation,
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

fn clip_json(clip_id: ClipId, clip: &std::sync::Arc<crate::document::Clip>, active: bool) -> Value {
    let descriptor = &clip.descriptor;
    let (sample_format, full_scale) = match clip.chunks.front() {
        Some(chunk) => (Some(chunk.format().as_str()), Some(chunk.full_scale())),
        None => (None, None),
    };
    json!({
        "clip_id": clip_id,
        "name": descriptor.name,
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

    fn gpu_core(source: Option<Box<dyn SignalSource>>) -> Option<Core> {
        let (device, queue) = crate::test_gpu::gpu()?;
        Some(Core::new(
            AppMode::Headless,
            source,
            Some(Analysis::new(device, queue)),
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
        assert_eq!(core.generation, 0);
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
            assert_eq!(core.generation, 1);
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
        let recording = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording),
        });

        let generation_before = core.generation;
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

        assert!(
            core.generation > generation_before,
            "live capture must bump the document generation"
        );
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
        assert!(!clips[0].chunks.is_empty());
        assert_eq!(clips[0].descriptor.name, "Clip 1");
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
        assert_eq!(stream["gains"]["LNA"]["value"], 24.0);
        assert_eq!(stream["gains"]["VGA"]["value"], 30.0);
        assert_eq!(stream["gains"]["AMP"]["value"], 10.0);
        assert_eq!(stream["active"], true);

        // The next tick applies the configuration to the emitted descriptor.
        core.tick();
        assert_eq!(core.last_active_streams[0].1.frequency, 110_000_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 20_000_000.0);
    }

    #[test]
    fn hardware_configure_validation_leaves_state_unchanged() {
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();
        core.execute(CoreCommand::HardwareConfigure {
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
                    },
                )]),
            },
            viewport: crate::state::ViewportState {
                scale_x: Some(2500.0),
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
        assert_eq!(core.viewport.scale_x, 2500.0);
        core.tick();

        let state = core.hardware_state_json();
        let stream = &state["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 101_500_000.0);
        assert_eq!(stream["sample_rate"], 1_200_000.0);
        assert_eq!(stream["bandwidth"], 1_000_000.0);
        assert_eq!(stream["sample_format"], "f32");
        assert_eq!(stream["dc_block"], true);
        assert_eq!(stream["gains"]["LNA"]["value"], 25.0);
        assert_eq!(state["devices"][0]["active"], true);

        assert_eq!(core.last_active_streams.len(), 1);
        assert_eq!(core.last_active_streams[0].1.frequency, 101_500_000.0);
        assert_eq!(core.last_active_streams[0].1.sample_rate, 1_200_000.0);

        // The restored values remain the persisted state.
        let reloaded = store.load().state;
        assert_eq!(
            reloaded.hardware.devices[SyntheticSource::DEVICE_ID],
            saved.hardware.devices[SyntheticSource::DEVICE_ID]
        );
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
                devices: BTreeMap::from([(
                    "radio".to_string(),
                    DeviceState {
                        active: false,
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
                    },
                )]),
            },
            viewport: Default::default(),
            preferences: None,
        };
        store.save(&saved).unwrap();

        let mut core = Core::new(AppMode::Headless, None, None, None, Some(store));
        // Hardware clears stream parameters while a device is inactive.
        let device = core.hardware_params.devices.get_mut("radio").unwrap();
        device.rx_streams.clear();
        core.seed_hardware_params_from_state();

        let device = &core.hardware_params.devices["radio"];
        assert_eq!(device.rx_streams.len(), 1);
        assert_eq!(device.rx_streams[0].frequency, Some(95_000_000.0));
        assert_eq!(device.rx_streams[0].sample_rate, Some(1_500_000.0));
        assert!(device.rx_streams[0].active);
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
            processing_batch_target_ms: Some(30.0),
            continuous_recording_duration_seconds: None,
        })
        .unwrap();

        let persisted = state_store
            .load()
            .state
            .preferences
            .expect("preferences are mirrored into state");
        assert_eq!(persisted.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(persisted.spectrogram.averaging_count, 4);
        assert_eq!(persisted.processing_batch_target_ms, 30.0);
        assert!(preferences_path.exists());

        // A hardware edit saves the current preferences alongside it.
        core.execute(CoreCommand::HardwareConfigure {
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
        assert_eq!(restored.preferences.processing_batch_target_ms, 30.0);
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
        assert!(result["generation"].is_number());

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
    fn loop_expiry_trims_without_touching_graphics() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Chunk, Clip, ClipDescriptor};
        use crate::hardware::RawIqSamples;
        use std::sync::atomic::Ordering;

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping loop expiry graphics test");
            return;
        };
        let mut core = Core::without_gpu(None);
        let descriptor = ClipDescriptor {
            name: "Clip".into(),
            frequency: 0.0,
            sample_rate: 128.0,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 128,
            averaging_count: 2,
        };
        let chunk = Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(Vec::new().into_boxed_slice()),
        );
        let mut chunks = ChunkedDeque::new();
        for _ in 0..4 {
            chunks.push_back(chunk.clone());
        }
        core.document
            .document
            .clips
            .insert(0, std::sync::Arc::new(Clip { descriptor, chunks }));
        core.playhead = 122.5;
        core.playback_state = Some(PlaybackState {
            r#loop: true,
            action: PlaybackAction::Play,
        });

        let calls_before = crate::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        let start = core.prev_time;
        core.tick_at(start + chrono::Duration::milliseconds(1));
        let calls_after = crate::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);

        assert_eq!(
            core.document.document.clips[&0].chunks.start_index(),
            0,
            "non-recording clips must not be expired"
        );
        assert_eq!(
            calls_before, calls_after,
            "the core tick must not touch graphics"
        );

        // A clip that is actively recording is part of the continuous window
        // and still expires normally.
        core.document.active_clips.insert(0);
        assert!(core.document.expire(122.5 - 120.0));
        assert_eq!(
            core.document.document.clips[&0].chunks.start_index(),
            2,
            "active recording clips expire from the continuous window"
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
    fn stale_generation_is_rejected_before_touching_ids() {
        let mut core = Core::without_gpu(None);
        core.new_document().unwrap();
        let current = core.generation;
        let reply = core.execute(CoreCommand::DocumentSetClipName {
            clip_id: 99,
            name: "x".into(),
            generation: Some(current - 1),
        });
        assert!(matches!(
            reply,
            Err(CoreError::StaleDocument {
                expected_generation,
                generation,
            }) if expected_generation == current - 1 && generation == current
        ));
    }

    #[test]
    fn preferences_set_validates_and_applies_targets() {
        let mut core = Core::without_gpu(None);
        let reply = core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: Some(250.0),
            averaging_count: Some(4),
            processing_batch_target_ms: Some(30.0),
            continuous_recording_duration_seconds: None,
        });
        assert!(reply.is_ok());
        assert_eq!(core.document.spectrogram_targets.target_bin_width, 250.0);
        assert_eq!(core.document.spectrogram_targets.averaging_count, 4);
        assert_eq!(core.preferences.processing_batch_target_ms, 30.0);

        // The batch target is not document state: changing it leaves the
        // document generation untouched.
        let generation = core.generation;
        assert!(
            core.execute(CoreCommand::PreferencesSet {
                target_bin_width_hz: None,
                averaging_count: None,
                processing_batch_target_ms: Some(5.0),
                continuous_recording_duration_seconds: None,
            })
            .is_ok()
        );
        assert_eq!(core.generation, generation);
        assert_eq!(core.preferences.processing_batch_target_ms, 5.0);

        let bad = core.execute(CoreCommand::PreferencesSet {
            target_bin_width_hz: Some(0.0),
            averaging_count: None,
            processing_batch_target_ms: None,
            continuous_recording_duration_seconds: None,
        });
        assert!(matches!(bad, Err(CoreError::InvalidArgument { .. })));
        assert_eq!(core.document.spectrogram_targets.target_bin_width, 250.0);
    }

    #[test]
    fn remove_processor_bumps_generation_only_on_removal() {
        use crate::processor::SpecificProcessorParameters;

        let mut core = Core::without_gpu(None);
        let processor_id = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        let generation = core.generation;

        assert!(core.remove_processor(999).is_none());
        assert_eq!(core.generation, generation);

        assert!(core.remove_processor(processor_id).is_some());
        assert_eq!(core.generation, generation + 1);
    }

    #[test]
    fn loop_recording_clear_keeps_processors_for_all_clips() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Clip, ClipDescriptor};
        use crate::processor::SpecificProcessorParameters;

        let mut core = Core::without_gpu(None);
        let clip_id = 7;
        core.document.document.clips.insert(
            clip_id,
            Arc::new(Clip {
                descriptor: ClipDescriptor {
                    name: "Clip".into(),
                    frequency: 0.0,
                    sample_rate: 128.0,
                    reference_time: 0.0,
                    chunk_size: 128,
                    fft_size: 128,
                    averaging_count: 2,
                },
                chunks: ChunkedDeque::new(),
            }),
        );
        let all_clips = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        let specific = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        core.document
            .document
            .processors
            .get_mut(&specific)
            .unwrap()
            .associated_clip = Some(clip_id);
        core.playhead = 12.0;
        let generation = core.generation;

        core.clear_clips_for_loop_recording();

        assert!(core.document.document.clips.is_empty());
        assert!(core.document.active_clips.is_empty());
        assert!(core.document.document.processors.contains_key(&all_clips));
        assert!(!core.document.document.processors.contains_key(&specific));
        assert_eq!(core.document.document.processors.len(), 1);
        assert_eq!(core.playhead, 0.0);
        assert!(core.generation > generation);
    }

    #[test]
    fn deleting_clips_removes_their_associated_processors() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Clip, ClipDescriptor};
        use crate::processor::SpecificProcessorParameters;

        fn clip() -> Arc<Clip> {
            Arc::new(Clip {
                descriptor: ClipDescriptor {
                    name: "Clip".into(),
                    frequency: 0.0,
                    sample_rate: 128.0,
                    reference_time: 0.0,
                    chunk_size: 128,
                    fft_size: 128,
                    averaging_count: 2,
                },
                chunks: ChunkedDeque::new(),
            })
        }

        let mut core = Core::without_gpu(None);
        core.document.document.clips.insert(1, clip());
        core.document.document.clips.insert(2, clip());
        let all_clips = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        let first = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        let second = core
            .document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        core.document
            .document
            .processors
            .get_mut(&first)
            .unwrap()
            .associated_clip = Some(1);
        core.document
            .document
            .processors
            .get_mut(&second)
            .unwrap()
            .associated_clip = Some(2);

        let generation = core.generation;
        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![1],
            generation: Some(generation),
        })
        .unwrap();

        assert!(!core.document.document.clips.contains_key(&1));
        assert!(!core.document.document.processors.contains_key(&first));
        assert!(core.document.document.processors.contains_key(&all_clips));
        assert!(core.document.document.processors.contains_key(&second));

        // Canvas/keyboard deletion follows the same rule.
        let mut selection = std::collections::BTreeSet::from([2]);
        assert!(core.document.delete_selection(&mut selection));
        assert!(core.document.document.clips.is_empty());
        assert!(!core.document.document.processors.contains_key(&second));
        assert!(core.document.document.processors.contains_key(&all_clips));
    }

    #[test]
    fn gui_structural_edits_bump_generation_before_mcp_writes() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Clip, ClipDescriptor};
        use crate::processor::SpecificProcessorParameters;
        use std::collections::BTreeSet;

        fn clip() -> Arc<Clip> {
            Arc::new(Clip {
                descriptor: ClipDescriptor {
                    name: "Clip".into(),
                    frequency: 0.0,
                    sample_rate: 128.0,
                    reference_time: 0.0,
                    chunk_size: 128,
                    fft_size: 128,
                    averaging_count: 2,
                },
                chunks: ChunkedDeque::new(),
            })
        }

        let mut core = Core::without_gpu(None);
        core.document.document.clips.insert(0, clip());
        core.document.document.clips.insert(1, clip());
        let generation = core.generation;

        // Sidebar "Add processor": a direct ActiveDocument mutation followed by
        // the GUI bump before the next command drain.
        core.document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        core.bump_generation();
        let stale = core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![0],
            generation: Some(generation),
        });
        assert!(matches!(stale, Err(CoreError::StaleDocument { .. })));

        // Keyboard clip deletion: ActiveDocument reports the change, then the
        // GUI bump invalidates the earlier generation.
        let generation = core.generation;
        let mut selection = BTreeSet::from([0, 1]);
        assert!(core.document.delete_selection(&mut selection));
        core.bump_generation();
        let stale = core.execute(CoreCommand::DocumentSetClipName {
            clip_id: 0,
            name: "Renamed".into(),
            generation: Some(generation),
        });
        assert!(matches!(stale, Err(CoreError::StaleDocument { .. })));

        // Deleting with nothing left reports no change.
        assert!(!core.document.delete_selection(&mut selection));
    }

    #[test]
    fn processors_can_be_added_and_updated_through_commands() {
        let mut core = Core::without_gpu(None);
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "FM Demodulator" }),
                generation: Some(0),
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap();
        assert_eq!(processor_id, 1);

        let generation = core.generation;
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: Some(processor_id as usize),
            patch: json!({ "name": "Renamed", "enabled": false }),
            generation: Some(generation),
        })
        .unwrap();
        let parameters = &core.document.document.processors[&(processor_id as usize)];
        assert_eq!(parameters.name, "Renamed");
        assert!(!parameters.enabled);

        // Repeating the identical patch is a no-op: it advances neither the
        // generation nor undo history.
        let generation = core.generation;
        let undo_steps = core.history.undo_len();
        let unchanged = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "name": "Renamed", "enabled": false }),
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(unchanged["generation"], generation);
        assert_eq!(core.generation, generation);
        assert_eq!(core.history.undo_len(), undo_steps);

        // AM processors are selectable by display name or shorthand key.
        let am = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "AM Demodulator" }),
                generation: None,
            })
            .unwrap();
        let am_id = am["processor_id"].as_u64().unwrap();
        assert_eq!(am["processor"]["type"], "AM Demodulator");
        let shorthand = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "processor_type": "am" }),
                generation: None,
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
        let generation = core.generation;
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
                    generation: None,
                })
                .unwrap_err();
            assert!(
                matches!(error, CoreError::InvalidArgument { .. }),
                "expected invalid argument for {requested:?}, got {error:?}"
            );
        }
        assert!(core.document.document.processors.is_empty());
        assert_eq!(core.generation, generation);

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
                    generation: None,
                })
                .unwrap();
            assert_eq!(added["processor"]["type"], expected);
        }
        assert_eq!(core.document.document.processors.len(), 9);
    }

    #[test]
    fn failed_processor_create_with_missing_clip_leaves_no_trace() {
        let mut core = Core::without_gpu(None);
        let generation = core.generation;

        let error = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({ "associated_clip": 999 }),
                generation: Some(generation),
            })
            .unwrap_err();
        assert!(matches!(
            error,
            CoreError::NotFound { ref kind, .. } if kind == "clip"
        ));

        assert!(core.document.document.processors.is_empty());
        assert_eq!(core.generation, generation);

        // The id counter must not have advanced either: a successful retry
        // gets the first processor ID and does not leak a phantom processor.
        let added = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: None,
                patch: json!({}),
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(added["processor_id"], 1);
        assert_eq!(core.document.document.processors.len(), 1);
    }

    #[test]
    fn delete_clips_returns_deleted_ids() {
        let mut core = Core::without_gpu(None);
        core.new_document().unwrap();
        let generation = core.generation;
        let error = core
            .execute(CoreCommand::DocumentDeleteClips {
                clip_ids: vec![7],
                generation: Some(generation),
            })
            .unwrap_err();
        assert!(matches!(
            error,
            CoreError::NotFound { ref kind, .. } if kind == "clip"
        ));
    }

    #[test]
    fn no_op_clip_rename_and_empty_delete_leave_generation_and_history_unchanged() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);
        let generation = core.generation;
        assert_eq!(core.history.undo_len(), 0);

        let renamed = core
            .execute(CoreCommand::DocumentSetClipName {
                clip_id,
                name: "Original".into(),
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(renamed["name"], "Original");
        assert_eq!(renamed["generation"], generation);
        assert_eq!(core.generation, generation);
        assert_eq!(core.history.undo_len(), 0);

        let deleted_empty = core
            .execute(CoreCommand::DocumentDeleteClips {
                clip_ids: vec![],
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(deleted_empty["deleted"], json!([]));
        assert_eq!(deleted_empty["generation"], generation);
        assert_eq!(core.generation, generation);
        assert_eq!(core.history.undo_len(), 0);

        // A real rename still records one undo step and advances once.
        let renamed = core
            .execute(CoreCommand::DocumentSetClipName {
                clip_id,
                name: "Renamed".into(),
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(renamed["generation"], generation + 1);
        assert_eq!(core.generation, generation + 1);
        assert_eq!(core.history.undo_len(), 1);
        assert!(core.can_undo());

        // A real delete advances once and records one undo step.
        let generation = core.generation;
        let deleted = core
            .execute(CoreCommand::DocumentDeleteClips {
                clip_ids: vec![clip_id],
                generation: Some(generation),
            })
            .unwrap();
        assert_eq!(deleted["deleted"], json!([clip_id]));
        assert_eq!(deleted["generation"], generation + 1);
        assert_eq!(core.generation, generation + 1);
        assert_eq!(core.history.undo_len(), 2);
    }

    fn start_recording(core: &mut Core) {
        let recording_id = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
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

    #[test]
    fn document_replacement_advances_the_document_epoch() {
        let mut core = Core::without_gpu(None);
        assert_eq!(core.document_epoch, 0);

        core.execute(CoreCommand::DocumentNew).unwrap();
        assert_eq!(core.document_epoch, 1);

        // Ordinary mutations bump the generation but not the epoch.
        core.execute(CoreCommand::DocumentSetProcessor {
            processor_id: None,
            patch: json!({}),
            generation: None,
        })
        .unwrap();
        assert_eq!(core.document_epoch, 1);

        let dir = temp_document_dir("document-epoch");
        let path = dir.join("document.sdr");
        ActiveDocument::new().save_to_file(&path).unwrap();
        core.execute(CoreCommand::DocumentOpen { path }).unwrap();
        assert_eq!(core.document_epoch, 2);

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

        let generation = core.generation;
        let state = core.execute(CoreCommand::DocumentNew).unwrap();

        assert_eq!(state["playback"]["state"], "stopped");
        assert!(core.playback_state.is_none());
        assert!(!core.is_recording());
        assert_eq!(core.playhead, 0.0);
        assert!(core.last_active_streams.is_empty());
        assert!(core.document.document.clips.is_empty());
        assert!(core.generation > generation);

        // The next tick must not panic and must stay stopped.
        core.tick_at(start + chrono::Duration::milliseconds(20));
        assert!(core.playback_state.is_none());
    }

    #[test]
    fn open_document_while_recording_stops_and_resets() {
        let dir = temp_document_dir("open-while-recording");
        let path = dir.join("document.sdr");
        ActiveDocument::new().save_to_file(&path).unwrap();

        let Some(mut core) = gpu_core(Some(Box::new(SyntheticSource::new(256)))) else {
            eprintln!("no GPU adapter, skipping recording test");
            return;
        };
        let recording_id = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::PlayAndRecord(recording_id),
        });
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
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Clip, ClipDescriptor};
        use std::sync::Arc;

        fn write_document(path: &std::path::Path, fft_size: usize, averaging_count: usize) {
            let mut document = ActiveDocument::new();
            document.document.clips.insert(
                0,
                Arc::new(Clip {
                    descriptor: ClipDescriptor {
                        name: "Clip 0".into(),
                        frequency: 100e6,
                        sample_rate: 2.4e6,
                        reference_time: 0.0,
                        chunk_size: 128,
                        fft_size,
                        averaging_count,
                    },
                    chunks: ChunkedDeque::new(),
                }),
            );
            document.save_to_file(path).unwrap();
        }

        let dir = temp_document_dir("open-bad-settings");
        let path = dir.join("document.sdr");
        let mut core = Core::without_gpu(None);

        // A count that passes the static loader bound but needs more working
        // buffer than the default device limit allows.
        write_document(&path, 4, 8_000_000);
        let error = core
            .execute(CoreCommand::DocumentOpen { path: path.clone() })
            .unwrap_err();
        assert!(
            matches!(error, CoreError::Io { ref message } if message.contains("averaging_count")),
            "unexpected error: {error:?}"
        );

        // A power-of-two FFT size whose waterfall tile exceeds the limit.
        write_document(&path, 1 << 20, 8);
        let error = core
            .execute(CoreCommand::DocumentOpen { path })
            .unwrap_err();
        assert!(
            matches!(error, CoreError::Io { ref message } if message.contains("fft_size")),
            "unexpected error: {error:?}"
        );

        // Neither document was installed.
        assert_eq!(core.document_epoch, 0);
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
            action: PlaybackAction::Record(Rc::new(4242)),
        });
        let generation = core.generation;

        let result = core.execute(CoreCommand::DocumentNew);
        match result {
            Err(CoreError::RecordingNotFinalized { .. }) => {}
            other => panic!("expected structured refusal, got {other:?}"),
        }

        // Refusal must leave the document and playback state untouched.
        assert!(core.playback_state.is_some());
        assert_eq!(core.generation, generation);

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
                processing_batch_target_ms: None,
                continuous_recording_duration_seconds: None,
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

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr core analysis wait test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    #[test]
    fn analysis_wait_ignores_a_clip_deleted_after_begin() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Chunk, Clip, ClipDescriptor};
        use crate::hardware::RawIqSamples;
        use num_complex::Complex;

        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping analysis wait deletion test");
            return;
        };

        let mut core = Core::new(
            AppMode::Headless,
            None,
            Some(Analysis::new(device.clone(), queue.clone())),
            None,
            None,
        );
        for (clip_id, reference_time) in [(1usize, 0.0), (2usize, 10.0)] {
            let descriptor = ClipDescriptor {
                name: format!("Clip {clip_id}"),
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
            core.document
                .document
                .clips
                .insert(clip_id, Arc::new(Clip { descriptor, chunks }));
        }
        core.document
            .add_processor(SpecificProcessorParameters::Fm(Default::default()));
        core.bump_generation();

        // Capture the target before the worker has seen the document, then
        // delete one target clip. Deletion bumps the generation but not the
        // document epoch, so the wait must notice the clip is gone.
        core.execute(CoreCommand::AnalysisWaitBegin {
            processor_id: None,
            target_revision: None,
        })
        .unwrap();
        let generation = core.generation;
        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![2],
            generation: Some(generation),
        })
        .unwrap();

        // The worker publishes positions without clip 2. The filtered target
        // must become idle once clip 1 is processed; without the fix the wait
        // stays `processing` until its timeout.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            core.tick();
            let check = core.execute(CoreCommand::AnalysisWaitCheck).unwrap();
            if check["idle"].as_bool() == Some(true) {
                assert_eq!(check["removed_clips"], json!([2]));
                assert_eq!(check["target_clips"], 1);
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
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        });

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
        core.document.insert_clip(Arc::new(crate::document::Clip {
            descriptor: crate::document::ClipDescriptor {
                name: name.to_string(),
                frequency: 100e6,
                sample_rate: 2.4e6,
                reference_time,
                chunk_size: 128,
                fft_size: 8192,
                averaging_count: 8,
            },
            chunks: crate::chunked_deque::ChunkedDeque::new(),
        }))
    }

    #[test]
    fn undo_and_redo_restore_whole_document_edits() {
        let mut core = Core::without_gpu(None);
        let clip_id = insert_test_clip(&mut core, "Original", 0.0);
        let generation = core.generation;

        core.execute(CoreCommand::DocumentSetClipName {
            clip_id,
            name: "Renamed".into(),
            generation: Some(generation),
        })
        .unwrap();
        let after_rename = core.generation;
        assert!(after_rename > generation);
        assert!(core.can_undo());

        let undone = core.execute(CoreCommand::DocumentUndo).unwrap();
        assert_eq!(undone["undone"], true);
        assert_eq!(
            core.document.document.clips[&clip_id].descriptor.name,
            "Original"
        );
        assert!(core.generation > after_rename);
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
                generation: None,
            })
            .unwrap();
        let processor_id = added["processor_id"].as_u64().unwrap() as ProcessorId;
        core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![clip_id],
            generation: None,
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
            generation: None,
        })
        .unwrap();
        assert!(!core.can_redo());
    }

    #[test]
    fn clipboard_commands_copy_cut_and_paste_relative_to_time() {
        let mut core = Core::without_gpu(None);
        let first = insert_test_clip(&mut core, "First", 1.0);
        let second = insert_test_clip(&mut core, "Second", 3.0);
        let generation = core.generation;

        let copied = core
            .execute(CoreCommand::DocumentCopyClips {
                clip_ids: vec![first, second],
            })
            .unwrap();
        assert_eq!(copied["copied"], json!([first, second]));
        assert_eq!(copied["generation"], generation);
        assert_eq!(core.clipboard.clip_count(), 2);

        let pasted = core
            .execute(CoreCommand::DocumentPasteClips {
                time: Some(10.0),
                generation: Some(generation),
            })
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
        let after_paste = core.generation;
        assert!(after_paste > generation);

        let cut = core
            .execute(CoreCommand::DocumentCutClips {
                clip_ids: vec![first],
                generation: None,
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
            generation: None,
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
            generation: None,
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
                generation: None,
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
                generation: None,
            })
            .unwrap();
        assert_eq!(explicit["processor"]["start_time"], 7.0);
        assert_eq!(explicit["processor"]["end_time"], 9.0);

        // Updating and clearing the field through a patch.
        let updated = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "start_time": 3.25 }),
                generation: None,
            })
            .unwrap();
        assert_eq!(updated["processor"]["start_time"], 3.25);
        let cleared = core
            .execute(CoreCommand::DocumentSetProcessor {
                processor_id: Some(processor_id as usize),
                patch: json!({ "start_time": null, "end_time": null }),
                generation: None,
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
                generation: None,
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
            generation: None,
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
            generation: None,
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
            generation: None,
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
            generation: None,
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
            generation: None,
        })
        .unwrap();
        assert_eq!(
            core.document.document.processors[&processor_id].start_time,
            Some(35.0)
        );
    }
}
