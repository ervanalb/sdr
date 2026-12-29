//! Background coordination and signal-processing engines.
//!
//! Centralized state behind [`SharedState`] is the single authority. The
//! coordinator owns the hardware source and its lifecycle, uploads and
//! DC-blocks individual chunks delivered by RX workers or synthetic sources,
//! mutates the document through short state locks, submits receive-meter GPU
//! work and blocks for each readback, advancing the meter filter by captured
//! signal duration, advances the playhead (hardware capture extent while
//! streams are active, wall-clock only as a no-stream fallback), and expires
//! continuous-mode data on a timer. Its message enum has three variants:
//! `CapturedWork` (one consolidated chunk), `Wake` (reconcile shared-state
//! control requests), and `Shutdown`; source attachment, hardware parameters,
//! reset requests, and recording stops are handed over through
//! [`CoordinatorControl`]. Processor and spectrogram engines wait on
//! their own condition variables, lock state to compare the document with
//! completed work and copy one work item's inputs, execute outside the lock,
//! then re-lock to validate before publishing.

use std::{
    any::Any,
    collections::{BTreeSet, HashMap},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use wgpu::{Device, Queue};

use crate::{
    analysis::AnalysisError,
    clip_pipeline::{ProcessorEngine, SpectrogramEngine},
    core_state::{CoreState, PlaybackAction, RecordedChunk, SharedState},
    document::{ClipDirection, ClipId, GpuReceiveChunk, RecordingId, RecordingUpdateError},
    hardware::{
        HardwareDeviceId, HardwareDeviceState, HardwareParams, HardwareStatus, HardwareStreamState,
        ReceiveStreamDescriptor, SignalSource, StreamChunkEvent, StreamId,
    },
    receive_dc_block::{DcBlockStreamConfig, ReceiveDcBlocker},
    receive_meter::ReceiveMeter,
    stream_chunk::consolidated_descriptor,
    transmit::{TxClipProducer, TxIstftStage, plan_tx_conversion},
};

/// Poll cadence while at least one receive stream is active.
const ACTIVE_CAPTURE_POLL: Duration = Duration::from_millis(5);
/// Poll cadence while no receive stream is active.
const IDLE_CAPTURE_POLL: Duration = Duration::from_millis(20);
/// Housekeeping wake-up for playhead advancement, expiry, and meter polling.
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(10);

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Advance the playhead for the current transport state.
///
/// While recording, active hardware streams supply the radio time base: the
/// playhead follows the maximum active recording clip extent, or holds the
/// recording start until the first chunk arrives. Wall-clock advancement is
/// only a fallback when no hardware stream is active to drive it. Plain
/// playback always advances with wall-clock time.
fn advance_playhead(state: &mut CoreState, dt: f64, has_active_streams: bool) {
    let recording_start = state
        .active_recording_id()
        .and_then(|recording_id| state.recordings.get(&recording_id))
        .map(|recording| recording.document_start_time);
    if let Some(start) = recording_start {
        if has_active_streams {
            state.playhead = state.active_clip_extent().unwrap_or(start);
        } else {
            state.playhead += dt;
        }
    } else if state
        .playback
        .as_ref()
        .is_some_and(|playback| playback.action.recording_id().is_none())
    {
        state.playhead += dt;
    }
}

/// Shared state-based control channel for the coordinator.
///
/// Source attachment, hardware parameter updates, and reset requests are
/// written here by [`Analysis`] and reconciled by the coordinator on `Wake`.
/// Completion counters let synchronous callers wait without adding control
/// message variants.
pub(crate) struct CoordinatorControl {
    state: Mutex<ControlState>,
    cv: Condvar,
    batch_target_ms: Arc<AtomicU64>,
}

struct ControlState {
    pending_source: Option<PendingSource>,
    attach_requested: u64,
    attach_completed: u64,
    pending_params: Option<(u64, HardwareParams)>,
    pending_reset: Option<u64>,
    reset_completed: u64,
    pending_stop: Option<(u64, RecordingId)>,
    stop_requested: u64,
    stop_completed: u64,
    stop_result: Option<(u64, Vec<ClipId>)>,
}

pub(crate) struct PendingSource {
    source: Box<dyn SignalSource>,
    params: HardwareParams,
    revision: u64,
    status: Arc<Mutex<HardwareStatus>>,
    request_id: u64,
}

struct PendingControl {
    source: Option<PendingSource>,
    params: Option<(u64, HardwareParams)>,
    reset: Option<u64>,
    stop: Option<(u64, RecordingId)>,
}

impl CoordinatorControl {
    pub(crate) fn new(batch_target_ms: Arc<AtomicU64>) -> Self {
        Self {
            state: Mutex::new(ControlState {
                pending_source: None,
                attach_requested: 0,
                attach_completed: 0,
                pending_params: None,
                pending_reset: None,
                reset_completed: 0,
                pending_stop: None,
                stop_requested: 0,
                stop_completed: 0,
                stop_result: None,
            }),
            cv: Condvar::new(),
            batch_target_ms,
        }
    }

    pub(crate) fn batch_target_ms(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.batch_target_ms)
    }

    pub(crate) fn request_attach(
        &self,
        source: Box<dyn SignalSource>,
        params: HardwareParams,
        revision: u64,
        status: Arc<Mutex<HardwareStatus>>,
    ) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.attach_requested = state.attach_requested.wrapping_add(1).max(1);
        let request_id = state.attach_requested;
        state.pending_source = Some(PendingSource {
            source,
            params,
            revision,
            status,
            request_id,
        });
        request_id
    }

    pub(crate) fn wait_attach(&self, request_id: u64, timeout: Duration) -> bool {
        self.wait_until(|state| state.attach_completed >= request_id, timeout)
    }

    pub(crate) fn request_params(&self, revision: u64, params: HardwareParams) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pending_params = Some((revision, params));
    }

    pub(crate) fn request_reset(&self) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let request_id = state.reset_completed.wrapping_add(1);
        state.pending_reset = Some(request_id);
        request_id
    }

    pub(crate) fn wait_reset(&self, request_id: u64, timeout: Duration) -> bool {
        self.wait_until(|state| state.reset_completed >= request_id, timeout)
    }

    pub(crate) fn request_stop(&self, recording_id: RecordingId) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.stop_requested = state.stop_requested.wrapping_add(1).max(1);
        let request_id = state.stop_requested;
        state.pending_stop = Some((request_id, recording_id));
        request_id
    }

    pub(crate) fn wait_stop(&self, request_id: u64, timeout: Duration) -> Option<Vec<ClipId>> {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some((completed, clips)) = &state.stop_result
                && *completed >= request_id
            {
                return Some(clips.clone());
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, wait) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            state = guard;
            if wait.timed_out() {
                return state
                    .stop_result
                    .as_ref()
                    .filter(|(completed, _)| *completed >= request_id)
                    .map(|(_, clips)| clips.clone());
            }
        }
    }

    fn wait_until(&self, predicate: impl Fn(&ControlState) -> bool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if predicate(&state) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, wait) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            state = guard;
            if wait.timed_out() {
                return predicate(&state);
            }
        }
    }

    fn take_pending(&self) -> PendingControl {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        PendingControl {
            source: state.pending_source.take(),
            params: state.pending_params.take(),
            reset: state.pending_reset.take(),
            stop: state.pending_stop.take(),
        }
    }

    fn complete_attach(&self, request_id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.attach_completed = request_id;
        self.cv.notify_all();
    }

    fn complete_reset(&self, request_id: u64) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.reset_completed = request_id;
        self.cv.notify_all();
    }

    fn complete_stop(&self, request_id: u64, clip_ids: Vec<ClipId>) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.stop_completed = request_id;
        state.stop_result = Some((request_id, clip_ids));
        self.cv.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Coordinator commands, runtime handle, and engine threads
// ---------------------------------------------------------------------------

pub(crate) enum RuntimeCommand {
    CapturedWork(StreamChunkEvent),
    Wake,
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TxStreamKey {
    frequency_bits: u64,
    sample_rate_bits: u64,
    target_bin_width_bits: u64,
}

struct TxStreamSpec {
    device_id: HardwareDeviceId,
    stream_index: usize,
    frequency: f64,
    sample_rate: f64,
}

#[derive(Clone)]
struct TxClipMeta {
    clip_id: ClipId,
    frequency: f64,
    sample_rate: f64,
    start_time: f64,
    end_time: f64,
}

struct CoordTxClip {
    clip_id: ClipId,
    next_global_pair: i64,
    producer: TxClipProducer,
}

struct TxStreamSynth {
    config_key: TxStreamKey,
    bin_width_hz: f64,
    anchor_time: f64,
    next_pair: u64,
    clips: Vec<CoordTxClip>,
    istft: TxIstftStage,
}

/// Maximum number of ISTFT chunks generated for one stream per housekeeping
/// wakeup. The coordinator catches up over subsequent wakes if a larger
/// buffer preference is configured.
const MAX_TX_PAIRS_PER_CALL: usize = 256;

struct Coordinator {
    device: Device,
    queue: Queue,
    shared: Arc<SharedState>,
    command_sender: Sender<RuntimeCommand>,
    control: Arc<CoordinatorControl>,
    source: Option<Box<dyn SignalSource>>,
    hardware_params: HardwareParams,
    hardware_revision: u64,
    hardware_status: Option<Arc<Mutex<HardwareStatus>>>,
    batch_target_ms: Arc<AtomicU64>,
    source_poll_interval: Duration,
    next_source_poll: Instant,
    dc_block: ReceiveDcBlocker,
    meter: Option<ReceiveMeter>,
    meter_failed: bool,
    active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
    active_stream_ids: BTreeSet<StreamId>,
    tx_synths: HashMap<(HardwareDeviceId, usize), TxStreamSynth>,
    tx_playing: bool,
    tx_last_playhead: f64,
}

impl Coordinator {
    fn run(mut self, receiver: Receiver<RuntimeCommand>) {
        let mut last_housekeeping = Instant::now();
        loop {
            let now = Instant::now();
            let next_housekeeping = last_housekeeping + HOUSEKEEPING_INTERVAL;
            let deadline = if self.source.is_some() {
                self.next_source_poll.min(next_housekeeping)
            } else {
                next_housekeeping
            };
            let timeout = deadline.saturating_duration_since(now);
            let command = match receiver.recv_timeout(timeout) {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => {
                    self.shutdown_source();
                    break;
                }
            };
            let handled_command = match command {
                Some(command) => {
                    if self.handle_command(command) {
                        break;
                    }
                    true
                }
                None => false,
            };
            if handled_command
                || Instant::now().duration_since(last_housekeeping) >= HOUSEKEEPING_INTERVAL
            {
                self.housekeeping(&mut last_housekeeping);
            }
            if self.source.is_some() && Instant::now() >= self.next_source_poll {
                self.poll_source();
            }
        }
    }

    fn shutdown_source(&mut self) {
        if let Some(source) = self.source.take() {
            source.shutdown();
        }
    }

    fn handle_command(&mut self, command: RuntimeCommand) -> bool {
        match command {
            RuntimeCommand::CapturedWork(event) => self.handle_chunk(event),
            RuntimeCommand::Wake => self.reconcile_control(),
            RuntimeCommand::Shutdown => {
                self.shutdown_source();
                return true;
            }
        }
        false
    }

    fn reconcile_control(&mut self) {
        let pending = self.control.take_pending();
        if let Some(request) = pending.source {
            self.attach_source(request);
        }
        if let Some((revision, params)) = pending.params {
            self.hardware_revision = revision;
            self.hardware_params = params;
            self.next_source_poll = Instant::now();
        }
        if let Some(reset_id) = pending.reset {
            self.active_streams.clear();
            self.active_stream_ids.clear();
            self.dc_block = ReceiveDcBlocker::new();
            if let Some(meter) = &mut self.meter {
                meter.retain_streams(&BTreeSet::new());
            }
            self.tx_synths.clear();
            if let Some(source) = self.source.as_mut() {
                source.clear_tx_buffers();
            }
            self.tx_playing = false;
            self.control.complete_reset(reset_id);
        }
        if let Some((stop_id, recording_id)) = pending.stop {
            let clip_ids = self.shared.lock().stop_recording(recording_id);
            self.shared.notify_all();
            self.control.complete_stop(stop_id, clip_ids);
        }
    }

    fn attach_source(&mut self, request: PendingSource) {
        let mut source = request.source;
        let sender = self.command_sender.clone();
        source.set_batch_target_ms(Arc::clone(&self.batch_target_ms));
        source.set_chunk_sink(Arc::new(move |event| {
            let _ = sender.send(RuntimeCommand::CapturedWork(event));
        }));
        let last_error = source.last_error();
        self.source = Some(source);
        self.hardware_params = request.params;
        self.hardware_revision = request.revision;
        self.hardware_status = Some(request.status);
        self.publish_status(Vec::new(), last_error);
        self.next_source_poll = Instant::now();
        self.poll_source();
        self.control.complete_attach(request.request_id);
    }

    fn publish_status(
        &self,
        active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
        last_error: Option<String>,
    ) {
        let Some(status) = &self.hardware_status else {
            return;
        };
        if let Ok(mut slot) = status.lock() {
            *slot = HardwareStatus {
                revision: self.hardware_revision,
                params: self.hardware_params.clone(),
                active_streams,
                last_error,
            };
        }
    }

    fn poll_source(&mut self) {
        let (raw_active, last_error) = {
            let Some(source) = self.source.as_mut() else {
                return;
            };
            let result = source.update(&mut self.hardware_params);
            (result.active_streams, source.last_error())
        };

        let period = if raw_active.is_empty() {
            IDLE_CAPTURE_POLL
        } else {
            ACTIVE_CAPTURE_POLL
        };

        let target_ms = f64::from_bits(self.batch_target_ms.load(Ordering::Relaxed));
        let active: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)> = raw_active
            .iter()
            .map(|(stream_id, descriptor)| {
                (
                    *stream_id,
                    consolidated_descriptor(Arc::clone(descriptor), target_ms),
                )
            })
            .collect();
        self.active_stream_ids = active.iter().map(|(stream_id, _)| *stream_id).collect();
        self.active_streams = active;
        if let Some(meter) = &mut self.meter {
            meter.retain_streams(&self.active_stream_ids);
        }
        self.publish_status(raw_active, last_error);
        self.source_poll_interval = period;
        self.next_source_poll = Instant::now() + self.source_poll_interval;
    }

    fn record_active_stream(
        &mut self,
        stream_id: StreamId,
        descriptor: Arc<ReceiveStreamDescriptor>,
    ) {
        if let Some((_, existing)) = self
            .active_streams
            .iter_mut()
            .find(|(id, _)| *id == stream_id)
        {
            *existing = descriptor;
        } else {
            self.active_streams.push((stream_id, descriptor));
            self.active_stream_ids.insert(stream_id);
        }
        if let Some(meter) = &mut self.meter {
            meter.retain_streams(&self.active_stream_ids);
        }
    }

    fn dc_block_configs(&self) -> HashMap<StreamId, DcBlockStreamConfig> {
        self.active_streams
            .iter()
            .map(|(stream_id, descriptor)| {
                let enabled = self
                    .hardware_params
                    .devices
                    .get(&descriptor.device_id)
                    .and_then(|device| device.rx_streams.get(descriptor.stream_index))
                    .is_some_and(|stream| stream.dc_block);
                (
                    *stream_id,
                    DcBlockStreamConfig {
                        enabled,
                        sample_rate: descriptor.sample_rate,
                    },
                )
            })
            .collect()
    }

    fn housekeeping(&mut self, last: &mut Instant) {
        let now = Instant::now();
        let dt = now.duration_since(*last).as_secs_f64();
        *last = now;

        let mut drops = Vec::new();
        let mut trimmed = false;
        {
            let mut state = self.shared.lock();
            advance_playhead(&mut state, dt, !self.active_stream_ids.is_empty());
            if state.transport.loop_active && !state.recordings.is_empty() {
                let retain_time = state.playhead - state.transport.retain_seconds;
                let active = state.active_clips();
                let mut trims = Vec::new();
                for recording in state.recordings.values() {
                    for clip_id in recording.stream_to_clip.values().copied() {
                        let Some(clip) = state.document.clips.get(&clip_id) else {
                            continue;
                        };
                        let start = clip.chunks.start_index();
                        let end = clip.chunks.end_index();
                        let retain_index = clip.descriptor.index(retain_time);
                        let retain_index = retain_index.clamp(start as f64, end as f64) as isize;
                        if retain_index > start {
                            trims.push((clip_id, retain_index));
                        }
                    }
                }
                let mut trimmed_any = false;
                for (clip_id, retain_index) in trims {
                    if state.trim_recording_clip(clip_id, retain_index).is_some() {
                        trimmed_any = true;
                    }
                }
                if trimmed_any {
                    for slot in state.histories.values() {
                        slot.history
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .expire_recording_clips(retain_time, &active);
                    }
                    if !state.aircraft.is_empty() {
                        std::sync::Arc::make_mut(&mut state.aircraft)
                            .expire_recording_clips(retain_time, &active);
                    }
                    state.history.clear();
                    state.cleanup_unreferenced_chunks();
                    trimmed = true;
                }
            }
            drops.append(&mut state.take_deferred_drops());
        }
        drop(drops);
        if trimmed {
            self.shared.notify_processors();
            self.shared.notify_spectrogram();
            self.shared.notify_ui();
        }
        self.service_transmit();
        self.poll_meter();
    }

    fn ensure_meter(&mut self) -> bool {
        if self.meter.is_some() {
            return true;
        }
        if self.meter_failed {
            return false;
        }
        match ReceiveMeter::new(&self.device, &self.queue) {
            Ok(meter) => {
                self.meter = Some(meter);
                true
            }
            Err(error) => {
                log::warn!("receive meter disabled: {error}");
                self.meter_failed = true;
                false
            }
        }
    }

    fn poll_meter(&mut self) {
        let enabled = self.shared.lock().meter_enabled;
        if !enabled {
            return;
        }
        if !self.ensure_meter() {
            return;
        }
        let Some(meter) = &mut self.meter else {
            return;
        };
        meter.poll();
        meter.retain_streams(&self.active_stream_ids);
        let readings = meter.snapshot_readings();
        let mut state = self.shared.lock();
        if state.meter_readings != readings {
            state.meter_readings = readings;
            drop(state);
            self.shared.notify_ui();
        }
    }

    fn reset_tx(&mut self) {
        self.tx_synths.clear();
        if let Some(source) = self.source.as_mut() {
            source.clear_tx_buffers();
        }
        self.tx_playing = false;
    }

    fn active_tx_specs(&self) -> Vec<TxStreamSpec> {
        let mut specs = Vec::new();
        for (device_id, device) in &self.hardware_params.devices {
            if !device.active || !matches!(device.state, HardwareDeviceState::Active) {
                continue;
            }
            for (stream_index, stream) in device.tx_streams.iter().enumerate() {
                if !stream.active || !matches!(stream.runtime.state, HardwareStreamState::Active) {
                    continue;
                }
                let (Some(frequency), Some(sample_rate)) = (stream.frequency, stream.sample_rate)
                else {
                    continue;
                };
                if !frequency.is_finite() || !sample_rate.is_finite() || sample_rate <= 0.0 {
                    continue;
                }
                specs.push(TxStreamSpec {
                    device_id: device_id.clone(),
                    stream_index,
                    frequency,
                    sample_rate,
                });
            }
        }
        specs.sort_by(|a, b| {
            a.device_id
                .cmp(&b.device_id)
                .then(a.stream_index.cmp(&b.stream_index))
        });
        specs
    }

    fn service_transmit(&mut self) {
        let (playing, playhead, buffer_ms, bin_width, clips) = {
            let state = self.shared.lock();
            let playing = state.playback.as_ref().is_some_and(|playback| {
                matches!(
                    playback.action,
                    PlaybackAction::Play | PlaybackAction::PlayAndRecord(_)
                )
            });
            let playhead = state.playhead;
            let buffer_ms = state.transmit_buffer_size_ms;
            let bin_width = state.processor_target_bin_width_hz;
            let clips: Vec<TxClipMeta> = state
                .document
                .clips
                .iter()
                .filter(|(_, clip)| clip.descriptor.direction == ClipDirection::Transmit)
                .map(|(clip_id, clip)| TxClipMeta {
                    clip_id: *clip_id,
                    frequency: clip.descriptor.frequency,
                    sample_rate: clip.descriptor.sample_rate,
                    start_time: clip.descriptor.time(clip.chunks.start_index() as f64),
                    end_time: clip.descriptor.time(clip.chunks.end_index() as f64),
                })
                .collect();
            (playing, playhead, buffer_ms, bin_width, clips)
        };
        if !playing {
            if self.tx_playing || !self.tx_synths.is_empty() {
                self.reset_tx();
            }
            return;
        }
        if !self.tx_playing || playhead + 0.05 < self.tx_last_playhead {
            self.reset_tx();
        }
        self.tx_playing = true;
        self.tx_last_playhead = playhead;

        let specs = self.active_tx_specs();
        // Any hardware TX configuration change invalidates active plans.
        let mut clear_buffers = false;
        for (key, synth) in &self.tx_synths {
            let current = specs
                .iter()
                .find(|spec| spec.device_id == key.0 && spec.stream_index == key.1);
            let matches = current.is_some_and(|spec| {
                TxStreamKey {
                    frequency_bits: spec.frequency.to_bits(),
                    sample_rate_bits: spec.sample_rate.to_bits(),
                    target_bin_width_bits: bin_width.to_bits(),
                } == synth.config_key
            });
            if !matches {
                clear_buffers = true;
                break;
            }
        }
        if clear_buffers {
            self.tx_synths.clear();
            if let Some(source) = self.source.as_mut() {
                source.clear_tx_buffers();
            }
        }

        for spec in specs {
            sync_tx_stream(
                &self.device,
                &self.queue,
                &self.shared,
                &mut self.source,
                &mut self.tx_synths,
                spec,
                playhead,
                buffer_ms,
                bin_width,
                &clips,
            );
        }
    }

    fn handle_chunk(&mut self, event: StreamChunkEvent) {
        self.record_active_stream(event.stream_id, event.descriptor.clone());

        let (recording_id, meter_enabled) = {
            let state = self.shared.lock();
            (state.active_recording_id(), state.meter_enabled)
        };
        if recording_id.is_none() && !meter_enabled {
            return;
        }

        let mut uploaded = vec![GpuReceiveChunk::upload(
            &self.device,
            &self.queue,
            event.stream_id,
            event.chunk.time,
            &event.chunk.chunk,
        )];
        let configs = self.dc_block_configs();
        self.dc_block
            .process(&self.device, &self.queue, &mut uploaded, &configs);

        if meter_enabled && self.ensure_meter() {
            if let Some(meter) = &mut self.meter {
                meter.push_chunks(&uploaded, event.descriptor.sample_rate);
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            self.poll_meter();
        }

        let Some(recording_id) = recording_id else {
            return;
        };
        let recorded: Vec<RecordedChunk> = uploaded
            .into_iter()
            .map(|chunk| RecordedChunk {
                stream_id: chunk.stream_id,
                time: chunk.time,
                chunk: chunk.chunk,
            })
            .collect();
        let mut drops = Vec::new();
        let mut changed = false;
        {
            let mut state = self.shared.lock();
            match state.append_recording_chunks(recording_id, &self.active_streams, recorded) {
                Ok((clips, _effects)) => {
                    changed |= !clips.is_empty();
                    if let Some(extent) = state.active_clip_extent() {
                        state.playhead = extent;
                    }
                    drops.append(&mut state.take_deferred_drops());
                }
                Err(RecordingUpdateError::UnknownRecording(_)) => {}
                Err(RecordingUpdateError::ClipCreationFailed(message)) => {
                    log::error!("recording clip creation failed: {message}");
                }
            }
            drops.append(&mut state.take_deferred_drops());
        }
        drop(drops);
        if changed {
            self.shared.notify_processors();
            self.shared.notify_spectrogram();
            self.shared.notify_ui();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_tx_stream(
    device: &Device,
    queue: &Queue,
    shared: &Arc<SharedState>,
    source: &mut Option<Box<dyn SignalSource>>,
    synths: &mut HashMap<(HardwareDeviceId, usize), TxStreamSynth>,
    spec: TxStreamSpec,
    playhead: f64,
    buffer_ms: f64,
    target_bin_width_hz: f64,
    clips: &[TxClipMeta],
) {
    let map_key = (spec.device_id.clone(), spec.stream_index);
    let config_key = TxStreamKey {
        frequency_bits: spec.frequency.to_bits(),
        sample_rate_bits: spec.sample_rate.to_bits(),
        target_bin_width_bits: target_bin_width_hz.to_bits(),
    };
    let mut synth = synths.remove(&map_key);
    if synth
        .as_ref()
        .is_some_and(|existing| existing.config_key != config_key)
    {
        synth = None;
    }
    let half_rate = spec.sample_rate * 0.5;
    let channel_matches = |meta: &TxClipMeta| {
        meta.frequency.is_finite() && (meta.frequency - spec.frequency).abs() <= half_rate
    };
    let new_clips: Vec<TxClipMeta> = clips
        .iter()
        .filter(|meta| {
            channel_matches(meta)
                && playhead >= meta.start_time
                && playhead <= meta.end_time
                && synth.as_ref().is_none_or(|existing| {
                    !existing
                        .clips
                        .iter()
                        .any(|clip| clip.clip_id == meta.clip_id)
                })
        })
        .cloned()
        .collect();
    if synth.is_none() && new_clips.is_empty() {
        return;
    }
    if synth.is_none() {
        let first = &new_clips[0];
        let Some(plan) = plan_tx_conversion(
            first.frequency,
            first.sample_rate,
            spec.frequency,
            spec.sample_rate,
            target_bin_width_hz,
        ) else {
            return;
        };
        let istft = match TxIstftStage::new(device, plan.istft_size) {
            Ok(istft) => istft,
            Err(error) => {
                log::warn!("transmit ISTFT unavailable: {error}");
                return;
            }
        };
        synth = Some(TxStreamSynth {
            config_key: config_key.clone(),
            bin_width_hz: plan.bin_width_hz,
            anchor_time: first.start_time,
            next_pair: 0,
            clips: Vec::new(),
            istft,
        });
    }
    let Some(mut synth) = synth.take() else {
        return;
    };
    synth
        .clips
        .retain(|clip| clips.iter().any(|meta| meta.clip_id == clip.clip_id));
    for meta in new_clips {
        let clip = {
            let state = shared.lock();
            state.resolve_clip(meta.clip_id)
        };
        let Some(clip) = clip else {
            continue;
        };
        let Some(plan) = plan_tx_conversion(
            meta.frequency,
            meta.sample_rate,
            spec.frequency,
            spec.sample_rate,
            target_bin_width_hz,
        ) else {
            continue;
        };
        if plan.istft_size != synth.istft.size {
            log::warn!(
                "transmit clip {} plan ISTFT size {} does not match stream size {}",
                meta.clip_id,
                plan.istft_size,
                synth.istft.size
            );
            continue;
        }
        let producer = match TxClipProducer::new(device, &clip, plan) {
            Ok(producer) => producer,
            Err(error) => {
                log::warn!("transmit clip {} pipeline failed: {error}", meta.clip_id);
                continue;
            }
        };
        let start_pair =
            ((meta.start_time - synth.anchor_time) * synth.bin_width_hz).round() as i64;
        let next_global_pair = start_pair.max(synth.next_pair as i64);
        synth.clips.push(CoordTxClip {
            clip_id: meta.clip_id,
            next_global_pair,
            producer,
        });
    }
    if synth.clips.is_empty() {
        return;
    }
    // Keep the synth while all clips have finished so the same clip is not
    // re-added and retransmitted on later ticks inside its time range.
    if synth.clips.iter().all(|clip| clip.producer.finished()) {
        synths.insert(map_key, synth);
        return;
    }

    let target_time = playhead + buffer_ms / 1_000.0;
    let target_pairs = (((target_time - synth.anchor_time) * synth.bin_width_hz)
        .floor()
        .max(0.0)) as u64;
    let mut budget = MAX_TX_PAIRS_PER_CALL;
    while synth.next_pair < target_pairs && budget > 0 {
        let batch_start = synth.next_pair;
        let batch_pairs = ((target_pairs - batch_start) as usize).min(budget).min(64);
        if batch_pairs == 0 {
            break;
        }
        let batch_end = batch_start + batch_pairs as u64;
        let mut produced = Vec::new();
        let mut produced_any = false;
        let mut produced_pairs_end = 0usize;
        for (clip_index, clip) in synth.clips.iter_mut().enumerate() {
            if clip.producer.finished() {
                continue;
            }
            if clip.next_global_pair < batch_start as i64 {
                clip.next_global_pair = batch_start as i64;
            }
            let next = clip.next_global_pair;
            if next >= batch_end as i64 {
                continue;
            }
            let wanted = (batch_end as i64 - next) as usize;
            match clip.producer.produce_pairs(device, queue, wanted) {
                Ok(Some((small, pairs))) => {
                    let offset_pairs = (next - batch_start as i64) as usize;
                    clip.next_global_pair += pairs as i64;
                    produced_any = true;
                    produced_pairs_end = produced_pairs_end.max(offset_pairs + pairs);
                    produced.push((clip_index, offset_pairs, small, pairs));
                }
                Ok(None) => {}
                Err(error) => {
                    log::warn!("transmit clip synthesis failed: {error}");
                }
            }
        }
        let all_finished = synth.clips.iter().all(|clip| clip.producer.finished());
        if !produced_any && all_finished {
            break;
        }
        let render_pairs = if produced_any {
            produced_pairs_end.max(1)
        } else {
            batch_pairs
        };
        let spectrum_size = (2 * render_pairs as u64) * synth.istft.size as u64 * 8;
        let spectrum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx large spectrum"),
            size: spectrum_size.max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&spectrum, 0, None);
        for (clip_index, offset_pairs, small, pairs) in produced {
            if let Err(error) = synth.clips[clip_index].producer.paste_into(
                device,
                &small,
                pairs,
                &spectrum,
                2 * render_pairs,
                offset_pairs * 2,
                &mut encoder,
            ) {
                log::warn!("transmit spectrum paste failed: {error}");
            }
        }
        queue.submit([encoder.finish()]);
        let output = match synth
            .istft
            .synthesize(device, queue, &spectrum, render_pairs)
        {
            Ok(output) => output,
            Err(error) => {
                log::warn!("transmit ISTFT failed: {error}");
                break;
            }
        };
        let chunk_size = synth.istft.size;
        if let Some(source) = source.as_mut() {
            for chunk in output.chunks(chunk_size) {
                if chunk.is_empty() {
                    continue;
                }
                let _ = source.push_tx_packet(&spec.device_id, spec.stream_index, chunk.to_vec());
            }
        }
        synth.next_pair += render_pairs as u64;
        budget = budget.saturating_sub(render_pairs);
    }
    if synth.clips.iter().all(|clip| clip.producer.finished()) {
        // Skip any silent gap ahead of the next clip instead of rendering it.
        synth.next_pair = synth.next_pair.max(target_pairs);
    }
    synths.insert(map_key, synth);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_runtime(
    device: Device,
    queue: Queue,
    shared: Arc<SharedState>,
    control: Arc<CoordinatorControl>,
    error_slot: Arc<Mutex<Option<AnalysisError>>>,
) -> Result<RuntimeThread, AnalysisError> {
    let (command_sender, command_receiver) = mpsc::channel();
    let engine_stop = Arc::new(AtomicBool::new(false));
    let processor_stop = Arc::clone(&engine_stop);
    let spectrogram_stop = Arc::clone(&engine_stop);
    let processor_shared = Arc::clone(&shared);
    let spectrogram_shared = Arc::clone(&shared);
    let processor_device = device.clone();
    let processor_queue = queue.clone();
    let spectrogram_device = device.clone();
    let spectrogram_queue = queue.clone();
    let processor_error = Arc::clone(&error_slot);
    let spectrogram_error = Arc::clone(&error_slot);
    let processor_handle = match thread::Builder::new()
        .name("sdr-processor".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                let mut engine = ProcessorEngine::new(processor_device, processor_queue);
                let mut state = processor_shared.lock();
                loop {
                    if processor_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(item) = engine.sync_and_select(&mut state) {
                        let drops = state.take_deferred_drops();
                        drop(state);
                        drop(drops);
                        engine.flush_deferred();
                        let execution = engine.execute(&item);
                        state = processor_shared.lock();
                        let committed = engine.commit(&mut state, item, execution);
                        let drops = state.take_deferred_drops();
                        drop(state);
                        drop(drops);
                        processor_shared.notify_ui();
                        if !committed {
                            log::debug!("processor engine discarded invalidated work");
                        }
                        state = processor_shared.lock();
                        continue;
                    }
                    let drops = state.take_deferred_drops();
                    drop(state);
                    drop(drops);
                    engine.flush_deferred();
                    state = processor_shared
                        .processor_cv
                        .wait(processor_shared.lock())
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            })) {
                let message = panic_payload_message(payload);
                if let Ok(mut slot) = processor_error.lock() {
                    *slot = Some(AnalysisError::WorkerPanicked { message });
                }
            }
        }) {
        Ok(handle) => handle,
        Err(error) => {
            return Err(AnalysisError::Unavailable {
                message: format!("could not start processor engine thread: {error}"),
            });
        }
    };
    let spectrogram_handle = match thread::Builder::new()
        .name("sdr-spectrogram".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                let mut engine = SpectrogramEngine::new(spectrogram_device, spectrogram_queue);
                let mut state = spectrogram_shared.lock();
                loop {
                    if spectrogram_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(item) = engine.sync_and_select(&mut state) {
                        let drops = state.take_deferred_drops();
                        drop(state);
                        drop(drops);
                        engine.flush_deferred();
                        let execution = engine.execute(&item);
                        state = spectrogram_shared.lock();
                        let committed = engine.commit(&mut state, item, execution);
                        let drops = state.take_deferred_drops();
                        drop(state);
                        drop(drops);
                        spectrogram_shared.notify_ui();
                        if !committed {
                            log::debug!("spectrogram engine discarded invalidated work");
                        }
                        state = spectrogram_shared.lock();
                        continue;
                    }
                    let drops = state.take_deferred_drops();
                    drop(state);
                    drop(drops);
                    engine.flush_deferred();
                    state = spectrogram_shared
                        .spectrogram_cv
                        .wait(spectrogram_shared.lock())
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            })) {
                let message = panic_payload_message(payload);
                if let Ok(mut slot) = spectrogram_error.lock() {
                    *slot = Some(AnalysisError::WorkerPanicked { message });
                }
            }
        }) {
        Ok(handle) => handle,
        Err(error) => {
            engine_stop.store(true, Ordering::SeqCst);
            shared.notify_all();
            let _ = processor_handle.join();
            return Err(AnalysisError::Unavailable {
                message: format!("could not start spectrogram engine thread: {error}"),
            });
        }
    };
    let panic_message = Arc::new(Mutex::new(None));
    let panic_slot = Arc::clone(&panic_message);
    let error_slot_thread = Arc::clone(&error_slot);
    let coordinator_shared = Arc::clone(&shared);
    let coordinator_device = device.clone();
    let coordinator_queue = queue.clone();
    let coordinator_command_sender = command_sender.clone();
    let coordinator_control = Arc::clone(&control);
    let coordinator_batch_target_ms = control.batch_target_ms();
    let handle = match thread::Builder::new()
        .name("sdr-processing".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                let coordinator = Coordinator {
                    device: coordinator_device,
                    queue: coordinator_queue,
                    shared: coordinator_shared,
                    command_sender: coordinator_command_sender,
                    control: coordinator_control,
                    source: None,
                    hardware_params: HardwareParams::default(),
                    hardware_revision: 0,
                    hardware_status: None,
                    batch_target_ms: coordinator_batch_target_ms,
                    source_poll_interval: IDLE_CAPTURE_POLL,
                    next_source_poll: Instant::now(),
                    dc_block: ReceiveDcBlocker::new(),
                    meter: None,
                    meter_failed: false,
                    active_streams: Vec::new(),
                    active_stream_ids: BTreeSet::new(),
                    tx_synths: HashMap::new(),
                    tx_playing: false,
                    tx_last_playhead: 0.0,
                };
                coordinator.run(command_receiver);
            })) {
                let message = panic_payload_message(payload);
                if let Ok(mut slot) = panic_slot.lock() {
                    *slot = Some(message.clone());
                }
                if let Ok(mut slot) = error_slot_thread.lock()
                    && slot.is_none()
                {
                    *slot = Some(AnalysisError::WorkerPanicked { message });
                }
            }
        }) {
        Ok(handle) => handle,
        Err(error) => {
            engine_stop.store(true, Ordering::SeqCst);
            shared.notify_all();
            let _ = processor_handle.join();
            let _ = spectrogram_handle.join();
            return Err(AnalysisError::Unavailable {
                message: format!("could not start signal-processing thread: {error}"),
            });
        }
    };
    Ok(RuntimeThread {
        command_sender,
        handle: Some(handle),
        engine_stop,
        engine_handles: vec![processor_handle, spectrogram_handle],
        shared,
        panic_message,
    })
}

pub(crate) struct RuntimeThread {
    pub command_sender: Sender<RuntimeCommand>,
    handle: Option<JoinHandle<()>>,
    engine_stop: Arc<AtomicBool>,
    engine_handles: Vec<JoinHandle<()>>,
    shared: Arc<SharedState>,
    panic_message: Arc<Mutex<Option<String>>>,
}

impl RuntimeThread {
    pub(crate) fn disconnected(shared: Arc<SharedState>) -> RuntimeThread {
        let (command_sender, command_receiver) = mpsc::channel();
        drop(command_receiver);
        RuntimeThread {
            command_sender,
            handle: None,
            engine_stop: Arc::new(AtomicBool::new(true)),
            engine_handles: Vec::new(),
            shared,
            panic_message: Arc::new(Mutex::new(None)),
        }
    }

    pub(crate) fn shutdown(&mut self) {
        let _ = self.command_sender.send(RuntimeCommand::Shutdown);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.engine_stop.store(true, Ordering::SeqCst);
        self.shared.notify_all();
        for handle in self.engine_handles.drain(..) {
            let _ = handle.join();
        }
    }

    pub(crate) fn panic_message(&self) -> Option<String> {
        self.panic_message.lock().ok().and_then(|slot| slot.clone())
    }
}

impl Drop for RuntimeThread {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_state::{CoreState, PlaybackAction, PlaybackState};
    use crate::document::{Chunk, Clip, ClipDescriptor};
    use crate::hardware::RawIqSamples;
    use num_complex::Complex;
    use std::sync::Mutex;

    struct CaptureSource {
        packets: Arc<Mutex<Vec<Vec<Complex<f32>>>>>,
    }

    impl SignalSource for CaptureSource {
        fn update(&mut self, _params: &mut HardwareParams) -> crate::hardware::HardwareResult {
            crate::hardware::HardwareResult {
                active_streams: Vec::new(),
            }
        }

        fn shutdown(self: Box<Self>) {}

        fn push_tx_packet(
            &mut self,
            _device_id: &HardwareDeviceId,
            _stream_index: usize,
            samples: Vec<Complex<f32>>,
        ) -> bool {
            self.packets.lock().unwrap().push(samples);
            true
        }

        fn clear_tx_buffers(&mut self) {
            self.packets.lock().unwrap().clear();
        }
    }

    fn recording_state(start: f64) -> CoreState {
        let mut state = CoreState::new(0);
        state.playhead = start;
        let recording_id = state.start_recording(chrono::Utc::now(), start);
        state.playback = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
        state
    }

    #[test]
    fn recording_playhead_falls_back_to_wall_clock_without_active_streams() {
        let mut state = recording_state(12.0);
        advance_playhead(&mut state, 0.25, false);
        assert!((state.playhead - 12.25).abs() < 1e-9);
        advance_playhead(&mut state, 0.5, false);
        assert!((state.playhead - 12.75).abs() < 1e-9);
    }

    #[test]
    fn active_hardware_streams_take_precedence_over_wall_clock() {
        let mut state = recording_state(12.0);
        // Wall-clock fallback advanced the playhead while no stream was active.
        advance_playhead(&mut state, 0.25, false);
        assert!((state.playhead - 12.25).abs() < 1e-9);

        // Once a hardware stream is active, it controls the recording
        // playhead and wall-clock time is not used.
        advance_playhead(&mut state, 0.5, true);
        assert_eq!(state.playhead, 12.0);
    }

    #[test]
    fn plain_playback_advances_with_wall_clock() {
        let mut state = CoreState::new(0);
        state.playback = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Play,
        });
        advance_playhead(&mut state, 0.25, true);
        assert!((state.playhead - 0.25).abs() < 1e-9);
    }

    #[test]
    fn playback_transmits_a_transmit_clip_through_the_synthetic_tx_stream() {
        use crate::analysis::Analysis;
        use crate::core::{AppMode, Core, CoreCommand};
        use crate::hardware::StreamDirection;
        use crate::hardware::SyntheticSource;

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping playback transmit test");
            return;
        };
        let source = SyntheticSource::new(256);
        let tx_output = source.tx_output_handle();
        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(source)),
            Some(Analysis::new(device.clone(), queue.clone())),
            None,
            None,
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            core.tick();
            let ready = core
                .hardware_params
                .devices
                .values()
                .any(|device| !device.tx_streams.is_empty());
            if ready || std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        core.execute(CoreCommand::HardwareSetActive {
            direction: StreamDirection::Tx,
            device_id: None,
            stream_index: Some(0),
            active: true,
        })
        .unwrap();
        // Wait for the synthetic source to report the active TX stream.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            core.tick();
            let state = core.hardware_state_json();
            if state["devices"][0]["tx_streams"][0]["state"] == "active" {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "synthetic TX stream never became active: {state}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        {
            let mut state = core.shared.lock();
            let clip_sample_rate = 48_000.0;
            let sample_count = 2048usize;
            let samples: Box<[Complex<f32>]> = (0..sample_count)
                .map(|i| {
                    let phase = std::f64::consts::TAU * 5_000.0 * i as f64 / clip_sample_rate;
                    Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let chunk = Chunk::upload(&device, &queue, &RawIqSamples::CF32(samples));
            let descriptor = ClipDescriptor {
                name: "TX tone".to_string(),
                direction: ClipDirection::Transmit,
                frequency: 100_010_000.0,
                sample_rate: clip_sample_rate,
                reference_time: 0.0,
                chunk_size: sample_count,
                fft_size: 64,
                averaging_count: 1,
            };
            let mut clip = Clip::new(descriptor);
            let clip_id = state.ids.clip();
            let chunk_id = state.ids.chunk();
            let document_id = state.document_id;
            state.chunks.insert(document_id, chunk_id, chunk);
            clip.chunks.push_back(chunk_id);
            state.document.clips.insert(clip_id, clip);
        }
        core.execute(CoreCommand::PlaybackStart {
            start_time: Some(0.0),
        })
        .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            core.tick();
            let length = tx_output.lock().unwrap().len();
            if length > 0 || std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = core.execute(CoreCommand::PlaybackStop { token: None });
        let output = tx_output.lock().unwrap().clone();
        assert!(
            !output.is_empty(),
            "synthetic TX worker did not receive any transmitted samples"
        );
        let peak = output
            .iter()
            .map(|sample| sample.norm())
            .fold(0.0f32, f32::max);
        assert!(peak > 0.05, "transmitted output was silent (peak {peak})");
    }

    #[test]
    fn transmit_pipeline_converts_a_transmit_clip_into_hardware_rate_packets() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping transmit pipeline test");
            return;
        };
        let shared = SharedState::new(device.limits().max_storage_buffer_binding_size);
        let clip_sample_rate = 48_000.0;
        let clip_frequency = 100_010_000.0;
        let hardware_rate = 100_000.0;
        let hardware_frequency = 100_000_000.0;
        let sample_count = 2048usize;
        let clip_id;
        let clip_end_time;
        {
            let mut state = shared.lock();
            let samples: Box<[Complex<f32>]> = (0..sample_count)
                .map(|i| {
                    let phase = std::f64::consts::TAU * 5_000.0 * i as f64 / clip_sample_rate;
                    Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let chunk = Chunk::upload(&device, &queue, &RawIqSamples::CF32(samples));
            let descriptor = ClipDescriptor {
                name: "TX tone".to_string(),
                direction: ClipDirection::Transmit,
                frequency: clip_frequency,
                sample_rate: clip_sample_rate,
                reference_time: 0.0,
                chunk_size: sample_count,
                fft_size: 64,
                averaging_count: 1,
            };
            clip_end_time = descriptor.time(1.0);
            let mut clip = Clip::new(descriptor);
            let clip_id_alloc = state.ids.clip();
            let chunk_id = state.ids.chunk();
            let document_id = state.document_id;
            state.chunks.insert(document_id, chunk_id, chunk);
            clip.chunks.push_back(chunk_id);
            state.document.clips.insert(clip_id_alloc, clip);
            clip_id = clip_id_alloc;
        }
        let packets = Arc::new(Mutex::new(Vec::new()));
        let mut source: Option<Box<dyn SignalSource>> = Some(Box::new(CaptureSource {
            packets: Arc::clone(&packets),
        }));
        let mut synths = HashMap::new();
        let spec = TxStreamSpec {
            device_id: "test".to_string(),
            stream_index: 0,
            frequency: hardware_frequency,
            sample_rate: hardware_rate,
        };
        let meta = TxClipMeta {
            clip_id,
            frequency: clip_frequency,
            sample_rate: clip_sample_rate,
            start_time: 0.0,
            end_time: clip_end_time,
        };
        sync_tx_stream(
            &device,
            &queue,
            &shared,
            &mut source,
            &mut synths,
            spec,
            0.0,
            100.0,
            2500.0,
            &[meta],
        );
        let packets = packets.lock().unwrap().clone();
        assert!(!packets.is_empty(), "no TX packets were produced");
        let total: usize = packets.iter().map(Vec::len).sum();
        let peak = packets
            .iter()
            .flatten()
            .map(|sample| sample.norm())
            .fold(0.0f32, f32::max);
        let expected = sample_count as f64 / clip_sample_rate * hardware_rate;
        assert!(
            (total as f64 - expected).abs() < expected * 0.25,
            "produced {total} samples, expected about {expected}"
        );
        assert!(peak > 0.05, "transmit output was silent (peak {peak})");
        // The clip's 5 kHz offset around a 100.010 MHz center lands at
        // 100.015 MHz, i.e. +15 kHz at the 100 kHz hardware baseband rate.
        let flat: Vec<Complex<f32>> = packets.iter().flatten().copied().collect();
        let tone = |frequency: f64| -> f32 {
            let mid = &flat[flat.len() / 3..flat.len() * 2 / 3];
            let sum: Complex<f64> = mid
                .iter()
                .enumerate()
                .map(|(index, sample)| {
                    let phase = -std::f64::consts::TAU * frequency * index as f64 / hardware_rate;
                    Complex::new(f64::from(sample.re), f64::from(sample.im))
                        * Complex::new(phase.cos(), phase.sin())
                })
                .sum();
            (sum.norm() / mid.len() as f64) as f32
        };
        let wanted = tone(15_000.0);
        let wrong = tone(5_000.0);
        assert!(wanted > 0.15, "wanted TX tone missing: {wanted}");
        assert!(
            wanted > wrong * 4.0,
            "TX tone at wrong frequency: wanted {wanted}, wrong {wrong}"
        );
    }

    #[test]
    fn synthetic_sink_records_a_synthesized_transmit_packet() {
        use crate::analysis::Analysis;
        use crate::core::{AppMode, Core, CoreCommand};
        use crate::hardware::{StreamDirection, SyntheticSink};

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping synthetic sink transmit test");
            return;
        };
        let hardware_rate = 100_000.0;
        let sink = SyntheticSink::with_sample_rate(hardware_rate);
        let packets_handle = sink.tx_packets_handle();
        let mut core = Core::new(
            AppMode::Headless,
            Some(Box::new(sink)),
            Some(Analysis::new(device.clone(), queue.clone())),
            None,
            None,
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            core.tick();
            let ready = core
                .hardware_params
                .devices
                .values()
                .any(|device| !device.tx_streams.is_empty());
            if ready || std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        core.execute(CoreCommand::HardwareSetActive {
            direction: StreamDirection::Tx,
            device_id: None,
            stream_index: Some(0),
            active: true,
        })
        .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            core.tick();
            let state = core.hardware_state_json();
            if state["devices"][0]["tx_streams"][0]["state"] == "active" {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "synthetic sink TX stream never became active: {state}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        let clip_sample_rate = 48_000.0;
        let sample_count = 24_000usize;
        {
            let mut state = core.shared.lock();
            let samples: Box<[Complex<f32>]> = (0..sample_count)
                .map(|i| {
                    let phase = std::f64::consts::TAU * 5_000.0 * i as f64 / clip_sample_rate;
                    Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let chunk = Chunk::upload(&device, &queue, &RawIqSamples::CF32(samples));
            let descriptor = ClipDescriptor {
                name: "Sink TX tone".to_string(),
                direction: ClipDirection::Transmit,
                frequency: 100_010_000.0,
                sample_rate: clip_sample_rate,
                reference_time: 0.0,
                chunk_size: sample_count,
                fft_size: 64,
                averaging_count: 1,
            };
            let mut clip = Clip::new(descriptor);
            let clip_id = state.ids.clip();
            let chunk_id = state.ids.chunk();
            let document_id = state.document_id;
            state.chunks.insert(document_id, chunk_id, chunk);
            clip.chunks.push_back(chunk_id);
            state.document.clips.insert(clip_id, clip);
        }
        core.execute(CoreCommand::PlaybackStart {
            start_time: Some(0.0),
        })
        .unwrap();
        let expected = sample_count as f64 / clip_sample_rate * hardware_rate;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            core.tick();
            let total: usize = packets_handle.lock().unwrap().iter().map(Vec::len).sum();
            if total as f64 >= expected * 0.75 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "synthetic sink received {total} samples, expected about {expected}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let settle = std::time::Instant::now() + Duration::from_millis(150);
        while std::time::Instant::now() < settle {
            core.tick();
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = core.execute(CoreCommand::PlaybackStop { token: None });
        let packets = packets_handle.lock().unwrap().clone();
        assert!(!packets.is_empty(), "synthetic sink recorded no packets");
        let packet_len = packets[0].len();
        assert!(
            packet_len >= 4 && packet_len.is_power_of_two(),
            "unexpected synthesized packet length {packet_len}"
        );
        assert!(
            packets.iter().all(|packet| packet.len() == packet_len),
            "synthesized packets do not share the ISTFT chunk size"
        );
        let flat: Vec<Complex<f32>> = packets.iter().flatten().copied().collect();
        assert!(
            (flat.len() as f64 - expected).abs() < expected * 0.25,
            "synthesized packet total {} samples, expected about {expected}",
            flat.len()
        );
        let tone = |frequency: f64| -> f32 {
            let mid = &flat[flat.len() / 3..flat.len() * 2 / 3];
            let sum: Complex<f64> = mid
                .iter()
                .enumerate()
                .map(|(index, sample)| {
                    let phase = -std::f64::consts::TAU * frequency * index as f64 / hardware_rate;
                    Complex::new(f64::from(sample.re), f64::from(sample.im))
                        * Complex::new(phase.cos(), phase.sin())
                })
                .sum();
            (sum.norm() / mid.len() as f64) as f32
        };
        let wanted = tone(15_000.0);
        let wrong = tone(5_000.0);
        assert!(wanted > 0.15, "wanted sink TX tone missing: {wanted}");
        assert!(
            wanted > wrong * 4.0,
            "sink TX tone at wrong frequency: wanted {wanted}, wrong {wrong}"
        );
    }

    #[test]
    fn transmit_pipeline_output_has_a_constant_envelope() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping transmit envelope test");
            return;
        };
        let hardware_rate = 100_000.0;
        let hardware_frequency = 100_000_000.0;
        let clip_sample_rate = 48_000.0;
        let sample_count = 4096usize;
        // Offsets whose nearest bin center is odd unless the plan enforces an
        // even slice-center parity.
        for offset in [1_562.5, 5_000.0, -1_562.5] {
            let clip_frequency = hardware_frequency + offset;
            let shared = SharedState::new(device.limits().max_storage_buffer_binding_size);
            let clip_id;
            let clip_end_time;
            {
                let mut state = shared.lock();
                let samples: Box<[Complex<f32>]> = (0..sample_count)
                    .map(|i| {
                        let phase = std::f64::consts::TAU * 5_000.0 * i as f64 / clip_sample_rate;
                        Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                let chunk = Chunk::upload(&device, &queue, &RawIqSamples::CF32(samples));
                let descriptor = ClipDescriptor {
                    name: "TX tone".to_string(),
                    direction: ClipDirection::Transmit,
                    frequency: clip_frequency,
                    sample_rate: clip_sample_rate,
                    reference_time: 0.0,
                    chunk_size: sample_count,
                    fft_size: 64,
                    averaging_count: 1,
                };
                clip_end_time = descriptor.time(1.0);
                let mut clip = Clip::new(descriptor);
                clip_id = state.ids.clip();
                let chunk_id = state.ids.chunk();
                let document_id = state.document_id;
                state.chunks.insert(document_id, chunk_id, chunk);
                clip.chunks.push_back(chunk_id);
                state.document.clips.insert(clip_id, clip);
            }
            let packets = Arc::new(Mutex::new(Vec::new()));
            let mut source: Option<Box<dyn SignalSource>> = Some(Box::new(CaptureSource {
                packets: Arc::clone(&packets),
            }));
            let mut synths = HashMap::new();
            sync_tx_stream(
                &device,
                &queue,
                &shared,
                &mut source,
                &mut synths,
                TxStreamSpec {
                    device_id: "test".to_string(),
                    stream_index: 0,
                    frequency: hardware_frequency,
                    sample_rate: hardware_rate,
                },
                0.0,
                500.0,
                2_500.0,
                &[TxClipMeta {
                    clip_id,
                    frequency: clip_frequency,
                    sample_rate: clip_sample_rate,
                    start_time: 0.0,
                    end_time: clip_end_time,
                }],
            );
            let packets = packets.lock().unwrap().clone();
            let flat: Vec<Complex<f32>> = packets.iter().flatten().copied().collect();
            assert!(
                flat.len() > sample_count,
                "offset {offset}: no synthesized samples ({})",
                flat.len()
            );
            let margin = flat.len() / 5;
            let mid = &flat[margin..flat.len() - margin];
            let envelope: Vec<f32> = mid.iter().map(|sample| sample.norm()).collect();
            let mean = envelope.iter().sum::<f32>() / envelope.len() as f32;
            let variance = envelope
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f32>()
                / envelope.len() as f32;
            let min = envelope.iter().cloned().fold(f32::MAX, f32::min);
            assert!(
                variance.sqrt() / mean < 0.05 && min > mean * 0.75,
                "offset {offset}: amplitude-modulated output (mean {mean}, rms {:.4}, min {min})",
                variance.sqrt()
            );
        }
    }
}
