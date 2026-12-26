//! Background signal-processing runtime.
//!
//! All capture, recording, GPU upload, metering, processor analysis, and
//! spectrogram generation run independently of the UI:
//!
//! * the **capture** thread owns the [`SignalSource`] and polls it on its own
//!   cadence, publishing hardware status and forwarding new IQ chunks;
//! * the **coordinator** thread owns the live recording document mirror and
//!   the single incoming-work channel. Its loop waits for work or a
//!   housekeeping deadline, applies document/recording updates, uploads and
//!   DC-blocks new chunks, and dispatches snapshots to the engine threads
//!   without waiting for them. The time blocked in [`wait_for_work`] is the
//!   coordinator's idle window, so instrumentation around that call and
//!   [`RuntimeCoordinator::handle_work_batch`] measures the dispatch fraction
//!   of real time;
//! * the **processor** and **spectrogram** engine threads own
//!   [`ProcessorPipelineEngine`] and [`SpectrogramEngine`] respectively and
//!   consume independent snapshot queues, so a slow processor catch-up cannot
//!   stall spectrogram generation. Each engine loop's `recv` wait is its idle
//!   window for the same kind of profile;
//! * the **meter** thread owns `ReceiveMeter` and consumes accepted batches
//!   from a short drop-oldest queue, so a meter that falls behind discards
//!   stale chunks instead of replaying a backlog.
//!
//! The UI only submits document/session updates to this runtime and reads
//! published state (recording events, the spectrogram store, histories, and
//! meter readings). No processing deadline is derived from UI ticks.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use chrono::{DateTime, Utc};
use wgpu::{Device, Queue};

use crate::{
    analysis::{
        AnalysisError, DocumentContext, NewProcessor, ProcessingEpoch, WorkerProgress,
        clips_requiring_processor_reset, clips_requiring_spectrogram_rebuild,
    },
    batch::processing_batch_target_ms,
    clip_pipeline::{ProcessorPipelineEngine, SpectrogramEngine},
    document::{
        Clip, ClipDescriptor, ClipId, Document, DocumentAllocators, GpuReceiveChunk,
        RecordingClipUpdate, RecordingId,
    },
    hardware::{
        HardwareParams, HardwareStatus, ReceiveStreamChunk, ReceiveStreamDescriptor, SignalSource,
        StreamId,
    },
    receive_dc_block::{DcBlockStreamConfig, ReceiveDcBlocker},
    receive_meter::{MeterReading, ReceiveMeter},
    spectrogram_config::{SpectrogramTargets, resolve_for_device},
    spectrogram_pipeline::SpectrogramStore,
};

/// Poll cadence while at least one receive stream is active.
const ACTIVE_CAPTURE_POLL: Duration = Duration::from_millis(5);
/// Poll cadence while no receive stream is active.
const IDLE_CAPTURE_POLL: Duration = Duration::from_millis(20);
/// Periodic wake-up used for continuous-window expiry when no capture chunks
/// are arriving.
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(20);
/// Maximum number of incoming commands coalesced into one coordinator pass.
const MAX_WORK_BATCH: usize = 256;
/// Number of pending meter batches kept before the oldest is dropped.
const METER_QUEUE_CAPACITY: usize = 4;
/// Maximum meter readbacks in flight before the meter thread stops taking new
/// batches; the short queue keeps only the newest samples meanwhile.
const METER_MAX_PENDING_READBACKS: usize = 4;
/// Meter poll cadence while readbacks are pending or readings are decaying.
const METER_POLL_INTERVAL: Duration = Duration::from_millis(5);
/// Meter queue wait when there is nothing to poll, so an idle meter does not
/// touch the GPU.
const METER_IDLE_WAIT: Duration = Duration::from_millis(100);

type StreamSignature = Vec<(StreamId, u64, u64, usize, bool)>;

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

// ---------------------------------------------------------------------------
// Capture thread
// ---------------------------------------------------------------------------

/// Newly captured source output forwarded to the coordinator.
pub(crate) struct CapturedWork {
    pub active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
    pub chunks: Vec<ReceiveStreamChunk>,
    pub dc_block_configs: HashMap<StreamId, DcBlockStreamConfig>,
}

enum CaptureCommand {
    SetParams {
        revision: u64,
        params: HardwareParams,
    },
    SetDemand(bool),
    Shutdown,
}

/// Handle to the background capture thread that owns the signal source.
pub(crate) struct CaptureHandle {
    sender: Option<Sender<CaptureCommand>>,
    handle: Option<JoinHandle<()>>,
    panic_message: Arc<Mutex<Option<String>>>,
}

impl CaptureHandle {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        source: Box<dyn SignalSource>,
        params: HardwareParams,
        revision: u64,
        demand: bool,
        runtime_sender: Sender<RuntimeCommand>,
        status: Arc<Mutex<HardwareStatus>>,
        error_slot: Arc<Mutex<Option<AnalysisError>>>,
    ) -> Result<Self, AnalysisError> {
        let (sender, receiver) = mpsc::channel();
        let panic_message = Arc::new(Mutex::new(None));
        let panic_slot = Arc::clone(&panic_message);
        let error_slot_thread = Arc::clone(&error_slot);
        let (ready_sender, ready_receiver) = mpsc::channel();
        if let Ok(mut slot) = status.lock() {
            *slot = HardwareStatus {
                revision,
                params: params.clone(),
                active_streams: Vec::new(),
                last_error: source.last_error(),
            };
        }
        let handle = thread::Builder::new()
            .name("sdr-capture".to_string())
            .spawn(move || {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                    capture_thread_loop(
                        source,
                        params,
                        revision,
                        demand,
                        receiver,
                        runtime_sender,
                        status,
                        ready_sender,
                    );
                })) {
                    let message = panic_payload_message(payload);
                    if let Ok(mut slot) = panic_slot.lock() {
                        *slot = Some(message.clone());
                    }
                    if let Ok(mut slot) = error_slot_thread.lock() {
                        *slot = Some(AnalysisError::WorkerPanicked { message });
                    }
                }
            })
            .map_err(|error| AnalysisError::Unavailable {
                message: format!("could not start capture worker thread: {error}"),
            })?;
        // Give the first source poll a chance to publish the initial hardware
        // state (device list, stream ranges, active streams). A slow hardware
        // update continues in the background; callers observe it through the
        // shared status later.
        let _ = ready_receiver.recv_timeout(Duration::from_secs(2));
        Ok(CaptureHandle {
            sender: Some(sender),
            handle: Some(handle),
            panic_message,
        })
    }

    pub(crate) fn set_params(&self, revision: u64, params: HardwareParams) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(CaptureCommand::SetParams { revision, params });
        }
    }

    pub(crate) fn set_demand(&self, demand: bool) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(CaptureCommand::SetDemand(demand));
        }
    }

    pub(crate) fn shutdown(&mut self) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(CaptureCommand::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub(crate) fn panic_message(&self) -> Option<String> {
        self.panic_message.lock().ok().and_then(|slot| slot.clone())
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_thread_loop(
    mut source: Box<dyn SignalSource>,
    mut params: HardwareParams,
    mut revision: u64,
    mut demand: bool,
    receiver: Receiver<CaptureCommand>,
    runtime_sender: Sender<RuntimeCommand>,
    status: Arc<Mutex<HardwareStatus>>,
    ready_sender: Sender<()>,
) {
    let mut ready_sender = Some(ready_sender);
    let mut next_poll = Instant::now();
    let mut poll_now = true;
    let mut last_streams_signature: Option<StreamSignature> = None;

    'outer: loop {
        let mut shutdown = false;
        loop {
            let wait = if poll_now {
                Duration::ZERO
            } else {
                next_poll.saturating_duration_since(Instant::now())
            };
            let command = if wait.is_zero() && !poll_now {
                match receiver.try_recv() {
                    Ok(command) => Some(command),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        shutdown = true;
                        None
                    }
                }
            } else {
                match receiver.recv_timeout(wait) {
                    Ok(command) => Some(command),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => {
                        shutdown = true;
                        None
                    }
                }
            };
            match command {
                Some(CaptureCommand::SetParams {
                    revision: new_revision,
                    params: new_params,
                }) => {
                    revision = new_revision;
                    params = new_params;
                    poll_now = true;
                }
                Some(CaptureCommand::SetDemand(new_demand)) => {
                    demand = new_demand;
                    poll_now = true;
                }
                Some(CaptureCommand::Shutdown) => {
                    shutdown = true;
                }
                None => break,
            }
            if shutdown {
                break;
            }
        }
        if shutdown {
            break 'outer;
        }
        if !poll_now && Instant::now() < next_poll {
            continue;
        }

        poll_now = false;
        let result = source.update(&mut params);
        let last_error = source.last_error();
        let has_streams = !result.active_streams.is_empty();

        let mut configs = HashMap::new();
        let mut signature = Vec::with_capacity(result.active_streams.len());
        for (stream_id, descriptor) in &result.active_streams {
            let enabled = params
                .devices
                .get(&descriptor.device_id)
                .and_then(|device| device.rx_streams.get(descriptor.stream_index))
                .is_some_and(|stream| stream.dc_block);
            configs.insert(
                *stream_id,
                DcBlockStreamConfig {
                    enabled,
                    sample_rate: descriptor.sample_rate,
                },
            );
            signature.push((
                *stream_id,
                descriptor.frequency.to_bits(),
                descriptor.sample_rate.to_bits(),
                descriptor.chunk_size,
                enabled,
            ));
        }
        let streams_changed = last_streams_signature.as_ref() != Some(&signature);
        last_streams_signature = Some(signature);

        if let Ok(mut slot) = status.lock() {
            *slot = HardwareStatus {
                revision,
                params: params.clone(),
                active_streams: result.active_streams.clone(),
                last_error,
            };
        }
        if let Some(sender) = ready_sender.take() {
            let _ = sender.send(());
        }

        let chunks = if demand { result.chunks } else { Vec::new() };
        if !chunks.is_empty() || streams_changed {
            let _ = runtime_sender.send(RuntimeCommand::Captured(CapturedWork {
                active_streams: result.active_streams,
                chunks,
                dc_block_configs: configs,
            }));
        }

        let period = if has_streams {
            ACTIVE_CAPTURE_POLL
        } else {
            IDLE_CAPTURE_POLL
        };
        next_poll = Instant::now() + period;
    }

    source.shutdown();
}

// ---------------------------------------------------------------------------
// Coordinator commands and events
// ---------------------------------------------------------------------------

pub(crate) enum RuntimeCommand {
    Captured(CapturedWork),
    EnableMeter,
    SyncDocument {
        session: u64,
        document: Document,
        removed_processors: Vec<usize>,
        new_processors: Vec<NewProcessor>,
        generation: u64,
        target_ms: f64,
    },
    StartRecording {
        session: u64,
        recording_id: RecordingId,
        wall_clock_start_time: DateTime<Utc>,
        document_start_time: f64,
        stream_to_clip: BTreeMap<StreamId, ClipId>,
        context: DocumentContext,
    },
    StopRecording {
        session: u64,
        recording_id: RecordingId,
        reply: Sender<()>,
    },
    SetTransport {
        session: u64,
        loop_active: bool,
        retain_seconds: f64,
    },
    Reset {
        session: u64,
        reply: Sender<()>,
    },
    Shutdown,
}

/// Events published by the coordinator for the document owner to apply.
#[derive(Clone, Debug)]
pub(crate) enum RuntimeEvent {
    RecordingBatch {
        session: u64,
        recording_id: RecordingId,
        updates: Vec<RecordingClipUpdate>,
    },
    RecordingTrim {
        session: u64,
        clip_id: ClipId,
        start_index: isize,
    },
}

impl RuntimeEvent {
    pub(crate) fn session(&self) -> u64 {
        match self {
            RuntimeEvent::RecordingBatch { session, .. }
            | RuntimeEvent::RecordingTrim { session, .. } => *session,
        }
    }
}

// ---------------------------------------------------------------------------
// Engine workers
// ---------------------------------------------------------------------------

enum ProcessorEngineCommand {
    SyncAndAdvance {
        document: Document,
        active_clips: BTreeSet<ClipId>,
        removed_processors: Vec<usize>,
        new_processors: Vec<NewProcessor>,
        epoch: u64,
        generation: u64,
        target_ms: f64,
    },
}

enum SpectrogramEngineCommand {
    SyncAndAdvance {
        document: Document,
        active_clips: BTreeSet<ClipId>,
        epoch: u64,
        target_ms: f64,
    },
}

struct EngineWorker<C: Send + 'static> {
    sender: Option<Sender<C>>,
    handle: Option<JoinHandle<()>>,
    panic_message: Arc<Mutex<Option<String>>>,
    stop: Arc<AtomicBool>,
    error: Option<AnalysisError>,
}

impl<C: Send + 'static> EngineWorker<C> {
    fn spawn(
        name: &'static str,
        worker: impl FnOnce(Receiver<C>, Arc<AtomicBool>) + Send + 'static,
    ) -> Self {
        let (sender, receiver) = mpsc::channel::<C>();
        let panic_message = Arc::new(Mutex::new(None));
        let panic_slot = Arc::clone(&panic_message);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                if let Err(payload) =
                    catch_unwind(AssertUnwindSafe(|| worker(receiver, stop_thread)))
                    && let Ok(mut slot) = panic_slot.lock()
                {
                    *slot = Some(panic_payload_message(payload));
                }
            });
        let (handle, error) = match handle {
            Ok(handle) => (Some(handle), None),
            Err(error) => (
                None,
                Some(AnalysisError::Unavailable {
                    message: format!("could not start engine worker thread {name}: {error}"),
                }),
            ),
        };
        EngineWorker {
            sender: Some(sender),
            handle,
            panic_message,
            stop,
            error,
        }
    }

    fn send(&mut self, command: C) -> Result<(), AnalysisError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self
            .handle
            .as_ref()
            .is_some_and(|handle| handle.is_finished())
        {
            return Err(self.record_failure());
        }
        match &self.sender {
            Some(sender) => sender.send(command).map_err(|_| self.record_failure()),
            None => Err(self.record_failure()),
        }
    }

    fn record_failure(&mut self) -> AnalysisError {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let error = match self.panic_message.lock() {
            Ok(slot) => match slot.as_ref() {
                Some(message) => AnalysisError::WorkerPanicked {
                    message: message.clone(),
                },
                None => AnalysisError::WorkerDisconnected,
            },
            Err(_) => AnalysisError::WorkerDisconnected,
        };
        self.error = Some(error.clone());
        error
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.sender.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<C: Send + 'static> Drop for EngineWorker<C> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn spawn_processor_worker(
    device: Device,
    queue: Queue,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
) -> EngineWorker<ProcessorEngineCommand> {
    EngineWorker::spawn("sdr-processor", move |receiver, stop| {
        processor_engine_thread_loop(receiver, stop, device, queue, epoch, progress)
    })
}

fn spawn_spectrogram_worker(
    device: Device,
    queue: Queue,
    store: SpectrogramStore,
    epoch: ProcessingEpoch,
) -> EngineWorker<SpectrogramEngineCommand> {
    EngineWorker::spawn("sdr-spectrogram", move |receiver, stop| {
        spectrogram_engine_thread_loop(receiver, stop, device, queue, store, epoch)
    })
}

fn processor_engine_thread_loop(
    receiver: Receiver<ProcessorEngineCommand>,
    stop: Arc<AtomicBool>,
    device: Device,
    queue: Queue,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
) {
    let mut engine = ProcessorPipelineEngine::new(device, queue);
    let mut prev_document = Document::new();

    // Wait for the next snapshot. Time blocked here is this engine's idle
    // window for profiling.
    while !stop.load(Ordering::Relaxed) {
        let command = match receiver.recv() {
            Ok(command) => command,
            Err(_) => break,
        };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match command {
            ProcessorEngineCommand::SyncAndAdvance {
                document,
                active_clips,
                removed_processors,
                new_processors,
                epoch: msg_epoch,
                generation,
                target_ms,
            } => {
                for processor_id in removed_processors {
                    engine.remove_processor(processor_id);
                }
                for new_processor in new_processors {
                    engine.add_processor(
                        new_processor.instance_id,
                        new_processor.associated_clip,
                        new_processor.center_frequency,
                        new_processor.start_time,
                        new_processor.end_time,
                        new_processor.processor,
                    );
                }
                let changed = clips_requiring_processor_reset(&prev_document, &document);
                engine.set_target_ms(target_ms);
                engine.sync_document(&document, &changed);
                prev_document = document;
                if msg_epoch >= epoch.current() {
                    let aborted = engine.advance(&prev_document, &active_clips, &|| {
                        stop.load(Ordering::Relaxed) || epoch.current() != msg_epoch
                    });
                    if aborted {
                        log::debug!(
                            "stopping stale processing pass at epoch {msg_epoch} \
                             (current epoch {})",
                            epoch.current()
                        );
                    } else {
                        publish_progress(&engine, &prev_document, &progress, generation);
                    }
                }
            }
        }
    }
}

fn spectrogram_engine_thread_loop(
    receiver: Receiver<SpectrogramEngineCommand>,
    stop: Arc<AtomicBool>,
    device: Device,
    queue: Queue,
    store: SpectrogramStore,
    epoch: ProcessingEpoch,
) {
    let mut engine = SpectrogramEngine::new(device, queue, store);
    let mut prev_document = Document::new();

    // Wait for the next snapshot. Time blocked here is this engine's idle
    // window for profiling.
    while !stop.load(Ordering::Relaxed) {
        let command = match receiver.recv() {
            Ok(command) => command,
            Err(_) => break,
        };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match command {
            SpectrogramEngineCommand::SyncAndAdvance {
                document,
                active_clips,
                epoch: msg_epoch,
                target_ms,
            } => {
                let rebuild = clips_requiring_spectrogram_rebuild(&prev_document, &document);
                engine.set_target_ms(target_ms);
                engine.sync_document(&document, &rebuild);
                prev_document = document;
                if msg_epoch >= epoch.current() {
                    let aborted = engine.advance(&prev_document, &active_clips, &|| {
                        stop.load(Ordering::Relaxed) || epoch.current() != msg_epoch
                    });
                    if aborted {
                        log::debug!(
                            "stopping stale spectrogram pass at epoch {msg_epoch} \
                             (current epoch {})",
                            epoch.current()
                        );
                    }
                }
            }
        }
    }
}

fn publish_progress(
    engine: &ProcessorPipelineEngine,
    document: &Document,
    progress: &Arc<Mutex<WorkerProgress>>,
    generation: u64,
) {
    let mut positions = BTreeMap::new();
    let ends = engine.processed_ends(document);
    for instance_id in engine.processor_ids() {
        positions.insert(instance_id, ends.clone());
    }
    if let Ok(mut progress) = progress.lock()
        && generation >= progress.generation
    {
        progress.generation = generation;
        progress.positions = positions;
    }
}

// ---------------------------------------------------------------------------
// Meter thread
// ---------------------------------------------------------------------------

enum MeterWait {
    Batch(Vec<GpuReceiveChunk>),
    Timeout,
    Closed,
}

struct MeterQueue {
    inner: Mutex<MeterQueueInner>,
    available: Condvar,
}

struct MeterQueueInner {
    batches: VecDeque<Vec<GpuReceiveChunk>>,
    closed: bool,
}

impl MeterQueue {
    fn new() -> Self {
        MeterQueue {
            inner: Mutex::new(MeterQueueInner {
                batches: VecDeque::new(),
                closed: false,
            }),
            available: Condvar::new(),
        }
    }

    /// Offer a batch to the meter. When the short queue is full, the oldest
    /// pending batch is dropped so the meter works on fresh samples instead of
    /// replaying stale ones.
    fn push(&self, chunks: Vec<GpuReceiveChunk>) {
        let mut inner = match self.inner.lock() {
            Ok(inner) => inner,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner.closed {
            return;
        }
        while inner.batches.len() >= METER_QUEUE_CAPACITY {
            inner.batches.pop_front();
        }
        inner.batches.push_back(chunks);
        self.available.notify_one();
    }

    /// Take the newest pending batch and discard older queued ones, or wait up
    /// to `timeout` for one to arrive.
    fn take(&self, timeout: Duration) -> MeterWait {
        let mut inner = match self.inner.lock() {
            Ok(inner) => inner,
            Err(poisoned) => poisoned.into_inner(),
        };
        let deadline = Instant::now() + timeout;
        loop {
            if !inner.batches.is_empty() {
                let newest = inner.batches.pop_back();
                inner.batches.clear();
                return match newest {
                    Some(batch) => MeterWait::Batch(batch),
                    None => MeterWait::Timeout,
                };
            }
            if inner.closed {
                return MeterWait::Closed;
            }
            let now = Instant::now();
            if now >= deadline {
                return MeterWait::Timeout;
            }
            let (guard, _) = match self.available.wait_timeout(inner, deadline - now) {
                Ok(result) => result,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner = guard;
        }
    }

    fn close(&self) {
        let mut inner = match self.inner.lock() {
            Ok(inner) => inner,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.closed = true;
        self.available.notify_all();
    }
}

struct MeterThread {
    queue: Arc<MeterQueue>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MeterThread {
    fn spawn(
        device: Device,
        queue: Queue,
        readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
        active_streams: Arc<Mutex<BTreeSet<StreamId>>>,
    ) -> Self {
        let meter_queue = Arc::new(MeterQueue::new());
        let stop = Arc::new(AtomicBool::new(false));
        let queue_thread = Arc::clone(&meter_queue);
        let stop_thread = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("sdr-meter".to_string())
            .spawn(move || {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                    meter_thread_loop(
                        device,
                        queue,
                        queue_thread,
                        readings,
                        active_streams,
                        stop_thread,
                    );
                })) {
                    log::error!(
                        "receive meter thread panicked: {}",
                        panic_payload_message(payload)
                    );
                }
            })
            .ok();
        MeterThread {
            queue: meter_queue,
            stop,
            handle,
        }
    }

    fn push(&self, chunks: Vec<GpuReceiveChunk>) {
        self.queue.push(chunks);
    }
}

impl Drop for MeterThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.queue.close();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn meter_thread_loop(
    device: Device,
    queue: Queue,
    meter_queue: Arc<MeterQueue>,
    readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
    active_streams: Arc<Mutex<BTreeSet<StreamId>>>,
    stop: Arc<AtomicBool>,
) {
    let mut meter = match ReceiveMeter::new(&device, &queue) {
        Ok(meter) => meter,
        Err(error) => {
            log::warn!("receive meter disabled: {error}");
            return;
        }
    };
    let mut last_poll = Instant::now();
    let mut has_readings = false;
    while !stop.load(Ordering::Relaxed) {
        let pending = meter.pending_readbacks();
        if pending < METER_MAX_PENDING_READBACKS {
            let wait = if pending > 0 || has_readings {
                METER_POLL_INTERVAL
            } else {
                METER_IDLE_WAIT
            };
            match meter_queue.take(wait) {
                MeterWait::Batch(chunks) => meter.push_chunks(&chunks),
                MeterWait::Timeout => {}
                MeterWait::Closed => break,
            }
        } else {
            // Keep polling readbacks while the queue drops stale batches.
            thread::sleep(METER_POLL_INTERVAL);
        }
        if meter.pending_readbacks() == 0 && !has_readings {
            continue;
        }
        let now = Instant::now();
        let dt = now.duration_since(last_poll).as_secs_f64();
        last_poll = now;
        meter.poll(dt);
        if let Ok(active) = active_streams.lock() {
            meter.retain_streams(&active);
        }
        let snapshot = meter.snapshot_readings();
        has_readings = !snapshot.is_empty();
        if let Ok(mut slot) = readings.lock() {
            *slot = snapshot;
        }
    }
}

// ---------------------------------------------------------------------------
// Coordinator
// ---------------------------------------------------------------------------

struct RuntimeRecording {
    wall_clock_start_time: DateTime<Utc>,
    document_start_time: f64,
    stream_to_clip: BTreeMap<StreamId, ClipId>,
    spectrogram_targets: SpectrogramTargets,
    allocators: DocumentAllocators,
    max_storage_buffer_binding_size: u64,
}

struct RuntimeCoordinator {
    device: Device,
    queue: Queue,
    store: Option<SpectrogramStore>,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
    event_sender: Sender<RuntimeEvent>,
    meter_readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
    error_slot: Arc<Mutex<Option<AnalysisError>>>,
    processor_worker: EngineWorker<ProcessorEngineCommand>,
    spectrogram_worker: Option<EngineWorker<SpectrogramEngineCommand>>,
    meter_thread: Option<MeterThread>,
    meter_active_streams: Arc<Mutex<BTreeSet<StreamId>>>,
    dc_block: ReceiveDcBlocker,
    session: u64,
    document: Document,
    active_clips: BTreeSet<ClipId>,
    generation: u64,
    target_ms: f64,
    recordings: BTreeMap<RecordingId, RuntimeRecording>,
    active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
    active_stream_ids: BTreeSet<StreamId>,
    transport_loop: bool,
    retain_seconds: f64,
    needs_engine_sync: bool,
    pending_removed_processors: Vec<usize>,
    pending_new_processors: Vec<NewProcessor>,
}

impl RuntimeCoordinator {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device,
        queue: Queue,
        store: Option<SpectrogramStore>,
        epoch: ProcessingEpoch,
        progress: Arc<Mutex<WorkerProgress>>,
        event_sender: Sender<RuntimeEvent>,
        meter_readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
        error_slot: Arc<Mutex<Option<AnalysisError>>>,
    ) -> RuntimeCoordinator {
        let processor_worker = spawn_processor_worker(
            device.clone(),
            queue.clone(),
            epoch.clone(),
            Arc::clone(&progress),
        );
        let spectrogram_worker = store.as_ref().map(|store| {
            spawn_spectrogram_worker(device.clone(), queue.clone(), store.clone(), epoch.clone())
        });
        RuntimeCoordinator {
            device,
            queue,
            store,
            epoch,
            progress,
            event_sender,
            meter_readings,
            error_slot,
            processor_worker,
            spectrogram_worker,
            meter_thread: None,
            meter_active_streams: Arc::new(Mutex::new(BTreeSet::new())),
            dc_block: ReceiveDcBlocker::new(),
            session: 1,
            document: Document::new(),
            active_clips: BTreeSet::new(),
            generation: 0,
            target_ms: processing_batch_target_ms(),
            recordings: BTreeMap::new(),
            active_streams: Vec::new(),
            active_stream_ids: BTreeSet::new(),
            transport_loop: false,
            retain_seconds: 0.0,
            needs_engine_sync: false,
            pending_removed_processors: Vec::new(),
            pending_new_processors: Vec::new(),
        }
    }

    fn run(mut self, receiver: Receiver<RuntimeCommand>) {
        loop {
            match wait_for_work(&receiver) {
                WorkWait::Disconnected => break,
                WorkWait::Housekeeping => {
                    self.run_housekeeping();
                    self.dispatch_engines_if_needed();
                }
                WorkWait::Messages(batch) => {
                    if !self.handle_work_batch(batch) {
                        break;
                    }
                }
            }
        }
    }

    fn set_error(&self, error: AnalysisError) {
        if let Ok(mut slot) = self.error_slot.lock()
            && slot.is_none()
        {
            *slot = Some(error);
        }
    }

    fn handle_work_batch(&mut self, batch: Vec<RuntimeCommand>) -> bool {
        for command in batch {
            match command {
                RuntimeCommand::Shutdown => {
                    return false;
                }
                RuntimeCommand::Reset { session, reply } => {
                    self.handle_reset(session);
                    let _ = reply.send(());
                }
                RuntimeCommand::Captured(work) => self.handle_captured(work),
                RuntimeCommand::EnableMeter => self.enable_meter(),
                RuntimeCommand::SyncDocument {
                    session,
                    document,
                    removed_processors,
                    new_processors,
                    generation,
                    target_ms,
                } => {
                    if session != self.session {
                        continue;
                    }
                    self.generation = generation;
                    self.target_ms = target_ms;
                    self.pending_removed_processors.extend(removed_processors);
                    self.pending_new_processors.extend(new_processors);
                    self.merge_document(document);
                    self.needs_engine_sync = true;
                }
                RuntimeCommand::StartRecording {
                    session,
                    recording_id,
                    wall_clock_start_time,
                    document_start_time,
                    stream_to_clip,
                    context,
                } => {
                    if session != self.session {
                        continue;
                    }
                    self.recordings.insert(
                        recording_id,
                        RuntimeRecording {
                            wall_clock_start_time,
                            document_start_time,
                            stream_to_clip,
                            spectrogram_targets: context.spectrogram_targets,
                            allocators: context.allocators,
                            max_storage_buffer_binding_size: context
                                .max_storage_buffer_binding_size,
                        },
                    );
                    self.active_clips = self.recording_clip_ids();
                    self.needs_engine_sync = true;
                }
                RuntimeCommand::StopRecording {
                    session,
                    recording_id,
                    reply,
                } => {
                    if session == self.session {
                        self.recordings.remove(&recording_id);
                        self.active_clips = self.recording_clip_ids();
                        self.needs_engine_sync = true;
                    }
                    let _ = reply.send(());
                }
                RuntimeCommand::SetTransport {
                    session,
                    loop_active,
                    retain_seconds,
                } => {
                    if session == self.session {
                        self.transport_loop = loop_active;
                        self.retain_seconds = retain_seconds;
                    }
                }
            }
        }

        self.run_housekeeping();
        self.dispatch_engines_if_needed();
        true
    }

    fn dispatch_engines_if_needed(&mut self) {
        if !self.needs_engine_sync {
            return;
        }
        if let Err(error) = self.dispatch_engines() {
            self.set_error(error);
            self.needs_engine_sync = false;
            return;
        }
        self.needs_engine_sync = false;
    }

    /// Enqueue one snapshot for each engine. The queues are independent, so a
    /// slow processor pass cannot delay spectrogram generation.
    fn dispatch_engines(&mut self) -> Result<(), AnalysisError> {
        let document = self.document.clone();
        let active_clips = self.active_clips.clone();
        let epoch = self.epoch.current();
        let generation = self.generation;
        let target_ms = self.target_ms;
        let removed_processors = std::mem::take(&mut self.pending_removed_processors);
        let new_processors = std::mem::take(&mut self.pending_new_processors);

        self.processor_worker
            .send(ProcessorEngineCommand::SyncAndAdvance {
                document: document.clone(),
                active_clips: active_clips.clone(),
                removed_processors,
                new_processors,
                epoch,
                generation,
                target_ms,
            })?;
        if let Some(worker) = &mut self.spectrogram_worker {
            worker.send(SpectrogramEngineCommand::SyncAndAdvance {
                document,
                active_clips,
                epoch,
                target_ms,
            })?;
        }
        Ok(())
    }

    fn handle_reset(&mut self, session: u64) {
        self.processor_worker.shutdown();
        if let Some(worker) = &mut self.spectrogram_worker {
            worker.shutdown();
        }
        self.processor_worker = spawn_processor_worker(
            self.device.clone(),
            self.queue.clone(),
            self.epoch.clone(),
            Arc::clone(&self.progress),
        );
        if let Ok(mut slot) = self.error_slot.lock() {
            *slot = None;
        }
        self.spectrogram_worker = self.store.as_ref().map(|store| {
            spawn_spectrogram_worker(
                self.device.clone(),
                self.queue.clone(),
                store.clone(),
                self.epoch.clone(),
            )
        });
        if let Some(store) = &self.store {
            store.clear();
        }
        self.session = session;
        self.document = Document::new();
        self.active_clips.clear();
        self.recordings.clear();
        self.pending_removed_processors.clear();
        self.pending_new_processors.clear();
        self.needs_engine_sync = false;
        self.transport_loop = false;
        self.retain_seconds = 0.0;
        self.generation = 0;
        if let Ok(mut slot) = self.progress.lock() {
            *slot = WorkerProgress::default();
        }
    }

    fn merge_document(&mut self, mut core_document: Document) {
        let active_recording_clips = self.recording_clip_ids();
        for clip_id in active_recording_clips {
            let Some(runtime_clip) = self.document.clips.get(&clip_id) else {
                continue;
            };
            match core_document.clips.get_mut(&clip_id) {
                Some(core_clip) => {
                    let descriptor = core_clip.descriptor.clone();
                    let chunks = runtime_clip.chunks.clone();
                    *core_clip = Arc::new(Clip { descriptor, chunks });
                }
                None => {
                    core_document
                        .clips
                        .insert(clip_id, Arc::clone(runtime_clip));
                }
            }
        }
        self.document = core_document;
        self.active_clips = self.recording_clip_ids();
    }

    fn recording_clip_ids(&self) -> BTreeSet<ClipId> {
        self.recordings
            .values()
            .flat_map(|recording| recording.stream_to_clip.values().copied())
            .collect()
    }

    fn enable_meter(&mut self) {
        if self.meter_thread.is_some() {
            return;
        }
        self.meter_thread = Some(MeterThread::spawn(
            self.device.clone(),
            self.queue.clone(),
            Arc::clone(&self.meter_readings),
            Arc::clone(&self.meter_active_streams),
        ));
    }

    fn handle_captured(&mut self, work: CapturedWork) {
        self.active_streams = work.active_streams;
        self.active_stream_ids = self
            .active_streams
            .iter()
            .map(|(stream_id, _)| *stream_id)
            .collect();
        if let Ok(mut active) = self.meter_active_streams.lock() {
            *active = self.active_stream_ids.clone();
        }

        let needs_recording = !self.recordings.is_empty();
        let needs_meter = self.meter_thread.is_some();
        if work.chunks.is_empty() || (!needs_recording && !needs_meter) {
            return;
        }

        let mut uploaded: Vec<GpuReceiveChunk> = work
            .chunks
            .iter()
            .map(|chunk| {
                GpuReceiveChunk::upload(
                    &self.device,
                    &self.queue,
                    chunk.stream_id,
                    chunk.time,
                    &chunk.chunk,
                )
            })
            .collect();
        self.dc_block.process(
            &self.device,
            &self.queue,
            &mut uploaded,
            &work.dc_block_configs,
        );

        if let Some(meter) = &self.meter_thread {
            meter.push(uploaded.clone());
        }
        if !needs_recording {
            return;
        }

        let Some(recording_id) = self.recordings.keys().next().copied() else {
            return;
        };
        let mut updates: Vec<RecordingClipUpdate> = Vec::new();
        let mut update_index: BTreeMap<ClipId, usize> = BTreeMap::new();

        for gpu_chunk in uploaded {
            let Some((_, stream_descriptor)) = self
                .active_streams
                .iter()
                .find(|(stream_id, _)| *stream_id == gpu_chunk.stream_id)
            else {
                continue;
            };
            let stream_descriptor = Arc::clone(stream_descriptor);
            let Some(recording) = self.recordings.get_mut(&recording_id) else {
                break;
            };
            let existing_clip = recording.stream_to_clip.get(&gpu_chunk.stream_id).copied();
            let clip_id = if let Some(clip_id) = existing_clip {
                clip_id
            } else {
                let (fft_size, averaging_count) = match resolve_for_device(
                    &recording.spectrogram_targets,
                    stream_descriptor.sample_rate,
                    recording.max_storage_buffer_binding_size,
                ) {
                    Ok(settings) => settings,
                    Err(error) => {
                        log::error!(
                            "cannot create a recording clip for a {} Hz stream: {error}",
                            stream_descriptor.sample_rate
                        );
                        continue;
                    }
                };
                let Some(clip_name) = recording.allocators.clip_names.allocate() else {
                    log::error!("clip name allocator exhausted; dropping captured chunk");
                    continue;
                };
                let elapsed_seconds = gpu_chunk
                    .time
                    .signed_duration_since(recording.wall_clock_start_time)
                    .as_seconds_f64();
                let clip_start_time = recording.document_start_time + elapsed_seconds;
                let clip_id = recording.allocators.clip_ids.create();
                let descriptor = ClipDescriptor {
                    name: clip_name,
                    frequency: stream_descriptor.frequency,
                    sample_rate: stream_descriptor.sample_rate,
                    reference_time: clip_start_time,
                    chunk_size: stream_descriptor.chunk_size,
                    fft_size,
                    averaging_count,
                };
                recording
                    .stream_to_clip
                    .insert(gpu_chunk.stream_id, clip_id);
                self.document.clips.insert(
                    clip_id,
                    Arc::new(Clip {
                        descriptor: descriptor.clone(),
                        chunks: crate::chunked_deque::ChunkedDeque::new(),
                    }),
                );
                update_index.insert(clip_id, updates.len());
                updates.push(RecordingClipUpdate {
                    stream_id: gpu_chunk.stream_id,
                    clip_id,
                    descriptor,
                    chunks: Vec::new(),
                });
                clip_id
            };
            if let Some(clip) = self.document.clips.get_mut(&clip_id) {
                Arc::make_mut(clip)
                    .chunks
                    .push_back(gpu_chunk.chunk.clone());
            }
            if let Some(index) = update_index.get(&clip_id).copied() {
                updates[index].chunks.push(gpu_chunk.chunk);
            } else if let Some(descriptor) = self
                .document
                .clips
                .get(&clip_id)
                .map(|clip| clip.descriptor.clone())
            {
                update_index.insert(clip_id, updates.len());
                updates.push(RecordingClipUpdate {
                    stream_id: gpu_chunk.stream_id,
                    clip_id,
                    descriptor,
                    chunks: vec![gpu_chunk.chunk],
                });
            }
            self.active_clips.insert(clip_id);
        }

        if !updates.is_empty() {
            let _ = self.event_sender.send(RuntimeEvent::RecordingBatch {
                session: self.session,
                recording_id,
                updates,
            });
            self.needs_engine_sync = true;
        }
        self.active_clips = self.recording_clip_ids();
    }

    fn run_housekeeping(&mut self) {
        self.expire_recordings();
    }

    fn expire_recordings(&mut self) {
        let mut trims = Vec::new();
        if self.transport_loop && !self.recordings.is_empty() {
            let now = Utc::now();
            let sessions: Vec<_> = self
                .recordings
                .values()
                .map(|recording| {
                    let current_time = recording.document_start_time
                        + now
                            .signed_duration_since(recording.wall_clock_start_time)
                            .as_seconds_f64();
                    (
                        current_time - self.retain_seconds,
                        recording
                            .stream_to_clip
                            .values()
                            .copied()
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            for (retain_time, clip_ids) in sessions {
                for clip_id in clip_ids {
                    self.trim_active_clip(clip_id, retain_time, &mut trims);
                }
            }
        }
        for (clip_id, start_index) in trims {
            let _ = self.event_sender.send(RuntimeEvent::RecordingTrim {
                session: self.session,
                clip_id,
                start_index,
            });
            self.needs_engine_sync = true;
        }
    }

    fn trim_active_clip(
        &mut self,
        clip_id: ClipId,
        retain_time: f64,
        trims: &mut Vec<(ClipId, isize)>,
    ) {
        let Some(clip) = self.document.clips.get_mut(&clip_id) else {
            return;
        };
        let start = clip.chunks.start_index();
        let end = clip.chunks.end_index();
        let retain_index = clip.descriptor.index(retain_time);
        let retain_index = retain_index.clamp(start as f64, end as f64) as isize;
        if retain_index > start {
            let clip = Arc::make_mut(clip);
            clip.chunks.remove_front(retain_index);
            trims.push((clip_id, retain_index));
        }
    }
}

enum WorkWait {
    Messages(Vec<RuntimeCommand>),
    Housekeeping,
    Disconnected,
}

/// Wait for incoming work.
///
/// The time spent blocked here is the coordinator's idle time. Profiling
/// instrumentation can wrap this call and
/// [`RuntimeCoordinator::handle_work_batch`] to report the dispatch busy
/// fraction of real time without changing the loop structure.
fn wait_for_work(receiver: &Receiver<RuntimeCommand>) -> WorkWait {
    match receiver.recv_timeout(HOUSEKEEPING_INTERVAL) {
        Ok(first) => {
            let mut batch = Vec::with_capacity(8);
            batch.push(first);
            while batch.len() < MAX_WORK_BATCH {
                match receiver.try_recv() {
                    Ok(command) => batch.push(command),
                    Err(_) => break,
                }
            }
            WorkWait::Messages(batch)
        }
        Err(RecvTimeoutError::Timeout) => WorkWait::Housekeeping,
        Err(RecvTimeoutError::Disconnected) => WorkWait::Disconnected,
    }
}

// ---------------------------------------------------------------------------
// Runtime handle
// ---------------------------------------------------------------------------

/// Spawn the signal-processing coordinator thread.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_runtime(
    device: Device,
    queue: Queue,
    store: Option<SpectrogramStore>,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
    meter_readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
    error_slot: Arc<Mutex<Option<AnalysisError>>>,
) -> Result<RuntimeThread, AnalysisError> {
    let (command_sender, command_receiver) = mpsc::channel();
    let (event_sender, event_receiver) = mpsc::channel();
    let panic_message = Arc::new(Mutex::new(None));
    let panic_slot = Arc::clone(&panic_message);
    let error_slot_thread = Arc::clone(&error_slot);
    let handle = thread::Builder::new()
        .name("sdr-processing".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                let coordinator = RuntimeCoordinator::new(
                    device,
                    queue,
                    store,
                    epoch,
                    progress,
                    event_sender,
                    meter_readings,
                    Arc::clone(&error_slot_thread),
                );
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
        })
        .map_err(|error| AnalysisError::Unavailable {
            message: format!("could not start signal-processing thread: {error}"),
        })?;
    Ok(RuntimeThread {
        command_sender,
        event_receiver,
        handle: Some(handle),
        panic_message,
    })
}

pub(crate) struct RuntimeThread {
    pub command_sender: Sender<RuntimeCommand>,
    pub event_receiver: Receiver<RuntimeEvent>,
    handle: Option<JoinHandle<()>>,
    panic_message: Arc<Mutex<Option<String>>>,
}

impl RuntimeThread {
    /// A handle whose processing thread could not be started. Sends fail and
    /// no events arrive; the error slot reports the failure.
    pub(crate) fn disconnected() -> RuntimeThread {
        let (command_sender, command_receiver) = mpsc::channel();
        drop(command_receiver);
        let (event_sender, event_receiver) = mpsc::channel();
        drop(event_sender);
        RuntimeThread {
            command_sender,
            event_receiver,
            handle: None,
            panic_message: Arc::new(Mutex::new(None)),
        }
    }

    pub(crate) fn shutdown(&mut self) {
        let _ = self.command_sender.send(RuntimeCommand::Shutdown);
        if let Some(handle) = self.handle.take() {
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
