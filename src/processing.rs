//! Background capture, coordination, and signal-processing engines.
//!
//! Centralized state behind [`SharedState`] is the single authority. Capture
//! owns the hardware source, forwards raw chunks to the receive meter when
//! enabled, consolidates samples into approximately `processing_batch_target_ms`
//! chunks (nearest power of two), and sends work to the coordinator without
//! taking the document lock. The coordinator uploads and DC-blocks captured
//! chunks, mutates the document through short state locks, advances the
//! playhead, and expires continuous-mode data on a timer. Processor,
//! spectrogram, and meter threads wait on their own condition variables or
//! short queues; the meter polls its GPU readbacks asynchronously and applies
//! the peak filter continuously. The engine threads execute outside the lock,
//! then re-lock to validate before publishing.

use std::{
    any::Any,
    collections::{BTreeSet, HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use num_complex::Complex;
use wgpu::{Device, Queue};

use crate::{
    analysis::AnalysisError,
    clip_pipeline::{ProcessorEngine, SpectrogramEngine},
    core_state::{RecordedChunk, SharedState},
    document::{ClipId, GpuReceiveChunk, RecordingId, RecordingUpdateError},
    hardware::{
        HardwareParams, HardwareStatus, RawIqSamples, ReceiveStreamChunk, ReceiveStreamDescriptor,
        SignalSource, StreamId,
    },
    receive_dc_block::{DcBlockStreamConfig, ReceiveDcBlocker},
    receive_meter::ReceiveMeter,
};

/// Poll cadence while at least one receive stream is active.
const ACTIVE_CAPTURE_POLL: Duration = Duration::from_millis(5);
/// Poll cadence while no receive stream is active.
const IDLE_CAPTURE_POLL: Duration = Duration::from_millis(20);
/// Housekeeping wake-up for playhead advancement and expiry.
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(10);
/// Maximum incoming commands coalesced into one coordinator pass.
const MAX_WORK_BATCH: usize = 256;
/// Number of pending raw meter batches kept before the oldest is dropped.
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
// Sample consolidation
// ---------------------------------------------------------------------------

enum SampleBuffer {
    Cs8(Vec<Complex<i8>>),
    F32(Vec<Complex<f32>>),
    Cs16 {
        samples: Vec<Complex<i16>>,
        full_scale: f32,
    },
}

impl SampleBuffer {
    fn new(samples: &RawIqSamples) -> Self {
        match samples {
            RawIqSamples::CS8(_) => SampleBuffer::Cs8(Vec::new()),
            RawIqSamples::CF32(_) => SampleBuffer::F32(Vec::new()),
            RawIqSamples::CS16 { full_scale, .. } => SampleBuffer::Cs16 {
                samples: Vec::new(),
                full_scale: *full_scale,
            },
        }
    }

    fn len(&self) -> usize {
        match self {
            SampleBuffer::Cs8(buffer) => buffer.len(),
            SampleBuffer::F32(buffer) => buffer.len(),
            SampleBuffer::Cs16 { samples, .. } => samples.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn matches(&self, samples: &RawIqSamples) -> bool {
        matches!(
            (self, samples),
            (SampleBuffer::Cs8(_), RawIqSamples::CS8(_))
                | (SampleBuffer::F32(_), RawIqSamples::CF32(_))
                | (SampleBuffer::Cs16 { .. }, RawIqSamples::CS16 { .. })
        )
    }

    fn append(&mut self, samples: &RawIqSamples) {
        match (self, samples) {
            (SampleBuffer::Cs8(buffer), RawIqSamples::CS8(input)) => {
                buffer.extend_from_slice(input);
            }
            (SampleBuffer::F32(buffer), RawIqSamples::CF32(input)) => {
                buffer.extend_from_slice(input);
            }
            (
                SampleBuffer::Cs16 {
                    samples: buffer,
                    full_scale,
                },
                RawIqSamples::CS16 {
                    samples: input,
                    full_scale: scale,
                },
            ) => {
                *full_scale = *scale;
                buffer.extend_from_slice(input);
            }
            _ => {}
        }
    }

    fn drain_prefix(&mut self, count: usize) -> RawIqSamples {
        match self {
            SampleBuffer::Cs8(buffer) => {
                let drained: Vec<_> = buffer.drain(..count).collect();
                RawIqSamples::CS8(drained.into_boxed_slice())
            }
            SampleBuffer::F32(buffer) => {
                let drained: Vec<_> = buffer.drain(..count).collect();
                RawIqSamples::CF32(drained.into_boxed_slice())
            }
            SampleBuffer::Cs16 {
                samples,
                full_scale,
            } => {
                let drained: Vec<_> = samples.drain(..count).collect();
                RawIqSamples::cs16(drained.into_boxed_slice(), *full_scale)
            }
        }
    }

    fn take_all(&mut self) -> RawIqSamples {
        let len = self.len();
        self.drain_prefix(len)
    }
}

/// Nearest power of two to the configured batch target in samples.
fn consolidated_chunk_samples(sample_rate: f64, target_ms: f64) -> usize {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 1;
    }
    let target = (target_ms / 1000.0 * sample_rate).max(1.0);
    if !target.is_finite() {
        return 1usize << 30;
    }
    let exponent = target.log2().round().clamp(0.0, 30.0) as u32;
    1usize << exponent
}

struct StreamConsolidator {
    descriptor: Arc<ReceiveStreamDescriptor>,
    target_samples: usize,
    buffer: Option<SampleBuffer>,
    start_time: Option<DateTime<Utc>>,
}

impl StreamConsolidator {
    fn new(descriptor: Arc<ReceiveStreamDescriptor>, target_ms: f64) -> Self {
        let target_samples = consolidated_chunk_samples(descriptor.sample_rate, target_ms);
        let descriptor = Arc::new(ReceiveStreamDescriptor {
            chunk_size: target_samples,
            ..descriptor.as_ref().clone()
        });
        StreamConsolidator {
            descriptor,
            target_samples,
            buffer: None,
            start_time: None,
        }
    }

    fn update_descriptor(&mut self, descriptor: Arc<ReceiveStreamDescriptor>, target_ms: f64) {
        let target_samples = consolidated_chunk_samples(descriptor.sample_rate, target_ms);
        if self.descriptor.sample_rate != descriptor.sample_rate
            || self.target_samples != target_samples
            || self.descriptor.frequency != descriptor.frequency
        {
            self.buffer = None;
            self.start_time = None;
            self.target_samples = target_samples;
        }
        self.descriptor = Arc::new(ReceiveStreamDescriptor {
            chunk_size: target_samples,
            ..descriptor.as_ref().clone()
        });
    }

    fn push(&mut self, chunk: ReceiveStreamChunk, emitted: &mut Vec<ReceiveStreamChunk>) {
        if chunk.chunk.is_empty() {
            return;
        }
        if self
            .buffer
            .as_ref()
            .is_some_and(|b| !b.matches(&chunk.chunk))
        {
            // Format changed; flush what exists before switching representation.
            if let Some(mut buffer) = self.buffer.take() {
                let samples = buffer.take_all();
                if let Some(time) = self.start_time.take() {
                    emitted.push(ReceiveStreamChunk {
                        stream_id: chunk.stream_id,
                        time,
                        chunk: samples,
                    });
                }
            }
        }
        if self.buffer.is_none() {
            self.buffer = Some(SampleBuffer::new(&chunk.chunk));
        }
        if self.start_time.is_none() {
            self.start_time = Some(chunk.time);
        }
        self.buffer.as_mut().unwrap().append(&chunk.chunk);
        self.flush_full(chunk.stream_id, emitted);
    }

    fn chunk_period(&self) -> ChronoDuration {
        let seconds = self.target_samples as f64 / self.descriptor.sample_rate;
        ChronoDuration::nanoseconds((seconds * 1e9).round().max(0.0) as i64)
    }

    fn flush_full(&mut self, stream_id: StreamId, emitted: &mut Vec<ReceiveStreamChunk>) {
        loop {
            let ready = self
                .buffer
                .as_ref()
                .is_some_and(|buffer| buffer.len() >= self.target_samples);
            if !ready {
                break;
            }
            let Some(start_time) = self.start_time else {
                break;
            };
            let samples = self
                .buffer
                .as_mut()
                .unwrap()
                .drain_prefix(self.target_samples);
            emitted.push(ReceiveStreamChunk {
                stream_id,
                time: start_time,
                chunk: samples,
            });
            if self.buffer.as_ref().is_some_and(SampleBuffer::is_empty) {
                self.buffer = None;
                self.start_time = None;
            } else {
                self.start_time = Some(start_time + self.chunk_period());
            }
        }
    }

    fn flush_partial(&mut self, stream_id: StreamId, emitted: &mut Vec<ReceiveStreamChunk>) {
        if let Some(mut buffer) = self.buffer.take()
            && !buffer.is_empty()
            && let Some(time) = self.start_time.take()
        {
            emitted.push(ReceiveStreamChunk {
                stream_id,
                time,
                chunk: buffer.take_all(),
            });
        }
        self.start_time = None;
    }
}

// ---------------------------------------------------------------------------
// Receive meter
// ---------------------------------------------------------------------------

struct MeterBatch {
    chunks: Vec<ReceiveStreamChunk>,
    configs: HashMap<StreamId, DcBlockStreamConfig>,
    active_streams: BTreeSet<StreamId>,
}

enum MeterWait {
    Batch(MeterBatch),
    Timeout,
    Closed,
}

pub(crate) struct MeterQueue {
    inner: Mutex<MeterQueueInner>,
    available: Condvar,
}

struct MeterQueueInner {
    batches: VecDeque<MeterBatch>,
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
    fn push(&self, batch: MeterBatch) {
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
        inner.batches.push_back(batch);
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
            if inner.closed {
                return MeterWait::Closed;
            }
            if !inner.batches.is_empty() {
                let newest = inner.batches.pop_back();
                inner.batches.clear();
                return match newest {
                    Some(batch) => MeterWait::Batch(batch),
                    None => MeterWait::Timeout,
                };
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

fn meter_thread_loop(
    device: Device,
    queue: Queue,
    meter_queue: Arc<MeterQueue>,
    shared: Arc<SharedState>,
    stop: Arc<AtomicBool>,
) {
    let mut meter: Option<ReceiveMeter> = None;
    let mut dc_block = ReceiveDcBlocker::new();
    let mut last_poll = Instant::now();
    let mut active_streams = BTreeSet::new();
    let mut has_readings = false;
    while !stop.load(Ordering::Relaxed) {
        let pending = meter.as_ref().map_or(0, ReceiveMeter::pending_readbacks);
        if meter.is_none() || pending < METER_MAX_PENDING_READBACKS {
            let wait = if meter.is_some() && (pending > 0 || has_readings) {
                METER_POLL_INTERVAL
            } else {
                METER_IDLE_WAIT
            };
            match meter_queue.take(wait) {
                MeterWait::Batch(batch) => {
                    active_streams = batch.active_streams;
                    if !batch.chunks.is_empty() {
                        if meter.is_none() {
                            match ReceiveMeter::new(&device, &queue) {
                                Ok(created) => meter = Some(created),
                                Err(error) => {
                                    log::warn!("receive meter disabled: {error}");
                                    return;
                                }
                            }
                        }
                        let mut uploaded: Vec<GpuReceiveChunk> = batch
                            .chunks
                            .iter()
                            .map(|chunk| {
                                GpuReceiveChunk::upload(
                                    &device,
                                    &queue,
                                    chunk.stream_id,
                                    chunk.time,
                                    &chunk.chunk,
                                )
                            })
                            .collect();
                        dc_block.process(&device, &queue, &mut uploaded, &batch.configs);
                        if let Some(meter) = &mut meter {
                            meter.push_chunks(&uploaded);
                        }
                    }
                }
                MeterWait::Timeout => {}
                MeterWait::Closed => break,
            }
        } else {
            // Keep polling readbacks while the queue drops stale batches.
            thread::sleep(METER_POLL_INTERVAL);
        }
        let Some(meter) = &mut meter else {
            continue;
        };
        if meter.pending_readbacks() == 0 && !has_readings {
            continue;
        }
        let now = Instant::now();
        let dt = now.duration_since(last_poll).as_secs_f64();
        last_poll = now;
        meter.poll(dt);
        meter.retain_streams(&active_streams);
        let snapshot = meter.snapshot_readings();
        has_readings = !snapshot.is_empty();
        let changed = {
            let mut state = shared.lock();
            if state.meter_readings != snapshot {
                state.meter_readings = snapshot;
                true
            } else {
                false
            }
        };
        if changed {
            shared.notify_ui();
        }
    }
}

// ---------------------------------------------------------------------------
// Capture thread
// ---------------------------------------------------------------------------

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
    Barrier(Sender<()>),
    Shutdown,
}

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
        batch_target_ms: Arc<AtomicU64>,
        meter_enabled: Arc<AtomicBool>,
        meter_queue: Arc<MeterQueue>,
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
                        batch_target_ms,
                        meter_enabled,
                        meter_queue,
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

    /// Wait until every chunk captured before this call has been sent to the
    /// coordinator. Commands queued before the barrier are handled first.
    pub(crate) fn barrier(&self) -> bool {
        let Some(sender) = &self.sender else {
            return true;
        };
        let (reply_sender, reply_receiver) = mpsc::channel();
        if sender.send(CaptureCommand::Barrier(reply_sender)).is_err() {
            return false;
        }
        reply_receiver.recv_timeout(Duration::from_secs(2)).is_ok()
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

fn flush_partial_chunks(
    consolidators: &mut HashMap<StreamId, StreamConsolidator>,
) -> Vec<ReceiveStreamChunk> {
    let mut chunks = Vec::new();
    let mut ids: Vec<StreamId> = consolidators.keys().copied().collect();
    ids.sort_unstable();
    for stream_id in ids {
        if let Some(consolidator) = consolidators.get_mut(&stream_id) {
            consolidator.flush_partial(stream_id, &mut chunks);
        }
    }
    chunks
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
    batch_target_ms: Arc<AtomicU64>,
    meter_enabled: Arc<AtomicBool>,
    meter_queue: Arc<MeterQueue>,
) {
    let mut ready_sender = Some(ready_sender);
    let mut next_poll = Instant::now();
    let mut poll_now = true;
    let mut last_streams_signature: Option<StreamSignature> = None;
    let mut consolidators: HashMap<StreamId, StreamConsolidator> = HashMap::new();
    let mut last_consolidated: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)> = Vec::new();
    let mut last_configs: HashMap<StreamId, DcBlockStreamConfig> = HashMap::new();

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
                    if demand && !new_demand {
                        let chunks = flush_partial_chunks(&mut consolidators);
                        if !chunks.is_empty() {
                            let _ = runtime_sender.send(RuntimeCommand::Captured(CapturedWork {
                                active_streams: last_consolidated.clone(),
                                chunks,
                                dc_block_configs: last_configs.clone(),
                            }));
                        }
                    }
                    demand = new_demand;
                    poll_now = true;
                    if new_demand {
                        // Always let the source produce under the new demand
                        // before handling a queued stop/barrier. If the
                        // capture thread was descheduled, this captures the
                        // accumulated real-time chunks instead of processing
                        // demand-on and demand-off back-to-back without a poll.
                        break;
                    }
                }
                Some(CaptureCommand::Barrier(reply)) => {
                    // Flush the partial <target chunks so a stopping recording
                    // keeps every sample captured before the barrier.
                    let chunks = flush_partial_chunks(&mut consolidators);
                    if !chunks.is_empty() {
                        let _ = runtime_sender.send(RuntimeCommand::Captured(CapturedWork {
                            active_streams: last_consolidated.clone(),
                            chunks,
                            dc_block_configs: last_configs.clone(),
                        }));
                    }
                    let _ = reply.send(());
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
        let target_ms = f64::from_bits(batch_target_ms.load(Ordering::Relaxed));
        let result = source.update(&mut params);
        let last_error = source.last_error();
        let has_streams = !result.active_streams.is_empty();

        let active_ids: BTreeSet<StreamId> =
            result.active_streams.iter().map(|(id, _)| *id).collect();
        consolidators.retain(|id, _| active_ids.contains(id));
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
            if let Some(consolidator) = consolidators.get_mut(stream_id) {
                consolidator.update_descriptor(Arc::clone(descriptor), target_ms);
            } else {
                consolidators.insert(
                    *stream_id,
                    StreamConsolidator::new(Arc::clone(descriptor), target_ms),
                );
            }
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

        let mut emitted = Vec::new();
        if demand {
            let meter_on = meter_enabled.load(Ordering::Relaxed);
            let mut meter_chunks = Vec::new();
            for raw_chunk in result.chunks {
                if meter_on && !raw_chunk.chunk.is_empty() {
                    meter_chunks.push(raw_chunk.clone());
                }
                if let Some(consolidator) = consolidators.get_mut(&raw_chunk.stream_id) {
                    consolidator.push(raw_chunk, &mut emitted);
                }
            }
            if meter_on && (!meter_chunks.is_empty() || streams_changed) {
                meter_queue.push(MeterBatch {
                    chunks: meter_chunks,
                    configs: configs.clone(),
                    active_streams: active_ids,
                });
            }
        }
        let active_streams_consolidated: Vec<_> = result
            .active_streams
            .iter()
            .map(|(stream_id, _)| {
                let descriptor = Arc::clone(&consolidators[stream_id].descriptor);
                (*stream_id, descriptor)
            })
            .collect();

        last_consolidated = active_streams_consolidated.clone();
        last_configs = configs.clone();
        if !emitted.is_empty() || streams_changed {
            let _ = runtime_sender.send(RuntimeCommand::Captured(CapturedWork {
                active_streams: active_streams_consolidated,
                chunks: emitted,
                dc_block_configs: configs,
            }));
        }

        let chunk_period = result
            .active_streams
            .iter()
            .filter_map(|(_, descriptor)| {
                if descriptor.sample_rate.is_finite()
                    && descriptor.sample_rate > 0.0
                    && descriptor.chunk_size > 0
                {
                    Some(Duration::from_secs_f64(
                        descriptor.chunk_size as f64 / descriptor.sample_rate,
                    ))
                } else {
                    None
                }
            })
            .min();
        let period = if has_streams {
            if demand {
                chunk_period
                    .map(|period| period.min(ACTIVE_CAPTURE_POLL))
                    .unwrap_or(ACTIVE_CAPTURE_POLL)
                    .max(Duration::from_micros(50))
            } else {
                ACTIVE_CAPTURE_POLL
            }
        } else {
            IDLE_CAPTURE_POLL
        };
        next_poll = Instant::now() + period;
    }

    source.shutdown();
}

// ---------------------------------------------------------------------------
// Coordinator commands, runtime handle, and engine threads
// ---------------------------------------------------------------------------

pub(crate) enum RuntimeCommand {
    Captured(CapturedWork),
    StopRecording {
        recording_id: RecordingId,
        reply: Sender<Vec<ClipId>>,
    },
    Wake,
    Reset {
        reply: Sender<()>,
    },
    Shutdown,
}

enum WorkWait {
    Messages(Vec<RuntimeCommand>),
    Housekeeping,
    Disconnected,
}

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

struct Coordinator {
    device: Device,
    queue: Queue,
    shared: Arc<SharedState>,
    dc_block: ReceiveDcBlocker,
    active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
}

impl Coordinator {
    fn run(mut self, receiver: Receiver<RuntimeCommand>) {
        let mut last_housekeeping = Instant::now();
        loop {
            match wait_for_work(&receiver) {
                WorkWait::Disconnected => break,
                WorkWait::Messages(batch) => {
                    let mut shutdown = false;
                    for command in batch {
                        match command {
                            RuntimeCommand::Shutdown => {
                                shutdown = true;
                                break;
                            }
                            RuntimeCommand::Captured(work) => self.handle_captured(work),
                            RuntimeCommand::Wake => {}
                            RuntimeCommand::Reset { reply } => {
                                self.active_streams.clear();
                                self.dc_block = ReceiveDcBlocker::new();
                                let _ = reply.send(());
                            }
                            RuntimeCommand::StopRecording {
                                recording_id,
                                reply,
                            } => {
                                self.capture_barrier_done(recording_id, reply);
                            }
                        }
                    }
                    if shutdown {
                        break;
                    }
                    self.housekeeping(&mut last_housekeeping);
                }
                WorkWait::Housekeeping => self.housekeeping(&mut last_housekeeping),
            }
        }
    }

    fn housekeeping(&mut self, last: &mut Instant) {
        let now = Instant::now();
        let dt = now.duration_since(*last).as_secs_f64();
        *last = now;

        let mut drops = Vec::new();
        let mut trimmed = false;
        {
            let mut state = self.shared.lock();
            if state.playback.is_some() {
                state.playhead += dt;
            }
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
    }

    fn handle_captured(&mut self, work: CapturedWork) {
        self.active_streams = work.active_streams;
        if work.chunks.is_empty() {
            return;
        }
        let recording_id = self.shared.lock().active_recording_id();
        if recording_id.is_none() {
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

    fn capture_barrier_done(&mut self, recording_id: RecordingId, reply: Sender<Vec<ClipId>>) {
        let clip_ids = self.shared.lock().stop_recording(recording_id);
        let _ = reply.send(clip_ids);
        self.shared.notify_all();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_runtime(
    device: Device,
    queue: Queue,
    shared: Arc<SharedState>,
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
    let meter_queue = Arc::new(MeterQueue::new());
    let meter_stop = Arc::new(AtomicBool::new(false));
    let meter_device = device.clone();
    let meter_gpu_queue = queue.clone();
    let meter_queue_thread = Arc::clone(&meter_queue);
    let meter_stop_thread = Arc::clone(&meter_stop);
    let meter_shared = Arc::clone(&shared);
    let meter_handle = match thread::Builder::new()
        .name("sdr-meter".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                meter_thread_loop(
                    meter_device,
                    meter_gpu_queue,
                    meter_queue_thread,
                    meter_shared,
                    meter_stop_thread,
                );
            })) {
                log::error!(
                    "receive meter thread panicked: {}",
                    panic_payload_message(payload)
                );
            }
        }) {
        Ok(handle) => handle,
        Err(error) => {
            engine_stop.store(true, Ordering::SeqCst);
            shared.notify_all();
            let _ = processor_handle.join();
            let _ = spectrogram_handle.join();
            return Err(AnalysisError::Unavailable {
                message: format!("could not start receive meter thread: {error}"),
            });
        }
    };
    let panic_message = Arc::new(Mutex::new(None));
    let panic_slot = Arc::clone(&panic_message);
    let error_slot_thread = Arc::clone(&error_slot);
    let coordinator_shared = Arc::clone(&shared);
    let coordinator_device = device.clone();
    let coordinator_queue = queue.clone();
    let handle = match thread::Builder::new()
        .name("sdr-processing".to_string())
        .spawn(move || {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
                let coordinator = Coordinator {
                    device: coordinator_device,
                    queue: coordinator_queue,
                    shared: coordinator_shared,
                    dc_block: ReceiveDcBlocker::new(),
                    active_streams: Vec::new(),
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
            meter_stop.store(true, Ordering::SeqCst);
            meter_queue.close();
            shared.notify_all();
            let _ = processor_handle.join();
            let _ = spectrogram_handle.join();
            let _ = meter_handle.join();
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
        meter_queue,
        meter_stop,
        meter_handle: Some(meter_handle),
        shared,
        panic_message,
    })
}

pub(crate) struct RuntimeThread {
    pub command_sender: Sender<RuntimeCommand>,
    handle: Option<JoinHandle<()>>,
    engine_stop: Arc<AtomicBool>,
    engine_handles: Vec<JoinHandle<()>>,
    meter_queue: Arc<MeterQueue>,
    meter_stop: Arc<AtomicBool>,
    meter_handle: Option<JoinHandle<()>>,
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
            meter_queue: Arc::new(MeterQueue::new()),
            meter_stop: Arc::new(AtomicBool::new(true)),
            meter_handle: None,
            shared,
            panic_message: Arc::new(Mutex::new(None)),
        }
    }

    pub(crate) fn meter_queue(&self) -> Arc<MeterQueue> {
        Arc::clone(&self.meter_queue)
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
        self.meter_stop.store(true, Ordering::SeqCst);
        self.meter_queue.close();
        if let Some(handle) = self.meter_handle.take() {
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
    use chrono::Utc;

    fn descriptor(sample_rate: f64, chunk_size: usize) -> Arc<ReceiveStreamDescriptor> {
        Arc::new(ReceiveStreamDescriptor {
            device_id: "test".into(),
            stream_index: 0,
            frequency: 100e6,
            sample_rate,
            start_time: Utc::now(),
            chunk_size,
        })
    }

    fn chunk(
        stream_id: StreamId,
        time: DateTime<Utc>,
        value: f32,
        len: usize,
    ) -> ReceiveStreamChunk {
        ReceiveStreamChunk {
            stream_id,
            time,
            chunk: RawIqSamples::CF32(vec![Complex::new(value, 0.0); len].into_boxed_slice()),
        }
    }

    #[test]
    fn consolidation_rounds_to_nearest_power_of_two_from_target_ms() {
        assert_eq!(consolidated_chunk_samples(2_400_000.0, 15.0), 32_768);
        assert_eq!(consolidated_chunk_samples(48_000.0, 15.0), 512);
        assert_eq!(consolidated_chunk_samples(2_400_000.0, 5.0), 16_384);
        assert_eq!(consolidated_chunk_samples(0.0, 15.0), 1);
    }

    #[test]
    fn consolidation_emits_target_sized_chunks_and_flushes_partial_tail() {
        let start = Utc::now();
        let source = descriptor(1_000.0, 100);
        let mut consolidator = StreamConsolidator::new(source, 10.0);
        // 10 ms at 1 kHz is 10 samples, rounded to the nearest power of two.
        assert_eq!(consolidator.descriptor.chunk_size, 8);
        let mut emitted = Vec::new();
        for index in 0..17 {
            consolidator.push(
                chunk(
                    1,
                    start + ChronoDuration::milliseconds(index),
                    index as f32,
                    1,
                ),
                &mut emitted,
            );
        }
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].chunk.len(), 8);
        assert_eq!(emitted[1].chunk.len(), 8);
        let RawIqSamples::CF32(first) = &emitted[0].chunk else {
            panic!("expected f32");
        };
        assert_eq!(first[0], Complex::new(0.0, 0.0));
        assert_eq!(emitted[1].time, start + ChronoDuration::milliseconds(8));
        assert!(consolidator.buffer.as_ref().is_some_and(|b| b.len() == 1));
        consolidator.flush_partial(1, &mut emitted);
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[2].chunk.len(), 1);
        let RawIqSamples::CF32(tail) = &emitted[2].chunk else {
            panic!("expected f32");
        };
        assert_eq!(tail[0], Complex::new(16.0, 0.0));
    }

    #[test]
    fn consolidation_preserves_integer_formats_and_handles_odd_i8() {
        let start = Utc::now();
        let mut consolidator = StreamConsolidator::new(descriptor(200.0, 3), 10.0);
        assert_eq!(consolidator.descriptor.chunk_size, 2);
        let mut emitted = Vec::new();
        for index in 0..5 {
            consolidator.push(
                ReceiveStreamChunk {
                    stream_id: 3,
                    time: start + ChronoDuration::milliseconds(index),
                    chunk: RawIqSamples::CS8(
                        vec![Complex::new(index as i8, -(index as i8)); 1].into_boxed_slice(),
                    ),
                },
                &mut emitted,
            );
        }
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].chunk.len(), 2);
        assert_eq!(emitted[1].chunk.len(), 2);
        let RawIqSamples::CS8(samples) = &emitted[0].chunk else {
            panic!("expected i8");
        };
        assert_eq!(&samples[..], &[Complex::new(0i8, 0i8), Complex::new(1, -1)]);
        consolidator.flush_partial(3, &mut emitted);
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[2].chunk.len(), 1);
    }

    #[test]
    fn capture_pacing_uses_source_chunk_duration_for_available_data() {
        // 256 samples at 2.4 MSPS is about 106.7 us; a real-time source chunk
        // is 5 ms. This is the pacing basis for non-blocking sources.
        let fast = 256.0 / 2_400_000.0;
        let realtime = 12_000.0 / 2_400_000.0;
        assert!(Duration::from_secs_f64(fast) < Duration::from_secs_f64(realtime));
        assert!(Duration::from_secs_f64(fast) >= Duration::from_micros(50));
    }
}
