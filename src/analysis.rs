//! Frontend-side handle to the background signal-processing runtime.
//!
//! The [`Analysis`] value owned by the core keeps processor histories and
//! authored processor lifecycle on the core thread while the capture,
//! coordinator, processor-engine, spectrogram-engine, and meter threads in
//! `processing` do all capture and signal processing. The handle
//! forwards document snapshots, hardware settings, recording sessions, and
//! transport timing to that runtime and drains its recording events.

use crate::{
    document::{ClipId, Document, DocumentAllocators, ProcessorId, RecordingId},
    hardware::{HardwareParams, HardwareStatus, SignalSource, StreamId},
    id_factory::{ClipNameAllocator, IdFactory},
    processor::{Processor, ProcessorGroup, ProcessorHistory, ProcessorParameters},
    receive_meter::MeterReading,
    spectrogram_config::SpectrogramTargets,
    spectrogram_pipeline::SpectrogramStore,
};
use chrono::{DateTime, Utc};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};
use wgpu::{Device, Queue};

use crate::processing::{
    CaptureHandle, RuntimeCommand, RuntimeEvent, RuntimeThread, spawn_runtime,
};

pub type ProcessorInstanceId = usize;

/// Shared processing epoch used to stop stale work as soon as the document
/// changes in a way that invalidates processed history.
#[derive(Clone, Debug, Default)]
pub(crate) struct ProcessingEpoch {
    value: Arc<AtomicU64>,
}

impl ProcessingEpoch {
    pub(crate) fn current(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }

    pub(crate) fn bump(&self) -> u64 {
        self.value.fetch_add(1, Ordering::AcqRel) + 1
    }
}

/// Why the analysis worker is no longer accepting work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalysisError {
    /// GPU initialization failed before a worker could run, so analysis is
    /// unavailable for this core. This is reported instead of exiting or
    /// starting a worker that would immediately fail.
    Unavailable { message: String },
    /// The worker panicked. `message` is the panic payload, so the original
    /// fault is reported instead of a later `SendError`.
    WorkerPanicked { message: String },
    /// The worker stopped without reporting a panic.
    WorkerDisconnected,
}

impl std::fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnalysisError::Unavailable { message } => {
                write!(f, "analysis unavailable: {message}")
            }
            AnalysisError::WorkerPanicked { message } => {
                write!(f, "analysis worker panicked: {message}")
            }
            AnalysisError::WorkerDisconnected => {
                write!(f, "analysis worker stopped unexpectedly")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

/// Progress reported by the processing worker after it has caught up with a
/// document snapshot and finished its queued GPU work.
#[derive(Clone, Debug, Default)]
pub(crate) struct WorkerProgress {
    pub(crate) generation: u64,
    pub(crate) positions: BTreeMap<ProcessorInstanceId, BTreeMap<ClipId, isize>>,
}

/// Document metadata the processing runtime needs for recording clips and
/// spectrogram creation. Updated by the document owner before each sync.
#[derive(Clone, Debug)]
pub(crate) struct DocumentContext {
    pub spectrogram_targets: SpectrogramTargets,
    pub allocators: DocumentAllocators,
    pub max_storage_buffer_binding_size: u64,
}

impl Default for DocumentContext {
    fn default() -> Self {
        DocumentContext {
            spectrogram_targets: SpectrogramTargets::default(),
            allocators: DocumentAllocators {
                clip_ids: IdFactory::default(),
                clip_names: ClipNameAllocator::default(),
            },
            max_storage_buffer_binding_size: wgpu::Limits::default()
                .max_storage_buffer_binding_size,
        }
    }
}

fn empty_hardware_status() -> HardwareStatus {
    HardwareStatus {
        revision: 0,
        params: HardwareParams::default(),
        active_streams: Vec::new(),
        last_error: None,
    }
}

pub struct Analysis {
    device: Device,
    queue: Queue,
    instance_id_factory: IdFactory,
    processors: BTreeMap<ProcessorId, MainThreadProcessorState>,
    processor_group: ProcessorGroup,
    runtime: RuntimeThread,
    capture: Option<CaptureHandle>,
    hardware_status: Arc<Mutex<HardwareStatus>>,
    meter_readings: Arc<Mutex<BTreeMap<StreamId, MeterReading>>>,
    meter_enabled: bool,
    recording_active: bool,
    runtime_session: u64,
    runtime_error: Arc<Mutex<Option<AnalysisError>>>,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
    prev_document: Document,
    prev_active_clips: BTreeSet<ClipId>,
    forwarded_generation: Option<u64>,
    forwarded_epoch: u64,
    forwarded_target_ms: Option<f64>,
    spectrogram_store: Option<SpectrogramStore>,
    last_transport: Option<(bool, u64)>,
    shutdown: bool,
}

impl Analysis {
    pub fn new(device: Device, queue: Queue) -> Analysis {
        Analysis::new_with_store(device, queue, None)
    }

    /// Construct the background signal-processing runtime, with an independent
    /// spectrogram engine publishing into `spectrogram_store` when provided.
    pub fn new_with_store(
        device: Device,
        queue: Queue,
        spectrogram_store: Option<SpectrogramStore>,
    ) -> Analysis {
        let epoch = ProcessingEpoch::default();
        let progress = Arc::new(Mutex::new(WorkerProgress::default()));
        let meter_readings = Arc::new(Mutex::new(BTreeMap::new()));
        let hardware_status = Arc::new(Mutex::new(empty_hardware_status()));
        let runtime_error = Arc::new(Mutex::new(None));
        let runtime = match spawn_runtime(
            device.clone(),
            queue.clone(),
            spectrogram_store.clone(),
            epoch.clone(),
            Arc::clone(&progress),
            Arc::clone(&meter_readings),
            Arc::clone(&runtime_error),
        ) {
            Ok(runtime) => runtime,
            Err(error) => {
                if let Ok(mut slot) = runtime_error.lock() {
                    *slot = Some(error);
                }
                // A failed thread spawn leaves a disconnected runtime handle;
                // the error slot reports the structured failure.
                RuntimeThread::disconnected()
            }
        };
        Analysis {
            device,
            queue,
            instance_id_factory: IdFactory::default(),
            processors: BTreeMap::new(),
            processor_group: crate::processor::new_processor_group(),
            runtime,
            capture: None,
            hardware_status,
            meter_readings,
            meter_enabled: false,
            recording_active: false,
            runtime_session: 1,
            runtime_error,
            epoch,
            progress,
            prev_document: Document::new(),
            prev_active_clips: BTreeSet::new(),
            forwarded_generation: None,
            forwarded_epoch: 0,
            forwarded_target_ms: None,
            spectrogram_store,
            last_transport: None,
            shutdown: false,
        }
    }

    /// Hand the signal source to the background capture thread.
    pub(crate) fn attach_source(
        &mut self,
        source: Box<dyn SignalSource>,
        params: HardwareParams,
        revision: u64,
    ) -> Result<(), AnalysisError> {
        if self.capture.is_some() {
            return Ok(());
        }
        let demand = self.meter_enabled || self.recording_active;
        let capture = CaptureHandle::spawn(
            source,
            params,
            revision,
            demand,
            self.runtime.command_sender.clone(),
            Arc::clone(&self.hardware_status),
            Arc::clone(&self.runtime_error),
        )?;
        self.capture = Some(capture);
        Ok(())
    }

    /// Whether a background capture thread owns a signal source.
    pub(crate) fn has_source(&self) -> bool {
        self.capture.is_some()
    }

    /// Forward new hardware configuration to the capture thread.
    pub(crate) fn set_hardware_params(&mut self, revision: u64, params: HardwareParams) {
        if let Some(capture) = &self.capture {
            capture.set_params(revision, params);
        }
    }

    /// Latest hardware state published by the capture thread.
    pub(crate) fn hardware_status(&self) -> HardwareStatus {
        self.hardware_status
            .lock()
            .map(|status| status.clone())
            .unwrap_or_else(|_| empty_hardware_status())
    }

    /// Enable the GPU receive meter in the processing runtime.
    pub(crate) fn enable_receive_meter(&mut self) {
        if self.meter_enabled {
            return;
        }
        self.meter_enabled = true;
        let _ = self
            .runtime
            .command_sender
            .send(RuntimeCommand::EnableMeter);
        self.update_capture_demand();
    }

    fn update_capture_demand(&self) {
        if let Some(capture) = &self.capture {
            capture.set_demand(self.meter_enabled || self.recording_active);
        }
    }

    /// Latest filtered receive-meter reading for one stream.
    pub(crate) fn meter_reading(&self, stream_id: StreamId) -> Option<MeterReading> {
        self.meter_readings
            .lock()
            .ok()
            .and_then(|readings| readings.get(&stream_id).copied())
    }

    /// Tell the processing runtime that a recording session started (or
    /// resumed) so captured chunks are appended to its clip mirror.
    pub(crate) fn start_recording(
        &mut self,
        recording_id: RecordingId,
        wall_clock_start_time: DateTime<Utc>,
        document_start_time: f64,
        stream_to_clip: BTreeMap<StreamId, ClipId>,
        context: DocumentContext,
    ) {
        self.recording_active = true;
        let _ = self
            .runtime
            .command_sender
            .send(RuntimeCommand::StartRecording {
                session: self.runtime_session,
                recording_id,
                wall_clock_start_time,
                document_start_time,
                stream_to_clip,
                context,
            });
        self.update_capture_demand();
    }

    /// Stop accepting captured chunks for `recording_id` and wait until all
    /// work queued before the stop has been committed and published as events.
    pub(crate) fn stop_recording(
        &mut self,
        recording_id: RecordingId,
    ) -> Result<(), AnalysisError> {
        self.recording_active = false;
        self.update_capture_demand();
        let (sender, receiver) = mpsc::channel();
        self.runtime
            .command_sender
            .send(RuntimeCommand::StopRecording {
                session: self.runtime_session,
                recording_id,
                reply: sender,
            })
            .map_err(|_| self.runtime_failure())?;
        receiver.recv().map_err(|_| self.runtime_failure())
    }

    pub(crate) fn set_transport(&mut self, loop_active: bool, retain_seconds: f64) {
        let key = (loop_active, retain_seconds.to_bits());
        if self.last_transport == Some(key) {
            return;
        }
        self.last_transport = Some(key);
        let _ = self
            .runtime
            .command_sender
            .send(RuntimeCommand::SetTransport {
                session: self.runtime_session,
                loop_active,
                retain_seconds,
            });
    }

    pub(crate) fn drain_events(&mut self) -> Vec<RuntimeEvent> {
        self.runtime.event_receiver.try_iter().collect()
    }

    pub(crate) fn current_session(&self) -> u64 {
        self.runtime_session
    }

    pub fn processed_through(
        &self,
        processor_id: Option<ProcessorId>,
        ends: &BTreeMap<ClipId, isize>,
        target_generation: u64,
    ) -> bool {
        let Ok(progress) = self.progress.lock() else {
            return false;
        };
        if progress.generation < target_generation {
            return false;
        }
        let instance_ids: Vec<ProcessorInstanceId> = match processor_id {
            Some(processor_id) => match self.processors.get(&processor_id) {
                Some(state) => vec![state.instance_id],
                None => return false,
            },
            None => self
                .processors
                .values()
                .map(|state| state.instance_id)
                .collect(),
        };
        instance_ids.iter().all(|instance_id| {
            let Some(positions) = progress.positions.get(instance_id) else {
                return false;
            };
            positions_cover(positions, ends)
        })
    }

    pub fn reset(&mut self) {
        self.epoch.bump();
        self.runtime_session = self.runtime_session.wrapping_add(1).max(1);
        self.processors.clear();
        self.instance_id_factory = IdFactory::default();
        self.prev_document = Document::new();
        self.prev_active_clips.clear();
        self.forwarded_generation = None;
        self.forwarded_epoch = 0;
        self.forwarded_target_ms = None;
        self.recording_active = false;
        self.last_transport = None;
        self.update_capture_demand();
        if let Ok(mut progress) = self.progress.lock() {
            *progress = WorkerProgress::default();
        }
        if let Some(store) = &self.spectrogram_store {
            store.clear();
        }
        let (sender, receiver) = mpsc::channel();
        if self
            .runtime
            .command_sender
            .send(RuntimeCommand::Reset {
                session: self.runtime_session,
                reply: sender,
            })
            .is_ok()
        {
            let _ = receiver.recv();
        }
        while self.runtime.event_receiver.try_recv().is_ok() {}
    }

    pub fn shutdown_worker(&mut self) {
        self.shutdown_runtime();
    }

    pub(crate) fn shutdown_runtime(&mut self) {
        if self.shutdown {
            return;
        }
        self.shutdown = true;
        if let Some(capture) = &mut self.capture {
            capture.shutdown();
        }
        self.capture = None;
        self.runtime.shutdown();
    }

    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        self.device.limits().max_storage_buffer_binding_size
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    pub fn invalidate(&self, reason: &str) {
        let epoch = self.epoch.bump();
        log::debug!("processing invalidated at epoch {epoch}: {reason}");
    }

    fn runtime_error(&self) -> Option<AnalysisError> {
        self.runtime_error.lock().ok().and_then(|slot| slot.clone())
    }

    fn runtime_failure(&self) -> AnalysisError {
        if let Some(error) = self.runtime_error() {
            return error;
        }
        if let Some(capture) = &self.capture
            && let Some(message) = capture.panic_message()
        {
            return AnalysisError::WorkerPanicked { message };
        }
        if let Some(message) = self.runtime.panic_message() {
            return AnalysisError::WorkerPanicked { message };
        }
        AnalysisError::WorkerDisconnected
    }

    pub fn process(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        if let Some(error) = self.runtime_error() {
            return Err(error);
        }

        let target_ms = crate::batch::processing_batch_target_ms();
        let same = self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.forwarded_target_ms == Some(target_ms)
            && self.prev_document.processors == document.processors
            && self
                .prev_document
                .clips_are_identical_ignoring_active(document, active_clips)
            && &self.prev_active_clips == active_clips;
        if same {
            for processor_state in self.processors.values_mut() {
                processor_state.history.update();
            }
            return Ok(());
        }

        if document_invalidates_processing(&self.prev_document, document) {
            self.invalidate("document change");
        }

        let processor_parameters = &document.processors;

        let mut removed_processors = vec![];
        self.processors.retain(|&processor_id, processor_state| {
            let keep = processor_parameters
                .get(&processor_id)
                .is_some_and(|p| p.enabled);
            if !keep {
                removed_processors.push(processor_state.instance_id);
            }
            keep
        });

        let processor_group = self.processor_group;

        let mut new_processors = vec![];
        for (processor_id, processor_parameters) in processor_parameters.iter() {
            if !processor_parameters.enabled {
                continue;
            }
            if !self.processors.contains_key(processor_id) {
                let (processor, history) = processor_parameters
                    .specific_parameters
                    .create_instance(&self.device, &self.queue, processor_group);
                let instance_id = self.instance_id_factory.create();
                self.processors.insert(
                    *processor_id,
                    MainThreadProcessorState {
                        instance_id,
                        last_parameters: processor_parameters.clone(),
                        history,
                    },
                );
                new_processors.push(NewProcessor {
                    instance_id,
                    associated_clip: processor_parameters.associated_clip,
                    center_frequency: processor_parameters
                        .specific_parameters
                        .band_center_bandwidth()
                        .0,
                    start_time: processor_parameters.start_time,
                    end_time: processor_parameters.end_time,
                    processor,
                });
            }
        }

        for (processor_id, processor_state) in self.processors.iter_mut() {
            let parameters = processor_parameters.get(processor_id).unwrap();
            if parameters_require_recreation(&processor_state.last_parameters, parameters) {
                removed_processors.push(processor_state.instance_id);
                let instance_id = self.instance_id_factory.create();
                let (processor, history) = parameters.specific_parameters.create_instance(
                    &self.device,
                    &self.queue,
                    processor_group,
                );
                *processor_state = MainThreadProcessorState {
                    instance_id,
                    last_parameters: parameters.clone(),
                    history,
                };
                new_processors.push(NewProcessor {
                    instance_id,
                    associated_clip: parameters.associated_clip,
                    center_frequency: parameters.specific_parameters.band_center_bandwidth().0,
                    start_time: parameters.start_time,
                    end_time: parameters.end_time,
                    processor,
                });
            } else {
                processor_state.last_parameters = parameters.clone();
            }
        }

        for processor_state in self.processors.values_mut() {
            processor_state.history.update();
        }

        let epoch = self.epoch.current();
        self.runtime
            .command_sender
            .send(RuntimeCommand::SyncDocument {
                session: self.runtime_session,
                document: document.clone(),
                removed_processors,
                new_processors,
                generation,
                target_ms,
            })
            .map_err(|_| self.runtime_failure())?;
        self.prev_document = document.clone();
        self.prev_active_clips = active_clips.clone();
        self.forwarded_generation = Some(generation);
        self.forwarded_epoch = epoch;
        self.forwarded_target_ms = Some(target_ms);
        Ok(())
    }

    pub fn process_expiry(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        _retain_time: f64,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        if let Some(error) = self.runtime_error() {
            return Err(error);
        }
        let target_ms = crate::batch::processing_batch_target_ms();
        let unchanged = self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.forwarded_target_ms == Some(target_ms)
            && self.prev_document.processors == document.processors
            && self.prev_document.clips_are_identical(document);
        if unchanged {
            return Ok(());
        }
        if document_invalidates_processing(&self.prev_document, document) {
            self.invalidate("document expiry");
        }
        for processor_state in self.processors.values_mut() {
            processor_state.history.update();
        }
        let epoch = self.epoch.current();
        self.runtime
            .command_sender
            .send(RuntimeCommand::SyncDocument {
                session: self.runtime_session,
                document: document.clone(),
                removed_processors: Vec::new(),
                new_processors: Vec::new(),
                generation,
                target_ms,
            })
            .map_err(|_| self.runtime_failure())?;
        self.prev_document = document.clone();
        self.prev_active_clips = active_clips.clone();
        self.forwarded_generation = Some(generation);
        self.forwarded_epoch = epoch;
        self.forwarded_target_ms = Some(target_ms);
        Ok(())
    }

    pub fn get_processor_instance_and_history_mut(
        &mut self,
        processor_id: ProcessorId,
    ) -> Option<(ProcessorInstanceId, &mut Box<dyn ProcessorHistory>)> {
        self.processors
            .get_mut(&processor_id)
            .map(|p| (p.instance_id, &mut p.history))
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        self.shutdown_runtime();
    }
}

pub struct MainThreadProcessorState {
    instance_id: ProcessorInstanceId,
    last_parameters: ProcessorParameters,
    history: Box<dyn ProcessorHistory>,
}

pub(crate) struct NewProcessor {
    pub(crate) instance_id: ProcessorInstanceId,
    pub(crate) associated_clip: Option<ClipId>,
    pub(crate) center_frequency: f64,
    pub(crate) start_time: Option<f64>,
    pub(crate) end_time: Option<f64>,
    pub(crate) processor: Box<dyn Processor>,
}

fn parameters_require_recreation(
    last: &ProcessorParameters,
    current: &ProcessorParameters,
) -> bool {
    current.specific_parameters != last.specific_parameters
        || current.associated_clip != last.associated_clip
        || current.start_time != last.start_time
        || current.end_time != last.end_time
}

/// Descriptor fields that change how retained samples map to the timeline and
/// therefore invalidate per-clip processor state.
fn processor_descriptor_changed(
    prev: &crate::document::ClipDescriptor,
    current: &crate::document::ClipDescriptor,
) -> bool {
    prev.frequency != current.frequency
        || prev.sample_rate != current.sample_rate
        || prev.reference_time != current.reference_time
        || prev.chunk_size != current.chunk_size
}

/// Descriptor fields that change the spectrogram transform or its time mapping.
/// A move or rename leaves these unchanged.
fn spectrogram_descriptor_changed(
    prev: &crate::document::ClipDescriptor,
    current: &crate::document::ClipDescriptor,
) -> bool {
    prev.sample_rate != current.sample_rate
        || prev.chunk_size != current.chunk_size
        || prev.fft_size != current.fft_size
        || prev.averaging_count != current.averaging_count
}

fn document_invalidates_processing(prev: &Document, current: &Document) -> bool {
    if processors_invalidate_processing(&prev.processors, &current.processors) {
        return true;
    }
    if prev.removed_clips(current).next().is_some() || prev.added_clips(current).next().is_some() {
        return true;
    }
    prev.modified_clips(current)
        .any(|(_clip_id, prev_clip, current_clip)| {
            processor_descriptor_changed(&prev_clip.descriptor, &current_clip.descriptor)
                || clip_chunks_discontinuous(prev_clip, current_clip)
        })
}

fn clip_chunks_discontinuous(
    prev_clip: &crate::document::Clip,
    current_clip: &crate::document::Clip,
) -> bool {
    let prev_chunks = &prev_clip.chunks;
    let current_chunks = &current_clip.chunks;
    if current_chunks.end_index() < prev_chunks.end_index()
        || current_chunks.start_index() < prev_chunks.start_index()
    {
        return true;
    }
    if current_chunks.start_index() == prev_chunks.start_index() {
        return current_chunks.end_index() == prev_chunks.end_index()
            && !current_chunks.is_continuation_of(prev_chunks);
    }
    // The front moved forward: this is an expiry trim when the retained
    // overlap still matches the previous chunks.
    if current_chunks.start_index() >= prev_chunks.end_index() {
        return true;
    }
    let overlap_start = current_chunks.start_index();
    let overlap_end = prev_chunks.end_index().min(current_chunks.end_index());
    !prev_chunks
        .range(overlap_start..overlap_end)
        .eq(current_chunks.range(overlap_start..overlap_end))
}

/// Clips whose derived state (processor streams or spectrogram) must restart.
/// Unchanged clips and clips that only gained newly captured chunks keep their
/// state; removed clips are ignored because their state is dropped separately.
fn clips_requiring_reset(
    prev: &Document,
    current: &Document,
    descriptor_changed: impl Fn(
        &crate::document::ClipDescriptor,
        &crate::document::ClipDescriptor,
    ) -> bool,
) -> BTreeSet<ClipId> {
    let mut changed = BTreeSet::new();
    for (clip_id, prev_clip) in &prev.clips {
        let Some(current_clip) = current.clips.get(clip_id) else {
            continue;
        };
        if Arc::ptr_eq(prev_clip, current_clip) {
            continue;
        }
        if descriptor_changed(&prev_clip.descriptor, &current_clip.descriptor)
            || clip_chunks_discontinuous(prev_clip, current_clip)
        {
            changed.insert(*clip_id);
        }
    }
    changed
}

/// Clips whose per-clip processor streams must restart.
pub(crate) fn clips_requiring_processor_reset(
    prev: &Document,
    current: &Document,
) -> BTreeSet<ClipId> {
    clips_requiring_reset(prev, current, processor_descriptor_changed)
}

/// Clips whose spectrogram must rebuild from retained chunks. Moving or
/// renaming a clip does not change its samples, so it is excluded.
pub(crate) fn clips_requiring_spectrogram_rebuild(
    prev: &Document,
    current: &Document,
) -> BTreeSet<ClipId> {
    clips_requiring_reset(prev, current, spectrogram_descriptor_changed)
}

fn processors_invalidate_processing(
    prev: &BTreeMap<ProcessorId, ProcessorParameters>,
    current: &BTreeMap<ProcessorId, ProcessorParameters>,
) -> bool {
    if prev.len() != current.len() {
        return true;
    }
    prev.iter()
        .any(|(processor_id, prev)| match current.get(processor_id) {
            None => true,
            Some(current) => {
                prev.enabled != current.enabled
                    || prev.associated_clip != current.associated_clip
                    || prev.start_time != current.start_time
                    || prev.end_time != current.end_time
                    || prev.specific_parameters != current.specific_parameters
            }
        })
}

fn positions_cover(positions: &BTreeMap<ClipId, isize>, ends: &BTreeMap<ClipId, isize>) -> bool {
    ends.iter().all(|(clip_id, end)| {
        positions
            .get(clip_id)
            .is_some_and(|position| position >= end)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::{Chunk, Clip, ClipDescriptor},
        hardware::RawIqSamples,
    };
    use num_complex::Complex;
    use std::time::{Duration, Instant};

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr analysis test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn test_document(device: &wgpu::Device, queue: &wgpu::Queue) -> Document {
        let descriptor = ClipDescriptor {
            name: "Clip".into(),
            frequency: 100e6,
            sample_rate: 20_000.0,
            reference_time: 0.0,
            chunk_size: 256,
            fft_size: 128,
            averaging_count: 2,
        };
        let mut chunks = ChunkedDeque::new();
        for chunk_index in 0..4 {
            let samples = (0..descriptor.chunk_size)
                .map(|index| {
                    let n = chunk_index * descriptor.chunk_size + index;
                    Complex::new(n as f32 * 0.01, 0.0)
                })
                .collect::<Vec<_>>();
            chunks.push_back(Chunk::upload(
                device,
                queue,
                &RawIqSamples::CF32(samples.into_boxed_slice()),
            ));
        }
        let mut document = Document::new();
        document
            .clips
            .insert(1, Arc::new(Clip { descriptor, chunks }));
        document
    }

    fn wait_for(condition: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if condition() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        condition()
    }

    #[test]
    fn worker_publishes_spectrogram_views_and_clears_on_reset() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping analysis worker test");
            return;
        };
        let store = SpectrogramStore::new();
        let mut analysis =
            Analysis::new_with_store(device.clone(), queue.clone(), Some(store.clone()));
        let document = test_document(&device, &queue);
        analysis
            .process(&document, &BTreeSet::new(), 1)
            .expect("process");
        assert!(wait_for(|| {
            store
                .snapshot()
                .get(&1)
                .is_some_and(|view| view.allocated_segments() > 0)
        }));

        analysis.reset();
        let empty = Document::new();
        analysis
            .process(&empty, &BTreeSet::new(), 1)
            .expect("process empty");
        assert!(wait_for(|| store.snapshot().is_empty()));
    }
    #[test]
    fn clip_change_classification_isolates_owning_clip() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clip classification test");
            return;
        };
        let prev = test_document(&device, &queue);
        let mut current = prev.clone();
        let clip = std::sync::Arc::make_mut(current.clips.get_mut(&1).unwrap());
        clip.descriptor.reference_time = 5.0;
        assert_eq!(
            clips_requiring_processor_reset(&prev, &current),
            BTreeSet::from([1])
        );
        assert!(
            clips_requiring_spectrogram_rebuild(&prev, &current).is_empty(),
            "moving a clip does not change spectrogram data"
        );

        let mut renamed = prev.clone();
        std::sync::Arc::make_mut(renamed.clips.get_mut(&1).unwrap())
            .descriptor
            .name = "Renamed".into();
        assert!(clips_requiring_processor_reset(&prev, &renamed).is_empty());
        assert!(clips_requiring_spectrogram_rebuild(&prev, &renamed).is_empty());

        let mut expired = prev.clone();
        std::sync::Arc::make_mut(expired.clips.get_mut(&1).unwrap())
            .chunks
            .remove_front(1);
        assert!(
            clips_requiring_processor_reset(&prev, &expired).is_empty(),
            "expiry trims must not restart processors"
        );
        assert!(clips_requiring_spectrogram_rebuild(&prev, &expired).is_empty());

        let mut content_changed = prev.clone();
        let changed_chunk = Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(vec![Complex::new(1.0, 1.0); 256].into_boxed_slice()),
        );
        let mut chunks = ChunkedDeque::starting_at(1);
        chunks.push_back(changed_chunk);
        for index in 2..4 {
            chunks.push_back(prev.clips[&1].chunks.get(index).unwrap().clone());
        }
        std::sync::Arc::make_mut(content_changed.clips.get_mut(&1).unwrap()).chunks = chunks;
        assert_eq!(
            clips_requiring_processor_reset(&prev, &content_changed),
            BTreeSet::from([1])
        );
        assert_eq!(
            clips_requiring_spectrogram_rebuild(&prev, &content_changed),
            BTreeSet::from([1])
        );

        let mut fft_changed = prev.clone();
        std::sync::Arc::make_mut(fft_changed.clips.get_mut(&1).unwrap())
            .descriptor
            .fft_size = 256;
        assert!(clips_requiring_processor_reset(&prev, &fft_changed).is_empty());
        assert_eq!(
            clips_requiring_spectrogram_rebuild(&prev, &fft_changed),
            BTreeSet::from([1])
        );
    }

    #[test]
    fn expiry_trim_does_not_invalidate_processing() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping expiry classification test");
            return;
        };
        let prev = test_document(&device, &queue);
        let mut expired = prev.clone();
        std::sync::Arc::make_mut(expired.clips.get_mut(&1).unwrap())
            .chunks
            .remove_front(1);
        assert!(
            !document_invalidates_processing(&prev, &expired),
            "an expiry trim with matching overlap keeps processing state"
        );
    }

    #[test]
    fn discontinuous_chunk_changes_invalidate_processing() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping discontinuous chunk test");
            return;
        };
        let prev = test_document(&device, &queue);

        let changed_chunk = Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(vec![Complex::new(1.0, 1.0); 256].into_boxed_slice()),
        );
        let mut chunks = ChunkedDeque::starting_at(1);
        chunks.push_back(changed_chunk);
        for index in 2..4 {
            chunks.push_back(prev.clips[&1].chunks.get(index).unwrap().clone());
        }
        let mut rewritten = prev.clone();
        std::sync::Arc::make_mut(rewritten.clips.get_mut(&1).unwrap()).chunks = chunks;
        assert!(document_invalidates_processing(&prev, &rewritten));

        let mut chunks = ChunkedDeque::starting_at(-1);
        chunks.push_back(prev.clips[&1].chunks.get(0).unwrap().clone());
        for index in 0..4 {
            chunks.push_back(prev.clips[&1].chunks.get(index).unwrap().clone());
        }
        let mut extended_back = prev.clone();
        std::sync::Arc::make_mut(extended_back.clips.get_mut(&1).unwrap()).chunks = chunks;
        assert!(document_invalidates_processing(&prev, &extended_back));

        let mut chunks = ChunkedDeque::starting_at(0);
        for index in 0..2 {
            chunks.push_back(prev.clips[&1].chunks.get(index).unwrap().clone());
        }
        let mut truncated = prev.clone();
        std::sync::Arc::make_mut(truncated.clips.get_mut(&1).unwrap()).chunks = chunks;
        assert!(document_invalidates_processing(&prev, &truncated));
    }
}
