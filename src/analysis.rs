use crate::{
    clip_pipeline::{ProcessorPipelineEngine, SpectrogramEngine},
    document::{ClipId, Document, ProcessorId},
    id_factory::IdFactory,
    processor::{Processor, ProcessorHistory, ProcessorParameters, ProcessorScope},
    spectrogram_pipeline::SpectrogramStore,
};
use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread::JoinHandle,
};

pub type ProcessorInstanceId = usize;

/// Shared processing epoch used to stop stale work as soon as the document
/// changes in a way that invalidates processed history.
#[derive(Clone, Debug, Default)]
struct ProcessingEpoch {
    value: Arc<AtomicU64>,
}

impl ProcessingEpoch {
    fn current(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }

    fn bump(&self) -> u64 {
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum AnalysisStatus {
    Running,
    Failed(AnalysisError),
}

/// Owns one worker thread and its input channel.
struct WorkerConnection<M: Send + 'static> {
    sender: Sender<M>,
    handle: Option<JoinHandle<()>>,
    panic_message: Arc<Mutex<Option<String>>>,
    error: Option<AnalysisError>,
}

impl<M: Send + 'static> WorkerConnection<M> {
    fn spawn(worker: impl FnOnce(Receiver<M>) + Send + 'static) -> Self {
        let (sender, receiver) = channel::<M>();
        let panic_message = Arc::new(Mutex::new(None));
        let panic_slot = Arc::clone(&panic_message);

        let handle = std::thread::Builder::new()
            .name("sdr-analysis".to_string())
            .spawn(move || {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| worker(receiver))) {
                    if let Ok(mut slot) = panic_slot.lock() {
                        *slot = Some(panic_payload_message(payload));
                    }
                }
            });
        let (handle, error) = match handle {
            Ok(handle) => (Some(handle), None),
            Err(error) => (
                None,
                Some(AnalysisError::Unavailable {
                    message: format!("could not start analysis worker thread: {error}"),
                }),
            ),
        };

        WorkerConnection {
            sender,
            handle,
            panic_message,
            error,
        }
    }

    fn status(&mut self) -> AnalysisStatus {
        if let Some(error) = &self.error {
            return AnalysisStatus::Failed(error.clone());
        }
        let finished = self
            .handle
            .as_ref()
            .is_some_and(|handle| handle.is_finished());
        if finished {
            return AnalysisStatus::Failed(self.record_failure());
        }
        AnalysisStatus::Running
    }

    fn send(&mut self, message: M) -> Result<(), AnalysisError> {
        if let AnalysisStatus::Failed(error) = self.status() {
            return Err(error);
        }
        match self.sender.send(message) {
            Ok(()) => Ok(()),
            Err(_) => Err(self.record_failure()),
        }
    }

    fn shutdown(&mut self) {
        let (sender, receiver) = channel();
        drop(receiver);
        let old = std::mem::replace(&mut self.sender, sender);
        drop(old);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    fn record_failure(&mut self) -> AnalysisError {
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
}

impl<M: Send + 'static> Drop for WorkerConnection<M> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Progress reported by the processing worker after it has caught up with a
/// document snapshot and finished its queued GPU work.
#[derive(Clone, Debug, Default)]
struct WorkerProgress {
    generation: u64,
    positions: BTreeMap<ProcessorInstanceId, BTreeMap<ClipId, isize>>,
}

pub struct Analysis {
    instance_id_factory: IdFactory,
    processors: BTreeMap<ProcessorId, MainThreadProcessorState>,
    worker: WorkerConnection<ProcessingInputMessage>,
    spectrogram_worker: Option<WorkerConnection<SpectrogramInputMessage>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    prev_document: Document,
    prev_active_clips: BTreeSet<ClipId>,
    forwarded_generation: Option<u64>,
    forwarded_epoch: u64,
    forwarded_target_ms: Option<f64>,
    epoch: ProcessingEpoch,
    per_clip_processor_group: crate::processor::ProcessorGroup,
    global_processor_group: crate::processor::ProcessorGroup,
    progress: Arc<Mutex<WorkerProgress>>,
    spectrogram_store: Option<SpectrogramStore>,
}

impl Analysis {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Analysis {
        Analysis::new_with_store(device, queue, None)
    }

    /// Construct the analysis workers, with an independent spectrogram worker
    /// publishing into `spectrogram_store` when provided.
    pub fn new_with_store(
        device: wgpu::Device,
        queue: wgpu::Queue,
        spectrogram_store: Option<SpectrogramStore>,
    ) -> Analysis {
        let spectrogram_store_for_reset = spectrogram_store.clone();
        let epoch = ProcessingEpoch::default();
        let progress = Arc::new(Mutex::new(WorkerProgress::default()));
        let worker = {
            let worker_epoch = epoch.clone();
            let worker_progress = Arc::clone(&progress);
            let worker_device = device.clone();
            let worker_queue = queue.clone();
            WorkerConnection::spawn(move |receiver| {
                processing_thread_loop(
                    receiver,
                    worker_device,
                    worker_queue,
                    worker_epoch,
                    worker_progress,
                )
            })
        };
        let spectrogram_worker = spectrogram_store.as_ref().map(|store| {
            let worker_epoch = epoch.clone();
            let worker_device = device.clone();
            let worker_queue = queue.clone();
            let store = store.clone();
            WorkerConnection::spawn(move |receiver| {
                spectrogram_thread_loop(receiver, worker_device, worker_queue, store, worker_epoch)
            })
        });
        Analysis {
            instance_id_factory: IdFactory::default(),
            processors: BTreeMap::new(),
            worker,
            spectrogram_worker,
            device,
            queue,
            prev_document: Document::new(),
            prev_active_clips: BTreeSet::new(),
            forwarded_generation: None,
            forwarded_epoch: 0,
            forwarded_target_ms: None,
            epoch,
            per_clip_processor_group: crate::processor::new_processor_group(),
            global_processor_group: crate::processor::new_processor_group(),
            progress,
            spectrogram_store: spectrogram_store_for_reset,
        }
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
        let store = self.spectrogram_store.clone();
        // Stop and join the old worker before starting its replacement so it
        // cannot publish a stale snapshot after the new worker clears the
        // shared spectrogram store.
        self.worker.shutdown();
        if let Some(worker) = &mut self.spectrogram_worker {
            worker.shutdown();
        }
        if let Some(store) = &store {
            store.clear();
        }
        *self = Analysis::new_with_store(self.device.clone(), self.queue.clone(), store);
    }

    #[cfg(test)]
    pub fn shutdown_worker(&mut self) {
        self.worker.shutdown();
        if let Some(worker) = &mut self.spectrogram_worker {
            worker.shutdown();
        }
    }

    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        u64::from(self.device.limits().max_storage_buffer_binding_size)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn invalidate(&self, reason: &str) {
        let epoch = self.epoch.bump();
        log::debug!("processing invalidated at epoch {epoch}: {reason}");
    }

    fn worker_status(&mut self) -> AnalysisStatus {
        if let AnalysisStatus::Failed(error) = self.worker.status() {
            return AnalysisStatus::Failed(error);
        }
        if let Some(worker) = &mut self.spectrogram_worker
            && let AnalysisStatus::Failed(error) = worker.status()
        {
            return AnalysisStatus::Failed(error);
        }
        AnalysisStatus::Running
    }

    pub fn process(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        if let AnalysisStatus::Failed(error) = self.worker_status() {
            return Err(error);
        }

        let target_ms = crate::processor::fm::processing_batch_target_ms();
        if self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.forwarded_target_ms == Some(target_ms)
            && self.prev_document.processors == document.processors
            && self.prev_document.clips_are_identical(document)
            && &self.prev_active_clips == active_clips
        {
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
                .map_or(false, |p| p.enabled);
            if !keep {
                removed_processors.push(processor_state.instance_id);
            }
            keep
        });

        let per_clip_group = self.per_clip_processor_group;
        let global_group = self.global_processor_group;
        let group_for = |scope: ProcessorScope| match scope {
            ProcessorScope::PerClip => per_clip_group,
            ProcessorScope::Global => global_group,
        };

        let mut new_processors = vec![];
        for (processor_id, processor_parameters) in processor_parameters.iter() {
            if !processor_parameters.enabled {
                continue;
            }
            if !self.processors.contains_key(processor_id) {
                let scope = processor_parameters.specific_parameters.scope();
                let (processor, history) = processor_parameters
                    .specific_parameters
                    .create_instance(&self.device, &self.queue, group_for(scope));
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
                    start_time: processor_parameters.start_time,
                    end_time: processor_parameters.end_time,
                    scope,
                    processor,
                });
            }
        }

        for (processor_id, processor_state) in self.processors.iter_mut() {
            let parameters = processor_parameters.get(processor_id).unwrap();
            if parameters_require_recreation(&processor_state.last_parameters, parameters) {
                removed_processors.push(processor_state.instance_id);
                let instance_id = self.instance_id_factory.create();
                let scope = parameters.specific_parameters.scope();
                let (processor, history) = parameters.specific_parameters.create_instance(
                    &self.device,
                    &self.queue,
                    group_for(scope),
                );
                *processor_state = MainThreadProcessorState {
                    instance_id,
                    last_parameters: parameters.clone(),
                    history,
                };
                new_processors.push(NewProcessor {
                    instance_id,
                    associated_clip: parameters.associated_clip,
                    start_time: parameters.start_time,
                    end_time: parameters.end_time,
                    scope,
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
        let spectrogram_msg =
            self.spectrogram_worker
                .as_ref()
                .map(|_| SpectrogramInputMessage::Process {
                    document: document.clone(),
                    active_clips: active_clips.clone(),
                    epoch,
                    target_ms,
                });
        let msg = ProcessingInputMessage::Process {
            removed_processors,
            new_processors,
            document: document.clone(),
            active_clips: active_clips.clone(),
            epoch,
            generation,
            target_ms,
        };
        self.worker.send(msg)?;
        if let (Some(worker), Some(message)) = (&mut self.spectrogram_worker, spectrogram_msg) {
            worker.send(message)?;
        }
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
        retain_time: f64,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        if let AnalysisStatus::Failed(error) = self.worker_status() {
            return Err(error);
        }
        let target_ms = crate::processor::fm::processing_batch_target_ms();
        let unchanged = self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.forwarded_target_ms == Some(target_ms)
            && self.prev_document.processors == document.processors
            && self.prev_document.clips_are_identical(document);

        for processor_state in self.processors.values_mut() {
            processor_state.history.expire(retain_time);
        }
        if unchanged {
            return Ok(());
        }

        if document_invalidates_processing(&self.prev_document, document) {
            self.invalidate("document expiry");
        }

        let epoch = self.epoch.current();
        let spectrogram_msg =
            self.spectrogram_worker
                .as_ref()
                .map(|_| SpectrogramInputMessage::ProcessExpiry {
                    document: document.clone(),
                    epoch,
                    target_ms,
                });
        let msg = ProcessingInputMessage::ProcessExpiry {
            document: document.clone(),
            epoch,
            generation,
            target_ms,
        };
        self.worker.send(msg)?;
        if let (Some(worker), Some(message)) = (&mut self.spectrogram_worker, spectrogram_msg) {
            worker.send(message)?;
        }
        self.prev_document = document.clone();
        self.forwarded_generation = Some(generation);
        self.forwarded_epoch = epoch;
        self.forwarded_target_ms = Some(target_ms);
        Ok(())
    }

    pub fn get_processor_history_mut(
        &mut self,
        processor_id: ProcessorId,
    ) -> Option<&mut Box<dyn ProcessorHistory>> {
        self.processors
            .get_mut(&processor_id)
            .map(|p| &mut p.history)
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

pub struct MainThreadProcessorState {
    instance_id: ProcessorInstanceId,
    last_parameters: ProcessorParameters,
    history: Box<dyn ProcessorHistory>,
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
fn clips_requiring_processor_reset(prev: &Document, current: &Document) -> BTreeSet<ClipId> {
    clips_requiring_reset(prev, current, processor_descriptor_changed)
}

/// Clips whose spectrogram must rebuild from retained chunks. Moving or
/// renaming a clip does not change its samples, so it is excluded.
fn clips_requiring_spectrogram_rebuild(prev: &Document, current: &Document) -> BTreeSet<ClipId> {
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

/// Whether a document transition must rebuild every clip pipeline from the
/// retained chunks (content edits, removals, or spectrogram settings changes).
fn document_resets_pipelines(prev: &Document, current: &Document) -> bool {
    if prev.removed_clips(current).next().is_some() {
        return true;
    }
    prev.modified_clips(current)
        .any(|(_clip_id, prev_clip, current_clip)| {
            let prev = &prev_clip.descriptor;
            let current = &current_clip.descriptor;
            if prev.frequency != current.frequency
                || prev.sample_rate != current.sample_rate
                || prev.reference_time != current.reference_time
                || prev.chunk_size != current.chunk_size
                || prev.fft_size != current.fft_size
                || prev.averaging_count != current.averaging_count
            {
                return true;
            }
            let prev_chunks = &prev_clip.chunks;
            let current_chunks = &current_clip.chunks;
            if current_chunks.start_index() != prev_chunks.start_index()
                || current_chunks.end_index() < prev_chunks.end_index()
            {
                return true;
            }
            if current_chunks.end_index() == prev_chunks.end_index() {
                return !current_chunks.is_continuation_of(prev_chunks);
            }
            false
        })
}

struct NewProcessor {
    instance_id: ProcessorInstanceId,
    associated_clip: Option<ClipId>,
    start_time: Option<f64>,
    end_time: Option<f64>,
    scope: ProcessorScope,
    processor: Box<dyn Processor>,
}

enum ProcessingInputMessage {
    Process {
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<NewProcessor>,
        document: Document,
        active_clips: BTreeSet<ClipId>,
        epoch: u64,
        generation: u64,
        target_ms: f64,
    },
    ProcessExpiry {
        document: Document,
        epoch: u64,
        generation: u64,
        target_ms: f64,
    },
}

impl ProcessingInputMessage {
    fn epoch(&self) -> u64 {
        match self {
            ProcessingInputMessage::Process { epoch, .. }
            | ProcessingInputMessage::ProcessExpiry { epoch, .. } => *epoch,
        }
    }

    fn generation(&self) -> u64 {
        match self {
            ProcessingInputMessage::Process { generation, .. }
            | ProcessingInputMessage::ProcessExpiry { generation, .. } => *generation,
        }
    }

    fn target_ms(&self) -> f64 {
        match self {
            ProcessingInputMessage::Process { target_ms, .. }
            | ProcessingInputMessage::ProcessExpiry { target_ms, .. } => *target_ms,
        }
    }
}

enum SpectrogramInputMessage {
    Process {
        document: Document,
        active_clips: BTreeSet<ClipId>,
        epoch: u64,
        target_ms: f64,
    },
    ProcessExpiry {
        document: Document,
        epoch: u64,
        target_ms: f64,
    },
}

impl SpectrogramInputMessage {
    fn epoch(&self) -> u64 {
        match self {
            SpectrogramInputMessage::Process { epoch, .. }
            | SpectrogramInputMessage::ProcessExpiry { epoch, .. } => *epoch,
        }
    }

    fn target_ms(&self) -> f64 {
        match self {
            SpectrogramInputMessage::Process { target_ms, .. }
            | SpectrogramInputMessage::ProcessExpiry { target_ms, .. } => *target_ms,
        }
    }
}

fn positions_cover(positions: &BTreeMap<ClipId, isize>, ends: &BTreeMap<ClipId, isize>) -> bool {
    ends.iter().all(|(clip_id, end)| {
        positions
            .get(clip_id)
            .is_some_and(|position| position >= end)
    })
}

fn processing_thread_loop(
    receiver: Receiver<ProcessingInputMessage>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
) {
    let mut per_clip_engine = ProcessorPipelineEngine::new(device.clone(), queue.clone());
    let mut global_engine = ProcessorPipelineEngine::new(device, queue);
    let mut prev_document = Document::new();
    let mut prev_active_clips = BTreeSet::new();

    while let Ok(msg) = receiver.recv() {
        let msg_epoch = msg.epoch();
        let msg_generation = msg.generation();
        let target_ms = msg.target_ms();
        let stale = msg_epoch < epoch.current();
        if stale {
            log::debug!(
                "discarding stale processing snapshot at epoch {msg_epoch} \
                 (current epoch {})",
                epoch.current()
            );
        }
        match msg {
            ProcessingInputMessage::Process {
                removed_processors,
                new_processors,
                document,
                active_clips,
                ..
            } => {
                for processor_id in removed_processors {
                    per_clip_engine.remove_processor(processor_id);
                    global_engine.remove_processor(processor_id);
                }
                for new_processor in new_processors {
                    match new_processor.scope {
                        ProcessorScope::PerClip => per_clip_engine.add_processor(
                            new_processor.instance_id,
                            new_processor.associated_clip,
                            new_processor.start_time,
                            new_processor.end_time,
                            new_processor.processor,
                        ),
                        ProcessorScope::Global => global_engine.add_processor(
                            new_processor.instance_id,
                            new_processor.associated_clip,
                            new_processor.start_time,
                            new_processor.end_time,
                            new_processor.processor,
                        ),
                    }
                }
                let per_clip_changed = clips_requiring_processor_reset(&prev_document, &document);
                let reset_global = document_resets_pipelines(&prev_document, &document);
                per_clip_engine.set_target_ms(target_ms);
                per_clip_engine.sync_per_clip_document(&document, &per_clip_changed);
                global_engine.set_target_ms(target_ms);
                global_engine.sync_document(&document, reset_global);
                prev_document = document;
                prev_active_clips = active_clips;
                if stale {
                    // Keep clip/processor bookkeeping from the stale snapshot
                    // so a following expiry message still sees every clip, but
                    // spend no GPU time advancing its data.
                    continue;
                }
                let aborted =
                    per_clip_engine.advance(&prev_document, &prev_active_clips, &|| {
                        epoch.current() != msg_epoch
                    }) || global_engine.advance(&prev_document, &prev_active_clips, &|| {
                        epoch.current() != msg_epoch
                    });
                if aborted {
                    log::debug!(
                        "stopping stale processing pass at epoch {msg_epoch} \
                         (current epoch {})",
                        epoch.current()
                    );
                    continue;
                }
                publish_progress(
                    &per_clip_engine,
                    &global_engine,
                    &prev_document,
                    &progress,
                    msg_generation,
                    "process",
                );
            }
            ProcessingInputMessage::ProcessExpiry { document, .. } => {
                // Keep clip streams and bookkeeping current even for a stale
                // snapshot so a later Process does not mistake expiry trims for
                // structural clip edits.
                per_clip_engine.set_target_ms(target_ms);
                global_engine.set_target_ms(target_ms);
                per_clip_engine.apply_expiry(&document);
                global_engine.apply_expiry(&document);
                if stale {
                    prev_document = document;
                    continue;
                }
                let aborted = per_clip_engine.advance(&document, &prev_active_clips, &|| {
                    epoch.current() != msg_epoch
                }) || global_engine.advance(&document, &prev_active_clips, &|| {
                    epoch.current() != msg_epoch
                });
                prev_document = document;
                if aborted {
                    log::debug!(
                        "stopping stale expiry pass at epoch {msg_epoch} \
                         (current epoch {})",
                        epoch.current()
                    );
                    continue;
                }
                publish_progress(
                    &per_clip_engine,
                    &global_engine,
                    &prev_document,
                    &progress,
                    msg_generation,
                    "expiry",
                );
            }
        }
    }
}

fn spectrogram_thread_loop(
    receiver: Receiver<SpectrogramInputMessage>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    store: SpectrogramStore,
    epoch: ProcessingEpoch,
) {
    let mut engine = SpectrogramEngine::new(device, queue, store);
    let mut prev_document = Document::new();
    let mut prev_active_clips = BTreeSet::new();

    while let Ok(msg) = receiver.recv() {
        let msg_epoch = msg.epoch();
        let target_ms = msg.target_ms();
        let stale = msg_epoch < epoch.current();
        if stale {
            log::debug!(
                "discarding stale spectrogram snapshot at epoch {msg_epoch} \
                 (current epoch {})",
                epoch.current()
            );
        }
        match msg {
            SpectrogramInputMessage::Process {
                document,
                active_clips,
                ..
            } => {
                let rebuild = clips_requiring_spectrogram_rebuild(&prev_document, &document);
                engine.set_target_ms(target_ms);
                engine.sync_document(&document, &rebuild);
                prev_document = document;
                prev_active_clips = active_clips;
                if stale {
                    continue;
                }
                let aborted = engine.advance(&prev_document, &prev_active_clips, &|| {
                    epoch.current() != msg_epoch
                });
                if aborted {
                    log::debug!(
                        "stopping stale spectrogram pass at epoch {msg_epoch} \
                         (current epoch {})",
                        epoch.current()
                    );
                }
            }
            SpectrogramInputMessage::ProcessExpiry { document, .. } => {
                if stale {
                    continue;
                }
                engine.set_target_ms(target_ms);
                engine.apply_expiry(&document);
                prev_document = document;
                let aborted = engine.advance(&prev_document, &prev_active_clips, &|| {
                    epoch.current() != msg_epoch
                });
                if aborted {
                    log::debug!(
                        "stopping stale spectrogram expiry at epoch {msg_epoch} \
                         (current epoch {})",
                        epoch.current()
                    );
                }
            }
        }
    }
}

fn publish_progress(
    per_clip_engine: &ProcessorPipelineEngine,
    global_engine: &ProcessorPipelineEngine,
    document: &Document,
    progress: &Arc<Mutex<WorkerProgress>>,
    generation: u64,
    reason: &str,
) {
    let mut positions = BTreeMap::new();
    for engine in [per_clip_engine, global_engine] {
        let ends = engine.processed_ends(document);
        for instance_id in engine.processor_ids() {
            positions.insert(instance_id, ends.clone());
        }
    }
    if let Ok(mut progress) = progress.lock()
        && generation >= progress.generation
    {
        progress.generation = generation;
        progress.positions = positions;
    }
    let _ = reason;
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

    fn test_document() -> Document {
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
                .collect::<Vec<_>>()
                .into_boxed_slice();
            chunks.push_back(Chunk::new(RawIqSamples::CF32(samples)));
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
        let mut analysis = Analysis::new_with_store(device, queue, Some(store.clone()));
        let document = test_document();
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
        let prev = test_document();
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
        let changed_chunk = Chunk::new(RawIqSamples::CF32(
            vec![Complex::new(1.0, 1.0); 256].into_boxed_slice(),
        ));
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
        let prev = test_document();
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
        let prev = test_document();

        let changed_chunk = Chunk::new(RawIqSamples::CF32(
            vec![Complex::new(1.0, 1.0); 256].into_boxed_slice(),
        ));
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
