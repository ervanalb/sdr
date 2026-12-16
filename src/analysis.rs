use crate::{
    document::{Clip, ClipDescriptor, ClipId, Document, ProcessorId},
    id_factory::IdFactory,
    processor::{Processor, ProcessorHistory, ProcessorParameters},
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

/// Number of chunk events processed before the worker flushes queued GPU work
/// during a long pass. It bounds each clip chain's CPU-side input buffering.
const FLUSH_EVERY_CHUNKS: usize = 64;

/// Shared processing epoch used to stop stale work as soon as the document
/// changes in a way that invalidates processed history.
///
/// The owner bumps the epoch and the analysis worker reads it at every chunk
/// boundary and before flushing. A worker that observes a newer epoch abandons
/// the rest of its current pass (and any queued work for the older epoch)
/// without submitting it, then restarts from the newest document snapshot.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ClipCursor {
    Before,
    Index(isize),
    After,
}

#[derive(Clone, Debug)]
struct Cursor {
    cursors: BTreeMap<ClipId, ClipCursor>,
}

impl Cursor {
    fn new_empty() -> Self {
        Cursor {
            cursors: BTreeMap::new(),
        }
    }

    fn start_of_document(document: &Document) -> Self {
        Self {
            cursors: document
                .clips
                .keys()
                .map(|clip_id| (*clip_id, ClipCursor::Before))
                .collect(),
        }
    }

    fn get(&mut self, clip_id: ClipId) -> ClipCursor {
        self.cursors.get(&clip_id).unwrap().clone()
    }

    fn add_clip(&mut self, clip_id: ClipId) {
        self.cursors.insert(clip_id, ClipCursor::Before);
    }

    fn remove_clip(&mut self, clip_id: ClipId) {
        self.cursors.remove(&clip_id);
    }

    // Calculate the time of this cursor position.
    // Returns None if there are no clips in the document.
    //
    // Clips that are in the cursor but not in `document` are ignored: while a
    // message is applied, newly added clips are inserted into the cursor
    // before `prev_document` is replaced.
    fn time(&self, document: &Document) -> Option<f64> {
        self.cursors
            .iter()
            .filter_map(|(clip_id, clip_cursor)| {
                document
                    .clips
                    .get(clip_id)
                    .map(|clip| Self::clip_time_at_index(clip, *clip_cursor))
            })
            .min_by(|a, b| a.partial_cmp(b).unwrap())
    }

    fn clip_time_at_index(clip: &Clip, clip_cursor: ClipCursor) -> f64 {
        let chunk_index = match clip_cursor {
            ClipCursor::Before => clip.chunks.start_index(),
            ClipCursor::Index(index) => index,
            ClipCursor::After => clip.chunks.end_index(),
        };
        let chunk_period = clip.descriptor.chunk_size as f64 / clip.descriptor.sample_rate;
        clip.descriptor.reference_time
            + (chunk_index - clip.chunks.start_index()) as f64 * chunk_period
    }

    fn is_before(&self, other: &Cursor) -> bool {
        assert_eq!(self.cursors.len(), other.cursors.len());

        for (clip_id, cursor_a) in self.cursors.iter() {
            let cursor_b = other.cursors.get(clip_id).unwrap();
            if cursor_a < cursor_b {
                return true;
            }
        }
        false
    }

    /// Whether any position in `self` is later than the same position in
    /// `other`. A clip missing from `other` counts as later, so a cursor set
    /// mismatch never hides a processor that has advanced.
    fn any_after(&self, other: &Cursor) -> bool {
        self.cursors.iter().any(|(clip_id, cursor)| {
            other
                .cursors
                .get(clip_id)
                .map_or(true, |other_cursor| cursor > other_cursor)
        })
    }

    /// Per-clip index this cursor has processed through (exclusive). A cursor
    /// at `Before` has processed nothing, so it reports the clip start.
    fn processed_ends(&self, document: &Document) -> BTreeMap<ClipId, isize> {
        self.cursors
            .iter()
            .filter_map(|(clip_id, cursor)| {
                document.clips.get(clip_id).map(|clip| {
                    let index = match cursor {
                        ClipCursor::Before => clip.chunks.start_index(),
                        ClipCursor::Index(index) => *index,
                        ClipCursor::After => clip.chunks.end_index(),
                    };
                    (*clip_id, index)
                })
            })
            .collect()
    }

    fn advance(&mut self, document: &Document, active_clips: &BTreeSet<ClipId>) -> Option<Event> {
        // Collect all clips with their times and sort by time
        let mut clips_by_time: Vec<_> = self
            .cursors
            .iter()
            .map(|(&clip_id, clip_cursor)| {
                let clip = document.clips.get(&clip_id).unwrap();
                let time = Self::clip_time_at_index(clip, *clip_cursor);
                (
                    time,
                    clip_id,
                    clip.chunks.start_index(),
                    clip.chunks.end_index(),
                )
            })
            .collect();

        clips_by_time.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        // Try to advance each clip in order of earliest time
        for (_time, clip_id, start_index, end_index) in clips_by_time {
            let clip_cursor = self.cursors.get_mut(&clip_id).unwrap();

            let event = match *clip_cursor {
                ClipCursor::Before => {
                    // Transition from Before to Index(start_index)
                    *clip_cursor = ClipCursor::Index(start_index);
                    Some(Some(Event::ClipStart(clip_id)))
                }
                ClipCursor::Index(chunk_index) => {
                    if chunk_index < end_index {
                        // We have a chunk to process
                        let event = Event::Chunk(clip_id, chunk_index);
                        // Advance to next chunk
                        *clip_cursor = ClipCursor::Index(chunk_index + 1);
                        Some(Some(event))
                    } else {
                        // We're at the end of available chunks
                        if active_clips.contains(&clip_id) {
                            // Clip is still active, don't advance to After,
                            // and furthermore, stop iteration here
                            Some(None) // Return None; don't try to advance a different clip
                        } else {
                            // Clip is finished, transition to After
                            *clip_cursor = ClipCursor::After;
                            Some(Some(Event::ClipEnd(clip_id)))
                        }
                    }
                }
                ClipCursor::After => {
                    // Already finished, nothing to do on this clip
                    None // Don't return; try to advance a different clip
                }
            };

            // If we got an event, return it; otherwise try the next clip
            if let Some(event) = event {
                return event;
            }
        }

        // No clips could be advanced
        None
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

/// Owns the worker thread and its input channel.
///
/// The sender is never used with `unwrap`: a dropped receiver means the worker
/// died, which is recorded as an [`AnalysisError`] so the owner keeps running
/// and can report the original panic.
struct WorkerConnection {
    sender: Sender<ProcessingInputMessage>,
    handle: Option<JoinHandle<()>>,
    panic_message: Arc<Mutex<Option<String>>>,
    error: Option<AnalysisError>,
}

impl WorkerConnection {
    fn spawn(worker: impl FnOnce(Receiver<ProcessingInputMessage>) + Send + 'static) -> Self {
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let panic_message = Arc::new(Mutex::new(None));
        let panic_slot = Arc::clone(&panic_message);

        let handle = std::thread::Builder::new()
            .name("sdr-analysis".to_string())
            .spawn(move || {
                // Catch the panic so it can be reported through `AnalysisError`
                // rather than only disappearing with the thread.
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

    /// Check the worker's health without sending anything. A finished thread
    /// means it will never accept another message.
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

    fn send(&mut self, message: ProcessingInputMessage) -> Result<(), AnalysisError> {
        if let AnalysisStatus::Failed(error) = self.status() {
            return Err(error);
        }
        match self.sender.send(message) {
            Ok(()) => Ok(()),
            Err(_) => Err(self.record_failure()),
        }
    }

    /// Stop and join the worker. Test-only: production drops the analysis with
    /// the process, but tests must not let the worker outlive the GPU device.
    #[cfg(test)]
    fn shutdown(&mut self) {
        let (sender, receiver) = channel();
        drop(receiver);
        let old = std::mem::replace(&mut self.sender, sender);
        drop(old);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    /// Record the failure and return it. Joining a finished worker guarantees
    /// a panic payload written just before it exited is visible here.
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
/// document snapshot and flushed queued GPU work.
#[derive(Clone, Debug, Default)]
struct WorkerProgress {
    /// Document generation carried by the last snapshot the worker caught up
    /// with.
    generation: u64,
    /// Per processor instance, the per-clip index processed through.
    positions: BTreeMap<ProcessorInstanceId, BTreeMap<ClipId, isize>>,
}

pub struct Analysis {
    instance_id_factory: IdFactory,
    processors: BTreeMap<ProcessorId, MainThreadProcessorState>,
    worker: WorkerConnection,
    device: wgpu::Device,
    queue: wgpu::Queue,
    prev_document: Document,
    /// Active clips paired with the last snapshot forwarded to the worker.
    prev_active_clips: BTreeSet<ClipId>,
    /// Generation and epoch of the last snapshot forwarded. An unchanged
    /// snapshot is not cloned or sent again; histories are still drained each
    /// call.
    forwarded_generation: Option<u64>,
    forwarded_epoch: u64,
    /// Bumped whenever a document change invalidates processed history, so the
    /// worker stops stale work immediately instead of at the next chunk event.
    epoch: ProcessingEpoch,
    /// Processor instances created for this analysis share clip-level GPU
    /// state; a new device or document gets a new group.
    processor_group: crate::processor::ProcessorGroup,
    /// Latest caught-up worker progress, shared with [`Analysis::process`]
    /// callers through [`Analysis::processed_through`].
    progress: Arc<Mutex<WorkerProgress>>,
}

impl Analysis {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Analysis {
        let epoch = ProcessingEpoch::default();
        let worker_epoch = epoch.clone();
        let progress = Arc::new(Mutex::new(WorkerProgress::default()));
        let worker_progress = Arc::clone(&progress);
        Analysis {
            instance_id_factory: IdFactory::default(),
            processors: BTreeMap::new(),
            worker: WorkerConnection::spawn(move |receiver| {
                processing_thread_loop(receiver, worker_epoch, worker_progress)
            }),
            device,
            queue,
            prev_document: Document::new(),
            prev_active_clips: BTreeSet::new(),
            forwarded_generation: None,
            forwarded_epoch: 0,
            epoch,
            processor_group: crate::processor::new_processor_group(),
            progress,
        }
    }

    /// Whether the worker has caught up with `target_generation` and every
    /// relevant processor cursor has processed through `ends` (exclusive).
    ///
    /// `processor_id` selects one processor; `None` requires every processor
    /// instance. A processor with no instance (disabled or not yet created)
    /// never reports idle. Progress is only published after the worker flushed
    /// queued GPU work, so this is the "processor finished" condition for a
    /// document snapshot.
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
                // The requested processor has no worker instance yet.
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

    /// Drop all processor instances and histories, for a document switch.
    pub fn reset(&mut self) {
        *self = Analysis::new(self.device.clone(), self.queue.clone());
    }

    /// Stop the processing worker before the device is dropped. Test-only so
    /// a GPU test cannot leave the worker racing device teardown at exit.
    #[cfg(test)]
    pub fn shutdown_worker(&mut self) {
        self.worker.shutdown();
    }

    /// The device's storage-buffer binding limit, which bounds each waterfall
    /// tile and spectrogram working buffer created for a clip.
    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        u64::from(self.device.limits().max_storage_buffer_binding_size)
    }

    /// The main-thread device, for one-shot work such as a PNG render.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The main-thread queue, for one-shot work such as a PNG render.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Signal that the current processed results are no longer valid.
    ///
    /// The epoch bump is observed by the worker at its next chunk boundary:
    /// it abandons the remaining stale work and does not flush it, then waits
    /// for the next document snapshot to restart from. Callers that mutate the
    /// document between core ticks can use this to stop work immediately; the
    /// next [`Analysis::process`] call restarts from the new state.
    pub fn invalidate(&self, reason: &str) {
        let epoch = self.epoch.bump();
        log::debug!("processing invalidated at epoch {epoch}: {reason}");
    }

    /// Forward the current document to the analysis worker.
    ///
    /// Returns an error if the worker has died. Once failed, processing is
    /// disabled for this `Analysis`; recreating it (for example through
    /// [`Analysis::reset`]) starts a fresh worker.
    pub fn process(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        // Stop forwarding as soon as the worker is known to be dead. Checking
        // the join handle here also detects a death before the next send.
        if let AnalysisStatus::Failed(error) = self.worker.status() {
            return Err(error);
        }

        // An idle document does not need a new clone, channel message, or
        // worker wakeup every GUI frame. Histories still drain worker output
        // below so completed FM transmissions reach the UI immediately.
        if self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.prev_document.processors == document.processors
            && self.prev_document.clips_are_identical(document)
            && &self.prev_active_clips == active_clips
        {
            for processor_state in self.processors.values_mut() {
                processor_state.history.update();
            }
            return Ok(());
        }

        // Bump before sending: the worker may still be processing the previous
        // snapshot and must observe the invalidation without waiting for this
        // snapshot to be dequeued.
        if document_invalidates_processing(&self.prev_document, document) {
            self.invalidate("document change");
        }

        let processor_parameters = &document.processors;

        // 1. Add & remove processor states
        let mut removed_processors = vec![];
        self.processors.retain(|&processor_id, processor_state| {
            // Keep processor if it exists in parameters and is enabled
            let keep = processor_parameters
                .get(&processor_id)
                .map_or(false, |p| p.enabled);
            if !keep {
                removed_processors.push(processor_state.instance_id);
            }
            keep
        });

        let mut new_processors = vec![];
        for (processor_id, processor_parameters) in processor_parameters.iter() {
            // Only create instances for enabled processors
            if !processor_parameters.enabled {
                continue;
            }

            if !self.processors.contains_key(processor_id) {
                let (processor, history) = processor_parameters
                    .specific_parameters
                    .create_instance(&self.device, &self.queue, self.processor_group);
                let instance_id = self.instance_id_factory.create();
                self.processors.insert(
                    *processor_id,
                    MainThreadProcessorState {
                        instance_id,
                        last_parameters: processor_parameters.clone(),
                        history,
                    },
                );
                new_processors.push((instance_id, processor_parameters.associated_clip, processor));
            }
        }

        // Recreate when specific parameters or the clip association changes.
        // A name or enabled toggle keeps the existing instance and history.
        for (processor_id, processor_state) in self.processors.iter_mut() {
            let parameters = processor_parameters.get(processor_id).unwrap();
            if parameters_require_recreation(&processor_state.last_parameters, parameters) {
                removed_processors.push(processor_state.instance_id);
                let instance_id = self.instance_id_factory.create();
                let (processor, history) = parameters.specific_parameters.create_instance(
                    &self.device,
                    &self.queue,
                    self.processor_group,
                );
                *processor_state = MainThreadProcessorState {
                    instance_id,
                    last_parameters: parameters.clone(),
                    history,
                };
                new_processors.push((instance_id, parameters.associated_clip, processor));
            } else {
                // Update last_parameters to reflect name changes without recreating
                processor_state.last_parameters = parameters.clone();
            }
        }

        // 2. Update processor histories
        for processor_state in self.processors.values_mut() {
            processor_state.history.update();
        }

        // 3. Send document snapshot to processing thread
        let msg = ProcessingInputMessage::Process {
            removed_processors,
            new_processors,
            document: document.clone(),
            active_clips: active_clips.clone(),
            epoch: self.epoch.current(),
            generation,
        };
        self.worker.send(msg)?;
        self.prev_document = document.clone();
        self.prev_active_clips = active_clips.clone();
        self.forwarded_generation = Some(generation);
        self.forwarded_epoch = self.epoch.current();
        Ok(())
    }

    // Call this after calling .expire() on the document.
    // It is invalid to call this if the document has been modified
    // in a way that is not consistent with .expire()
    // since the last call to .process().
    pub fn process_expiry(
        &mut self,
        document: &Document,
        retain_time: f64,
        generation: u64,
    ) -> Result<(), AnalysisError> {
        if let AnalysisStatus::Failed(error) = self.worker.status() {
            return Err(error);
        }

        let unchanged = self.forwarded_generation == Some(generation)
            && self.forwarded_epoch == self.epoch.current()
            && self.prev_document.processors == document.processors
            && self.prev_document.clips_are_identical(document);

        // 1. Call expire on all processor histories. This runs even when the
        // document is unchanged because transmission history is pruned by wall
        // time separately from document chunks.
        for processor_state in self.processors.values_mut() {
            processor_state.history.expire(retain_time);
        }
        if unchanged {
            return Ok(());
        }

        // Expiry can shift clip start indices or remove clips, invalidating the
        // cursor and processed history. Signal before sending for the same
        // reason as `process`.
        if document_invalidates_processing(&self.prev_document, document) {
            self.invalidate("document expiry");
        }

        // 2. Send document snapshot to proecssing thread
        let msg = ProcessingInputMessage::ProcessExpiry {
            document: document.clone(),
            epoch: self.epoch.current(),
            generation,
        };
        self.worker.send(msg)?;
        self.prev_document = document.clone();
        self.forwarded_generation = Some(generation);
        self.forwarded_epoch = self.epoch.current();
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

    /// Get both the processor instance ID and mutable history reference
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

/// Whether a processor instance must be recreated to apply `current`.
///
/// Changing the clip association discards the instance and its history so
/// data from previously allowed clips is never retained.
fn parameters_require_recreation(
    last: &ProcessorParameters,
    current: &ProcessorParameters,
) -> bool {
    current.specific_parameters != last.specific_parameters
        || current.associated_clip != last.associated_clip
}

/// Whether moving from `prev` to `current` can invalidate processed history.
///
/// This is the owner-side counterpart of the worker's restart check. It is
/// deliberately a conservative superset: a false positive only abandons a
/// stale pass, while a false negative is caught by the worker's document diff.
/// Name-only changes and chunk continuations (recording appends) are not
/// invalidations, so they preserve the existing behavior.
fn document_invalidates_processing(prev: &Document, current: &Document) -> bool {
    if processors_invalidate_processing(&prev.processors, &current.processors) {
        return true;
    }
    if prev.removed_clips(current).next().is_some() || prev.added_clips(current).next().is_some() {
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
            {
                return true;
            }

            let prev_chunks = &prev_clip.chunks;
            let current_chunks = &current_clip.chunks;
            if current_chunks.start_index() != prev_chunks.start_index()
                || current_chunks.end_index() < prev_chunks.end_index()
            {
                // The retained region moved (expiry) or shrank.
                return true;
            }
            if current_chunks.end_index() == prev_chunks.end_index() {
                // The only same-size edit is a content replacement or a
                // name-only change. This scan is rare and distinguishes them.
                return !current_chunks.is_continuation_of(prev_chunks);
            }
            // Appending chunks (a live recording) is a continuation. Skip the
            // full comparison here: this path runs every tick while recording.
            false
        })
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
                    || prev.specific_parameters != current.specific_parameters
            }
        })
}

struct ChildThreadProcessorState {
    processor: Box<dyn Processor>,
    cursor: Cursor,
    /// Document-scoped clip this instance is bound to, or `None` for every
    /// matching clip.
    associated_clip: Option<ClipId>,
}

impl ChildThreadProcessorState {
    fn processes_clip(&self, clip_id: ClipId) -> bool {
        self.associated_clip
            .map_or(true, |associated| associated == clip_id)
    }
}

/// Whether any processor has advanced past the shared preprocessor cursor.
///
/// Normally the shared cursor is the earliest position, so this is false. It
/// becomes true when adding a processor resets the shared cursor to the start
/// of the document while existing processors keep their private cursors: until
/// a catch-up pass runs, "the shared cursor is before clip X" no longer means
/// "no processor has processed clip X".
fn any_processor_ahead(
    preprocessor_cursor: &Cursor,
    processors: &BTreeMap<ProcessorInstanceId, ChildThreadProcessorState>,
) -> bool {
    processors
        .values()
        .any(|state| state.cursor.any_after(preprocessor_cursor))
}

enum ProcessingInputMessage {
    Process {
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<(ProcessorInstanceId, Option<ClipId>, Box<dyn Processor>)>,
        document: Document,
        active_clips: BTreeSet<ClipId>,
        /// Epoch at which this snapshot was produced.
        epoch: u64,
        /// Document generation at which this snapshot was produced.
        generation: u64,
    },
    ProcessExpiry {
        document: Document,
        /// Epoch at which this snapshot was produced.
        epoch: u64,
        /// Document generation at which this snapshot was produced.
        generation: u64,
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
}

/// Whether `positions` has processed through every `(clip, end)` in `ends`.
fn positions_cover(positions: &BTreeMap<ClipId, isize>, ends: &BTreeMap<ClipId, isize>) -> bool {
    ends.iter().all(|(clip_id, end)| {
        positions
            .get(clip_id)
            .is_some_and(|position| position >= end)
    })
}

#[derive(Debug)]
enum Event {
    ClipStart(ClipId),
    ClipEnd(ClipId),
    Chunk(ClipId, isize), // ClipId and chunk index
}

fn processing_thread_loop(
    child_thread_receiver: Receiver<ProcessingInputMessage>,
    epoch: ProcessingEpoch,
    progress: Arc<Mutex<WorkerProgress>>,
) {
    let mut prev_document = Document::new();
    let mut prev_active_clips = BTreeSet::new();
    let mut preprocessor_cursor = Cursor::new_empty();
    let mut processors = BTreeMap::<ProcessorInstanceId, ChildThreadProcessorState>::new();
    // Set when a new-processor catch-up pass is skipped (stale snapshot) or
    // abandoned (epoch change), leaving existing processors ahead of the
    // shared cursor. The next live snapshot must replay every processor
    // before its incremental diff is trusted.
    let mut restart_owed = false;

    'messages: while let Ok(mut msg) = child_thread_receiver.recv() {
        'interrupted: loop {
            let msg_epoch = msg.epoch();
            let msg_generation = msg.generation();
            // A message from an older epoch still carries processor lifecycle
            // changes (add/remove) that the worker must apply, but its
            // remaining chunks are stale: process the bookkeeping, skip the
            // pass, and move to the newest queued snapshot.
            let stale = msg_epoch < epoch.current();
            // If an earlier pass left the shared cursor behind existing
            // processors, a live snapshot must restart all of them; its diff
            // decisions cannot trust the shared cursor.
            let replay_all = restart_owed && !stale;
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
                    document: new_document,
                    new_processors,
                    active_clips,
                    ..
                } => {
                    // 1. Remove processors
                    for instance_id in removed_processors {
                        processors.remove(&instance_id);
                    }

                    // 2. Get the document update
                    // and see if we need to restart all processors from the beginning.
                    let mut restart_all = replay_all;

                    // 2a. Deleted clips
                    for (clip_id, _prev_clip) in prev_document.removed_clips(&new_document) {
                        // See if this clip removal invalidates the cursor
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Index(_) | ClipCursor::After) {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Remove this clip from all cursors
                            preprocessor_cursor.remove_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.remove_clip(clip_id);
                            }
                        }
                    }

                    // 2b. Modified clips
                    if let Some(cursor_t) = preprocessor_cursor.time(&prev_document) {
                        for (clip_id, prev_clip, new_clip) in
                            prev_document.modified_clips(&new_document)
                        {
                            let ClipDescriptor {
                                name: _,
                                frequency: prev_frequency,
                                sample_rate: prev_sample_rate,
                                reference_time: prev_start_time,
                                chunk_size: prev_chunk_size,
                                fft_size: _,
                                averaging_count: _,
                            } = prev_clip.descriptor;
                            let ClipDescriptor {
                                name: _,
                                frequency,
                                sample_rate,
                                reference_time: start_time,
                                chunk_size,
                                fft_size: _,
                                averaging_count: _,
                            } = new_clip.descriptor;

                            let clip_cursor = preprocessor_cursor.get(clip_id);
                            let new_clip_start_t = new_clip
                                .descriptor
                                .time(new_clip.chunks.start_index() as f64);
                            let clip_affects_history =
                                matches!(clip_cursor, ClipCursor::Index(_) | ClipCursor::After)
                                    || new_clip_start_t < cursor_t;

                            let descriptor_changed = frequency != prev_frequency
                                || sample_rate != prev_sample_rate
                                || start_time != prev_start_time
                                || chunk_size != prev_chunk_size;

                            if clip_affects_history
                                && (descriptor_changed
                                    || !new_clip.chunks.is_continuation_of(&prev_clip.chunks)
                                    || {
                                        // If we are are `After` the clip, it has already been "finalized" in the processors.
                                        // So we don't allow any further edits to the chunk data,
                                        // even if the edits constitute a continuation.
                                        matches!(clip_cursor, ClipCursor::After)
                                            && new_clip.chunks.end_index()
                                                > prev_clip.chunks.end_index()
                                    })
                            {
                                // This clip invalidates all cursors
                                restart_all = true;
                            }
                        }
                    }

                    // 2c. New clips
                    for (clip_id, new_clip) in prev_document.added_clips(&new_document) {
                        if let Some(cursor_t) = preprocessor_cursor.time(&prev_document)
                            && {
                                let clip_start_t = new_clip
                                    .descriptor
                                    .time(new_clip.chunks.start_index() as f64);
                                clip_start_t < cursor_t
                            }
                        {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Add this clip to all cursors
                            preprocessor_cursor.add_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.add_clip(clip_id);
                            }
                        }
                    }

                    // 2d. Invalidate all cursors if the flag was set
                    if restart_all {
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        for processor in processors.values_mut() {
                            processor.processor.reset();
                            processor.cursor = preprocessor_cursor.clone();
                        }
                    }

                    // 3. Add new processors
                    for (instance_id, associated_clip, processor) in new_processors {
                        // Adding a new processor means we need to preprocess from the beginning
                        // (but we don't need to invalidate existing processors)
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        processors.insert(
                            instance_id,
                            ChildThreadProcessorState {
                                processor,
                                cursor: preprocessor_cursor.clone(),
                                associated_clip,
                            },
                        );
                    }

                    prev_document = new_document;
                    prev_active_clips = active_clips;
                }
                ProcessingInputMessage::ProcessExpiry {
                    document: new_document,
                    ..
                } => {
                    // 1. Get the document update
                    // and see if we need to restart all processors from the beginning.
                    let mut restart_all = replay_all;

                    // 1a. Deleted clips
                    // These only invalidate the cursor if the cursor is not After them.
                    for (clip_id, _prev_clip) in prev_document.removed_clips(&new_document) {
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Before | ClipCursor::Index(_)) {
                            // This clip invalidates all cursors
                            restart_all = true;
                        } else {
                            // Remove this clip from all cursors.
                            preprocessor_cursor.remove_clip(clip_id);
                            for processor in processors.values_mut() {
                                processor.cursor.remove_clip(clip_id);
                            }
                        }
                    }

                    // 2b. Modified clips
                    // These only invalidate the cursor if the cursor is not after the clip's new start_index
                    // (indicating a discontinuity in the data)
                    for (clip_id, _prev_clip, new_clip) in
                        prev_document.modified_clips(&new_document)
                    {
                        let clip_cursor = preprocessor_cursor.get(clip_id);
                        if matches!(clip_cursor, ClipCursor::Before)
                            || matches!(clip_cursor, ClipCursor::Index(i) if i < new_clip.chunks.start_index())
                        {
                            restart_all = true;
                        }
                    }

                    // 2c. New clips (invalid--expiry never creates new clips)
                    if prev_document.added_clips(&new_document).next().is_some() {
                        panic!("process_expiry() called with added clips--expiry cannot add clips")
                    }

                    // 2d. Invalidate all cursors if the flag was set
                    if restart_all {
                        preprocessor_cursor = Cursor::start_of_document(&new_document);
                        for processor in processors.values_mut() {
                            processor.processor.reset();
                            processor.cursor = preprocessor_cursor.clone();
                        }
                    }

                    prev_document = new_document;
                }
            }

            if replay_all {
                // The bookkeeping above reset every processor and the shared
                // cursor to the start of this document, so the invariant is
                // restored for the pass below.
                restart_owed = false;
            }

            // Apply the bookkeeping above for a stale snapshot, but do not
            // spend time processing its chunks or flushing its GPU work. The
            // owner restarts from the newest snapshot.
            if stale {
                // The skipped pass would have caught the shared cursor up to
                // any existing processors. Remember that the catch-up is still
                // owed so the next live snapshot does not trust the shared
                // cursor for its modified-clip decision.
                restart_owed |= any_processor_ahead(&preprocessor_cursor, &processors);
                break;
            }

            // Process from the preprocessor cursor (which will be the earliest)
            let new_document = &prev_document;
            let active_clips = &prev_active_clips;
            // A catch-up pass can be long. Flush queued GPU work periodically
            // so the clip chains' CPU-side input buffering stays bounded even
            // though processors no longer flush themselves at a fixed depth.
            let mut chunks_since_flush = 0usize;
            loop {
                // Check the epoch before consuming an event so an abandoned
                // pass never skips a chunk: if newer work has been signalled,
                // stop here and wait for the newest document snapshot.
                if epoch.current() != msg_epoch {
                    // Abandoning a new-processor catch-up pass leaves existing
                    // processors past the shared cursor, so the next live
                    // snapshot must replay them.
                    restart_owed |= any_processor_ahead(&preprocessor_cursor, &processors);
                    log::debug!(
                        "stopping stale processing pass at epoch {msg_epoch} \
                         (current epoch {})",
                        epoch.current()
                    );
                    continue 'messages;
                }

                let Some(event) = preprocessor_cursor.advance(new_document, active_clips) else {
                    break;
                };
                match event {
                    Event::ClipStart(clip_id) => {
                        let clip = new_document.clips.get(&clip_id).unwrap();

                        // Notify eligible processors of clip start. Cursors for
                        // processors bound to other clips still advance so the
                        // cursors stay comparable.
                        for processor_state in processors
                            .values_mut()
                            .filter(|ps| ps.cursor.is_before(&preprocessor_cursor))
                        {
                            processor_state.cursor = preprocessor_cursor.clone();
                            if processor_state.processes_clip(clip_id) {
                                processor_state
                                    .processor
                                    .start_clip(clip_id, &clip.descriptor);
                            }
                        }
                    }
                    Event::ClipEnd(clip_id) => {
                        // Notify eligible processors of clip end
                        for processor_state in processors
                            .values_mut()
                            .filter(|ps| ps.cursor.is_before(&preprocessor_cursor))
                        {
                            processor_state.cursor = preprocessor_cursor.clone();
                            if processor_state.processes_clip(clip_id) {
                                processor_state.processor.end_clip(clip_id);
                            }
                        }
                    }
                    Event::Chunk(clip_id, chunk_index) => {
                        let clip = new_document.clips.get(&clip_id).unwrap();
                        let chunk = clip.chunks.get(chunk_index).unwrap();

                        // Serial by design: `process_chunk` only queues bytes,
                        // while every submit and blocking readback is serial
                        // in `flush`. The pool added contention, not throughput.
                        for processor_state in processors.values_mut() {
                            if processor_state.cursor.is_before(&preprocessor_cursor) {
                                processor_state.cursor = preprocessor_cursor.clone();
                                if processor_state.processes_clip(clip_id) {
                                    processor_state.processor.process_chunk(
                                        clip_id,
                                        chunk_index,
                                        chunk.as_ref(),
                                    );
                                }
                            }
                        }
                        chunks_since_flush += 1;
                    }
                }

                if chunks_since_flush >= FLUSH_EVERY_CHUNKS {
                    chunks_since_flush = 0;
                    if epoch.current() == msg_epoch {
                        for processor_state in processors.values_mut() {
                            processor_state.processor.flush();
                        }
                    }
                }

                // Check for interrupting messages
                if let Ok(new_msg) = child_thread_receiver.try_recv() {
                    // Flushing submits and blocks on queued GPU work
                    // (`ClipProcessor::process_chunk` also flushes when it
                    // reaches `MAX_PENDING_CHUNKS`, and a caught-up pass does
                    // a blocking readback). Only do that when the live epoch
                    // still matches the pass being processed; if an
                    // invalidation landed after the queued message was sent,
                    // this work is stale and must be dropped.
                    if epoch.current() == msg_epoch {
                        for processor_state in processors.values_mut() {
                            processor_state.processor.flush();
                        }
                    }
                    // This pass stops here, so any new-processor catch-up it
                    // still owed must be replayed by a later live snapshot.
                    restart_owed |= any_processor_ahead(&preprocessor_cursor, &processors);
                    msg = new_msg;
                    // Continue outer loop to handle new message
                    continue 'interrupted;
                }
            }

            // Caught up: submit and read back queued GPU work, unless the
            // results were invalidated while this pass was running.
            if epoch.current() == msg_epoch {
                for processor_state in processors.values_mut() {
                    processor_state.processor.flush();
                }
                // Publish caught-up positions only after the flush, so a waiter
                // observing idle also observes that queued GPU work is done.
                let positions = processors
                    .iter()
                    .map(|(instance_id, state)| {
                        (*instance_id, state.cursor.processed_ends(&prev_document))
                    })
                    .collect();
                if let Ok(mut progress) = progress.lock()
                    && msg_generation >= progress.generation
                {
                    progress.generation = msg_generation;
                    progress.positions = positions;
                }
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::{Chunk, Clip},
        hardware::RawIqSamples,
        processor::{SpecificProcessorParameters, fm::FmProcessorParameters},
    };
    use num_complex::Complex;
    use std::sync::{Arc, Mutex};
    use std::thread::spawn;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum MockCall {
        Reset,
        Start(ClipId),
        Chunk(ClipId, isize),
        End(ClipId),
    }

    struct MockProcessor {
        calls: Arc<Mutex<Vec<MockCall>>>,
    }

    impl Processor for MockProcessor {
        fn reset(&mut self) {
            self.calls.lock().unwrap().push(MockCall::Reset);
        }

        fn start_clip(&mut self, clip_id: ClipId, _descriptor: &ClipDescriptor) {
            self.calls.lock().unwrap().push(MockCall::Start(clip_id));
        }

        fn process_chunk(&mut self, clip_id: ClipId, index: isize, _data: &RawIqSamples) {
            self.calls
                .lock()
                .unwrap()
                .push(MockCall::Chunk(clip_id, index));
        }

        fn end_clip(&mut self, clip_id: ClipId) {
            self.calls.lock().unwrap().push(MockCall::End(clip_id));
        }
    }

    fn mock() -> (Arc<Mutex<Vec<MockCall>>>, Box<dyn Processor>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            calls.clone(),
            Box::new(MockProcessor {
                calls: calls.clone(),
            }),
        )
    }

    fn test_document() -> Document {
        let mut document = Document::new();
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
                chunks.push_back(Chunk::new(RawIqSamples::CF32(samples)));
            }
            document
                .clips
                .insert(clip_id, Arc::new(Clip { descriptor, chunks }));
        }
        document
    }

    #[test]
    fn cursor_reports_processed_ends_and_positions_cover_targets() {
        let mut document = test_document();
        let mut cursor = Cursor::start_of_document(&document);
        assert_eq!(cursor.processed_ends(&document)[&1], 0);
        assert_eq!(cursor.processed_ends(&document)[&2], 0);

        // Process every available chunk of both clips.
        while cursor.advance(&document, &BTreeSet::new()).is_some() {}
        let ends = cursor.processed_ends(&document);
        assert_eq!(ends[&1], 2);
        assert_eq!(ends[&2], 2);

        // A target captured at the current end indices is covered, while a
        // later (growing, live) clip end is not.
        let mut target = BTreeMap::new();
        target.insert(1, 2);
        target.insert(2, 2);
        assert!(positions_cover(&ends, &target));
        target.insert(2, 3);
        assert!(!positions_cover(&ends, &target));

        // Expiry moves the start index forward; a `Before` cursor reports the
        // new start rather than a stale index.
        let clip = Arc::make_mut(document.clips.get_mut(&1).unwrap());
        clip.chunks.pop_front();
        cursor = Cursor::start_of_document(&document);
        assert_eq!(cursor.processed_ends(&document)[&1], 1);
    }

    fn process_message(
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<(ProcessorInstanceId, Option<ClipId>, Box<dyn Processor>)>,
        document: Document,
    ) -> ProcessingInputMessage {
        process_message_at_epoch(removed_processors, new_processors, document, 0)
    }

    fn process_message_at_epoch(
        removed_processors: Vec<ProcessorInstanceId>,
        new_processors: Vec<(ProcessorInstanceId, Option<ClipId>, Box<dyn Processor>)>,
        document: Document,
        epoch: u64,
    ) -> ProcessingInputMessage {
        ProcessingInputMessage::Process {
            removed_processors,
            new_processors,
            document,
            active_clips: BTreeSet::new(),
            epoch,
            generation: 0,
        }
    }

    /// Run the processing thread over `messages`, then disconnect and join.
    fn run_messages(messages: Vec<ProcessingInputMessage>) {
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let epoch = ProcessingEpoch::default();
        let progress = Arc::new(Mutex::new(WorkerProgress::default()));
        let handle = spawn(move || processing_thread_loop(receiver, epoch, progress));
        for message in messages {
            sender.send(message).unwrap();
        }
        drop(sender);
        handle.join().unwrap();
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RecordedCall {
        Reset,
        Start(ClipId),
        Chunk(ClipId, isize),
        End(ClipId),
        Flush,
    }

    /// Processor that records every call and can bump the processing epoch
    /// from inside `process_chunk`, simulating an owner-side invalidation that
    /// lands while a catch-up pass is running.
    struct RecordingProcessor {
        calls: Arc<Mutex<Vec<RecordedCall>>>,
        epoch: Option<ProcessingEpoch>,
        bump_on_chunk: usize,
        chunks_seen: usize,
        bumped_tx: Option<Sender<()>>,
        /// Signals once when the worker flushes, so a test can tell a pass has
        /// fully completed before sending the next snapshot.
        flushed_tx: Option<Sender<()>>,
        /// Queues another snapshot from inside the bumping `process_chunk`, so
        /// it is guaranteed to be waiting when the worker checks for an
        /// interrupting message after that chunk.
        queued_msg: Option<(Sender<ProcessingInputMessage>, ProcessingInputMessage)>,
    }

    impl RecordingProcessor {
        fn new(calls: Arc<Mutex<Vec<RecordedCall>>>) -> Self {
            RecordingProcessor {
                calls,
                epoch: None,
                bump_on_chunk: 0,
                chunks_seen: 0,
                bumped_tx: None,
                flushed_tx: None,
                queued_msg: None,
            }
        }

        fn record(&self, call: RecordedCall) {
            self.calls.lock().unwrap().push(call);
        }
    }

    impl Processor for RecordingProcessor {
        fn reset(&mut self) {
            self.record(RecordedCall::Reset);
        }

        fn start_clip(&mut self, clip_id: ClipId, _descriptor: &ClipDescriptor) {
            self.record(RecordedCall::Start(clip_id));
        }

        fn process_chunk(&mut self, clip_id: ClipId, index: isize, _data: &RawIqSamples) {
            self.chunks_seen += 1;
            self.record(RecordedCall::Chunk(clip_id, index));
            if self.chunks_seen == self.bump_on_chunk {
                if let Some(epoch) = self.epoch.clone() {
                    epoch.bump();
                }
                // Queue before signalling: the test waiting on `bumped_tx`
                // then knows the interrupting snapshot is already enqueued.
                if let Some((tx, msg)) = self.queued_msg.take() {
                    tx.send(msg).ok();
                }
                if let Some(tx) = self.bumped_tx.take() {
                    tx.send(()).ok();
                }
            }
        }

        fn flush(&mut self) {
            self.record(RecordedCall::Flush);
            if let Some(tx) = self.flushed_tx.take() {
                tx.send(()).ok();
            }
        }

        fn end_clip(&mut self, clip_id: ClipId) {
            self.record(RecordedCall::End(clip_id));
        }
    }

    fn changed_descriptor_clip(document: &mut Document, clip_id: ClipId) {
        let clip = Arc::make_mut(document.clips.get_mut(&clip_id).unwrap());
        clip.descriptor.sample_rate *= 0.5;
    }

    /// Drag a clip later in time without changing its chunk data.
    fn moved_later_clip(document: &mut Document, clip_id: ClipId, reference_time: f64) {
        let clip = Arc::make_mut(document.clips.get_mut(&clip_id).unwrap());
        clip.descriptor.reference_time = reference_time;
    }

    #[test]
    fn invalidation_stops_stale_pass_without_flushing_and_restarts() {
        let epoch = ProcessingEpoch::default();
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let worker_epoch = epoch.clone();
        let handle = spawn(move || {
            processing_thread_loop(
                receiver,
                worker_epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });

        let calls = Arc::new(Mutex::new(Vec::new()));
        let (bumped_tx, bumped_rx) = channel::<()>();
        let mut processor = RecordingProcessor::new(calls.clone());
        processor.epoch = Some(epoch.clone());
        processor.bump_on_chunk = 1;
        processor.bumped_tx = Some(bumped_tx);

        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(0, None, Box::new(processor))],
                test_document(),
                epoch.current(),
            ))
            .unwrap();

        // Wait until the processor has invalidated mid-pass. The new snapshot
        // is deliberately not queued yet, so the worker must observe the
        // epoch bump on its own and stop.
        bumped_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("processor should signal the invalidation");

        // The new document modifies clip 1, which invalidates the cursor and
        // forces a full restart.
        let mut changed = test_document();
        changed_descriptor_clip(&mut changed, 1);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![],
                changed,
                epoch.current(),
            ))
            .unwrap();
        drop(sender);
        handle.join().unwrap();

        let calls = calls.lock().unwrap();
        let reset_at = calls
            .iter()
            .position(|call| *call == RecordedCall::Reset)
            .expect("the changed document must reset processors");

        // The stale pass stopped after its first chunk: the second chunk of
        // clip 1 and all of clip 2 were never processed, and nothing was
        // flushed after the invalidation.
        assert_eq!(
            &calls[..reset_at],
            &[RecordedCall::Start(1), RecordedCall::Chunk(1, 0)],
            "stale work must be dropped, not processed or flushed"
        );

        // The restarted pass replays the whole final document.
        assert_eq!(
            &calls[reset_at + 1..],
            &[
                RecordedCall::Start(1),
                RecordedCall::Chunk(1, 0),
                RecordedCall::Chunk(1, 1),
                RecordedCall::End(1),
                RecordedCall::Start(2),
                RecordedCall::Chunk(2, 0),
                RecordedCall::Chunk(2, 1),
                RecordedCall::End(2),
                RecordedCall::Flush,
            ]
        );
    }

    #[test]
    fn stale_snapshot_is_skipped_but_processor_lifecycle_is_applied() {
        let epoch = ProcessingEpoch::default();
        // Simulate the owner bumping the epoch before either snapshot reaches
        // the worker: both queued snapshots are stale.
        epoch.bump();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let processor = RecordingProcessor::new(calls.clone());

        let mut changed = test_document();
        changed.clips.remove(&2);
        let messages = vec![
            process_message_at_epoch(
                vec![],
                vec![(0, None, Box::new(processor))],
                test_document(),
                0,
            ),
            process_message_at_epoch(vec![], vec![], changed, epoch.current()),
        ];
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let worker_epoch = epoch.clone();
        let handle = spawn(move || {
            processing_thread_loop(
                receiver,
                worker_epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });
        for message in messages {
            sender.send(message).unwrap();
        }
        drop(sender);
        handle.join().unwrap();

        // The stale snapshot's clip 2 must never be processed, while the
        // processor added by that snapshot still exists for the newest one.
        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                RecordedCall::Start(1),
                RecordedCall::Chunk(1, 0),
                RecordedCall::Chunk(1, 1),
                RecordedCall::End(1),
                RecordedCall::Flush,
            ]
        );
    }

    #[test]
    fn stale_snapshot_that_adds_processor_restarts_existing_processors() {
        let epoch = ProcessingEpoch::default();
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let worker_epoch = epoch.clone();
        let handle = spawn(move || {
            processing_thread_loop(
                receiver,
                worker_epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });

        // Let an existing processor finish the original document first.
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (flushed_tx, flushed_rx) = channel::<()>();
        let mut existing = RecordingProcessor::new(calls.clone());
        existing.flushed_tx = Some(flushed_tx);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(0, None, Box::new(existing))],
                test_document(),
                epoch.current(),
            ))
            .unwrap();
        flushed_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the existing processor should finish the original document");

        // The owner invalidates, then queues a stale snapshot that adds a
        // processor followed by a live snapshot that drags clip 1 later. The
        // stale snapshot resets the shared cursor but never runs its catch-up
        // pass, so the live snapshot must not trust the shared cursor.
        epoch.bump();
        let mut moved = test_document();
        moved_later_clip(&mut moved, 1, 20.0);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(
                    1,
                    None,
                    Box::new(RecordingProcessor::new(Arc::new(Mutex::new(Vec::new())))),
                )],
                test_document(),
                0,
            ))
            .unwrap();
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![],
                moved,
                epoch.current(),
            ))
            .unwrap();
        drop(sender);
        handle.join().unwrap();

        let calls = calls.lock().unwrap();
        let reset_at = calls
            .iter()
            .rposition(|call| *call == RecordedCall::Reset)
            .expect("the existing processor must reset after the stale add");

        // The pre-restart document was fully processed; the reset discards it,
        // and the restarted pass replays the final document from the start.
        assert!(calls[..reset_at].contains(&RecordedCall::Chunk(1, 0)));
        assert_eq!(
            &calls[reset_at + 1..],
            &[
                // Clip 1 moved later, so clip 2 is now first.
                RecordedCall::Start(2),
                RecordedCall::Chunk(2, 0),
                RecordedCall::Chunk(2, 1),
                RecordedCall::End(2),
                RecordedCall::Start(1),
                RecordedCall::Chunk(1, 0),
                RecordedCall::Chunk(1, 1),
                RecordedCall::End(1),
                RecordedCall::Flush,
            ]
        );
    }

    #[test]
    fn epoch_change_during_new_processor_catch_up_forces_restart() {
        let epoch = ProcessingEpoch::default();
        let (sender, receiver) = channel::<ProcessingInputMessage>();
        let worker_epoch = epoch.clone();
        let handle = spawn(move || {
            processing_thread_loop(
                receiver,
                worker_epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });

        // Let an existing processor finish the original document first.
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (flushed_tx, flushed_rx) = channel::<()>();
        let mut existing = RecordingProcessor::new(calls.clone());
        existing.flushed_tx = Some(flushed_tx);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(0, None, Box::new(existing))],
                test_document(),
                epoch.current(),
            ))
            .unwrap();
        flushed_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the existing processor should finish the original document");

        // Adding a processor starts a catch-up pass; the added processor
        // invalidates after clip 1's first chunk, which abandons that pass
        // before the shared cursor reaches clip 2.
        let (bumped_tx, bumped_rx) = channel::<()>();
        let mut added = RecordingProcessor::new(Arc::new(Mutex::new(Vec::new())));
        added.epoch = Some(epoch.clone());
        added.bump_on_chunk = 1;
        added.bumped_tx = Some(bumped_tx);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(1, None, Box::new(added))],
                test_document(),
                epoch.current(),
            ))
            .unwrap();
        bumped_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the added processor should start its catch-up pass");

        // Drag clip 2 later. The shared cursor is still before clip 2, so the
        // existing processor's stale history is only discarded by the forced
        // restart.
        let mut moved = test_document();
        moved_later_clip(&mut moved, 2, 20.0);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![],
                moved,
                epoch.current(),
            ))
            .unwrap();
        drop(sender);
        handle.join().unwrap();

        let calls = calls.lock().unwrap();
        let reset_at = calls
            .iter()
            .rposition(|call| *call == RecordedCall::Reset)
            .expect("the abandoned catch-up pass must restart the existing processor");
        assert_eq!(
            &calls[reset_at + 1..],
            &[
                RecordedCall::Start(1),
                RecordedCall::Chunk(1, 0),
                RecordedCall::Chunk(1, 1),
                RecordedCall::End(1),
                RecordedCall::Start(2),
                RecordedCall::Chunk(2, 0),
                RecordedCall::Chunk(2, 1),
                RecordedCall::End(2),
                RecordedCall::Flush,
            ]
        );
    }

    #[test]
    fn interrupt_flush_is_skipped_when_live_epoch_moved() {
        let epoch = ProcessingEpoch::default();
        let (sender, receiver) = channel::<ProcessingInputMessage>();

        // Queue the first snapshot, then have its processor queue a
        // same-epoch snapshot while it bumps the epoch from its first chunk.
        // That makes the second snapshot stale by the time the worker checks
        // `try_recv` after the chunk.
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (bumped_tx, bumped_rx) = channel::<()>();
        let mut processor = RecordingProcessor::new(calls.clone());
        processor.epoch = Some(epoch.clone());
        processor.bump_on_chunk = 1;
        processor.bumped_tx = Some(bumped_tx);
        processor.queued_msg = Some((
            sender.clone(),
            process_message_at_epoch(vec![], vec![], test_document(), epoch.current()),
        ));
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![(0, None, Box::new(processor))],
                test_document(),
                epoch.current(),
            ))
            .unwrap();

        let worker_epoch = epoch.clone();
        let handle = spawn(move || {
            processing_thread_loop(
                receiver,
                worker_epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });
        bumped_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the first pass should invalidate mid-chunk");

        // The restarted pass must run from the new epoch's document.
        let mut changed = test_document();
        changed_descriptor_clip(&mut changed, 1);
        sender
            .send(process_message_at_epoch(
                vec![],
                vec![],
                changed,
                epoch.current(),
            ))
            .unwrap();
        drop(sender);
        handle.join().unwrap();

        let calls = calls.lock().unwrap();
        let reset_at = calls
            .iter()
            .position(|call| *call == RecordedCall::Reset)
            .expect("the changed document must reset the processor");
        assert_eq!(
            &calls[..reset_at],
            &[RecordedCall::Start(1), RecordedCall::Chunk(1, 0)],
            "an invalidated pass must not flush its stale GPU work"
        );
        assert_eq!(
            &calls[reset_at + 1..],
            &[
                RecordedCall::Start(1),
                RecordedCall::Chunk(1, 0),
                RecordedCall::Chunk(1, 1),
                RecordedCall::End(1),
                RecordedCall::Start(2),
                RecordedCall::Chunk(2, 0),
                RecordedCall::Chunk(2, 1),
                RecordedCall::End(2),
                RecordedCall::Flush,
            ]
        );
    }

    #[test]
    fn invalidation_predicate_ignores_valid_changes_and_accepts_invalidating_ones() {
        let base = test_document();

        assert!(!document_invalidates_processing(
            &Document::new(),
            &Document::new()
        ));

        // Appending to a recording clip is a continuation and preserves
        // current behavior.
        let mut appended = base.clone();
        let clip = Arc::make_mut(appended.clips.get_mut(&1).unwrap());
        clip.chunks.push_back(Chunk::new(RawIqSamples::CF32(
            vec![Complex::new(1.0, 0.0); clip.descriptor.chunk_size].into_boxed_slice(),
        )));
        assert!(!document_invalidates_processing(&base, &appended));

        // A name-only clip change does not affect processed history.
        let mut renamed = base.clone();
        Arc::make_mut(renamed.clips.get_mut(&1).unwrap())
            .descriptor
            .name = "Renamed".to_string();
        assert!(!document_invalidates_processing(&base, &renamed));

        // A descriptor change invalidates.
        let mut changed = base.clone();
        changed_descriptor_clip(&mut changed, 1);
        assert!(document_invalidates_processing(&base, &changed));

        // Removing or adding a clip invalidates.
        let mut removed = base.clone();
        removed.clips.remove(&2);
        assert!(document_invalidates_processing(&base, &removed));
        let mut added = base.clone();
        added.clips.insert(3, base.clips[&1].clone());
        assert!(document_invalidates_processing(&base, &added));

        // Processor changes invalidate unless they are name-only.
        let mut with_processor = base.clone();
        with_processor.processors.insert(7, parameters(None));
        assert!(document_invalidates_processing(&base, &with_processor));
        let mut renamed_processor = with_processor.clone();
        renamed_processor.processors.get_mut(&7).unwrap().name = "Renamed".to_string();
        assert!(!document_invalidates_processing(
            &with_processor,
            &renamed_processor
        ));
        let mut disabled = with_processor.clone();
        disabled.processors.get_mut(&7).unwrap().enabled = false;
        assert!(document_invalidates_processing(&with_processor, &disabled));
    }

    #[test]
    fn none_association_dispatches_every_clip_in_time_order() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, None, processor)],
            test_document(),
        )]);

        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                MockCall::Start(1),
                MockCall::Chunk(1, 0),
                MockCall::Chunk(1, 1),
                MockCall::End(1),
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    #[test]
    fn association_dispatches_only_the_associated_clip() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, Some(2), processor)],
            test_document(),
        )]);

        assert_eq!(
            *calls.lock().unwrap(),
            vec![
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    #[test]
    fn missing_association_dispatches_nothing() {
        let (calls, processor) = mock();
        run_messages(vec![process_message(
            vec![],
            vec![(0, Some(99), processor)],
            test_document(),
        )]);

        assert!(
            calls.lock().unwrap().is_empty(),
            "a missing association must not fall back to other clips"
        );
    }

    #[test]
    fn recreated_processor_starts_associated_clip_from_the_beginning() {
        let (first_calls, first) = mock();
        let (second_calls, second) = mock();
        let document = test_document();
        run_messages(vec![
            process_message(vec![], vec![(0, None, first)], document.clone()),
            // Changing the association recreates the instance; the new
            // instance must replay the associated clip from its first chunk.
            process_message(vec![0], vec![(1, Some(2), second)], document),
        ]);

        assert!(!first_calls.lock().unwrap().is_empty());
        assert_eq!(
            *second_calls.lock().unwrap(),
            vec![
                MockCall::Start(2),
                MockCall::Chunk(2, 0),
                MockCall::Chunk(2, 1),
                MockCall::End(2),
            ]
        );
    }

    fn parameters(associated_clip: Option<ClipId>) -> ProcessorParameters {
        ProcessorParameters {
            name: "FM Demodulator 1".to_string(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(FmProcessorParameters::default()),
            associated_clip,
        }
    }

    #[test]
    fn associated_clip_change_requires_recreation() {
        let all = parameters(None);
        let clip_one = parameters(Some(1));
        assert!(parameters_require_recreation(&all, &clip_one));
        assert!(parameters_require_recreation(
            &clip_one,
            &parameters(Some(2))
        ));
        assert!(!parameters_require_recreation(&clip_one, &clip_one));
    }

    #[test]
    fn name_and_enabled_changes_do_not_require_recreation() {
        let original = parameters(Some(1));
        let mut renamed = original.clone();
        renamed.name = "Renamed".to_string();
        assert!(!parameters_require_recreation(&original, &renamed));

        let mut disabled = original.clone();
        disabled.enabled = false;
        assert!(!parameters_require_recreation(&original, &disabled));
    }

    /// Poll a worker connection until it reports a failure.
    fn wait_for_failure(worker: &mut WorkerConnection) -> AnalysisError {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let AnalysisStatus::Failed(error) = worker.status() {
                return error;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "worker did not report a failure"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn live_worker_accepts_messages() {
        let epoch = ProcessingEpoch::default();
        let mut worker = WorkerConnection::spawn(move |receiver| {
            processing_thread_loop(
                receiver,
                epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });
        worker
            .send(process_message(vec![], vec![], Document::new()))
            .expect("a live worker must accept messages");
        assert_eq!(worker.status(), AnalysisStatus::Running);
    }

    #[test]
    fn send_after_worker_panic_returns_an_error_instead_of_panicking() {
        let mut worker = WorkerConnection::spawn(|_receiver| panic!("processor exploded"));
        let error = wait_for_failure(&mut worker);
        assert_eq!(
            error,
            AnalysisError::WorkerPanicked {
                message: "processor exploded".to_string()
            }
        );

        // The owner's next send must not panic and must surface the original
        // panic rather than a SendError.
        let result = worker.send(process_message(vec![], vec![], Document::new()));
        assert_eq!(result, Err(error));
        assert!(matches!(worker.status(), AnalysisStatus::Failed(_)));
    }

    #[test]
    fn processing_thread_assertion_is_surfaced_without_panicking_the_owner() {
        let epoch = ProcessingEpoch::default();
        let mut worker = WorkerConnection::spawn(move |receiver| {
            processing_thread_loop(
                receiver,
                epoch,
                Arc::new(Mutex::new(WorkerProgress::default())),
            )
        });

        // Seed the worker with an empty document, then send an expiry that
        // adds clips. That trips the worker's internal assertion.
        worker
            .send(process_message(vec![], vec![], Document::new()))
            .unwrap();
        worker
            .send(ProcessingInputMessage::ProcessExpiry {
                document: test_document(),
                epoch: 0,
                generation: 0,
            })
            .unwrap();

        let error = wait_for_failure(&mut worker);
        match error {
            AnalysisError::WorkerPanicked { ref message } => assert!(
                message.contains("added clips"),
                "expected the worker assertion message, got {message:?}"
            ),
            other => panic!("expected WorkerPanicked, got {other:?}"),
        }

        // A later owner send is an ordinary error, not a panic.
        let result = worker.send(ProcessingInputMessage::ProcessExpiry {
            document: Document::new(),
            epoch: 0,
            generation: 0,
        });
        assert!(result.is_err());
    }

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr analysis worker test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    #[test]
    fn core_tick_survives_a_dead_worker_and_reports_it() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping analysis worker death test");
            return;
        };

        let mut analysis = Analysis::new(device, queue);
        // Panic the worker by sending an expiry that adds clips. The send may
        // race with the panic, so keep going until the failure is observed.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let error = loop {
            match analysis.process_expiry(&test_document(), 0.0, 0) {
                Ok(()) => {
                    assert!(std::time::Instant::now() < deadline, "worker did not die");
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => break error,
            }
        };
        assert!(matches!(error, AnalysisError::WorkerPanicked { .. }));

        // The core tick must stay alive and surface the failure.
        let mut core =
            crate::core::Core::new(crate::core::AppMode::Headless, None, Some(analysis), None);
        core.tick();

        let reported = core
            .last_analysis_error
            .as_ref()
            .expect("the core must record the dead worker");
        assert!(matches!(reported, AnalysisError::WorkerPanicked { .. }));
        assert_eq!(core.app_status_json()["analysis"]["status"], "failed");
    }
}
