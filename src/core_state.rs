//! Centralized application state behind one mutex.
//!
//! [`CoreState`] is the authoritative owner of the document, immutable chunk
//! repository, undo/redo snapshots, playback and recording state, hardware
//! status, derived spectrogram and processor-work data, processor histories,
//! derived ADS-B aircraft state, and meter readings. Processor histories live
//! directly in [`CoreState`] and are accessed through [`SharedState::with_history`];
//! the UI takes the same state lock to draw them. UI threads snapshot what a
//! frame needs under a brief lock, the core runtime mutates committed state
//! through the same lock and does GPU work outside it, and the spectrogram
//! handoff store holds only the latest rows per clip so stale generations and
//! overlapping batches are discarded in place.
//!

use crate::{
    aircraft::AircraftState,
    batch::IqFormat,
    chunked_deque::ChunkedDeque,
    document::{
        Chunk, ChunkId, ChunkRepository, Clip, ClipData, ClipDescriptor, ClipDirection, ClipId,
        Document, DocumentId, LoadError, ProcessorId, RecordingId, RecordingUpdateError, SaveError,
        StoredDocument, validate_clip_descriptor, validate_stored_for_device,
        write_stored_document,
    },
    hardware::{HardwareStatus, ReceiveStreamDescriptor, StreamId},
    history::DocumentHistory,
    processor::{ProcessorEntry, ProcessorHistory, ProcessorParameters},
    receive_meter::MeterReading,
    spectrogram_config::{SpectrogramTargets, resolve_for_device},
    spectrogram_pipeline::{SpectrogramBatch, SpectrogramViewMeta},
};
use chrono::{DateTime, Utc};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex, MutexGuard},
};
use wgpu::{Device, Queue};

/// Active playback/recording action. Recording references a plain
/// recording id; recording liveness is determined by [`CoreState::recordings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackAction {
    Play,
    Record(RecordingId),
    PlayAndRecord(RecordingId),
}

impl PlaybackAction {
    pub fn recording_id(self) -> Option<RecordingId> {
        match self {
            PlaybackAction::Play => None,
            PlaybackAction::Record(id) | PlaybackAction::PlayAndRecord(id) => Some(id),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaybackState {
    pub r#loop: bool,
    pub action: PlaybackAction,
}

/// Continuous/loop transport settings driven by the coordinator timer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TransportSettings {
    pub loop_active: bool,
    pub retain_seconds: f64,
}

/// One live recording session.
#[derive(Clone, Debug)]
pub struct RecordingState {
    pub wall_clock_start_time: DateTime<Utc>,
    pub document_start_time: f64,
    pub stream_to_clip: BTreeMap<StreamId, ClipId>,
}

/// Monotonic runtime id allocator. IDs are never reused within a process;
/// replacing a document allocates a fresh document id while clip, processor,
/// chunk, and recording counters continue.
#[derive(Debug)]
pub struct CoreIdAllocator {
    next_document: DocumentId,
    next_clip: ClipId,
    next_processor: ProcessorId,
    next_chunk: ChunkId,
    next_recording: RecordingId,
    next_clip_name: usize,
}

impl Default for CoreIdAllocator {
    fn default() -> Self {
        Self {
            next_document: 1,
            next_clip: 0,
            next_processor: 1,
            next_chunk: 0,
            next_recording: 0,
            next_clip_name: 1,
        }
    }
}

impl CoreIdAllocator {
    pub fn new_document(&mut self) -> DocumentId {
        let id = self.next_document;
        self.next_document = self
            .next_document
            .checked_add(1)
            .expect("document id overflow");
        id
    }

    pub fn clip(&mut self) -> ClipId {
        let id = self.next_clip;
        self.next_clip = self.next_clip.checked_add(1).expect("clip id overflow");
        id
    }

    pub fn processor(&mut self) -> ProcessorId {
        let id = self.next_processor;
        self.next_processor = self
            .next_processor
            .checked_add(1)
            .expect("processor id overflow");
        id
    }

    pub fn chunk(&mut self) -> ChunkId {
        let id = self.next_chunk;
        self.next_chunk = self.next_chunk.checked_add(1).expect("chunk id overflow");
        id
    }

    pub fn recording(&mut self) -> RecordingId {
        let id = self.next_recording;
        self.next_recording = self
            .next_recording
            .checked_add(1)
            .expect("recording id overflow");
        id
    }

    pub fn clip_name(&mut self) -> Option<String> {
        let current = self.next_clip_name;
        let next = current.checked_add(1)?;
        self.next_clip_name = next;
        Some(format!("Clip {current}"))
    }

    pub fn note_loaded_clip_name(&mut self, name: &str) {
        if let Some(number) = name
            .strip_prefix("Clip ")
            .and_then(|value| value.parse::<usize>().ok())
        {
            let next = number.saturating_add(1);
            // Named clips from a loaded file must not collide with future
            // generated names; the allocator starts at one past the largest
            // parsed number seen during the load.
            if self.next_clip_name < next {
                self.next_clip_name = next;
            }
        }
    }
}

/// Per-processor history entry in central state, protected by the shared
/// state lock alongside the document and derived work.
pub struct ProcessorHistorySlot {
    pub history: Box<dyn ProcessorHistory>,
    /// Bumped whenever the processor is removed/recreated so the UI can
    /// discard stale per-instance view state.
    pub instance_id: usize,
}

/// Stage of one processor attached to a clip's processor stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessorAttachment {
    pub processing_version: u64,
    pub replay_pending: bool,
    pub ended: bool,
}

/// Completed processor-stream work for one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessorClipWork {
    pub clip_processing_descriptor_version: u64,
    pub clip_content_version: u64,
    pub stream_start_index: isize,
    pub stream_start_sample: i128,
    pub next_sample: i128,
    pub processed_samples: u64,
    pub finished: bool,
    pub processed_end_chunk: isize,
    pub attachments: BTreeMap<ProcessorId, ProcessorAttachment>,
}

/// Completed spectrogram-stream work for one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectrogramClipWork {
    pub clip_spectrogram_descriptor_version: u64,
    pub clip_content_version: u64,
    pub stream_start_index: isize,
    pub stream_start_sample: i128,
    pub next_sample: i128,
    pub processed_samples: u64,
    pub finished: bool,
}

/// A chunk appended to a live recording clip by the coordinator.
#[derive(Clone, Debug)]
pub struct RecordedChunk {
    pub stream_id: StreamId,
    pub time: DateTime<Utc>,
    pub chunk: Chunk,
}

/// Result of a localized clip mutation, returned after unlocking so GPU
/// buffers are dropped outside the state lock.
#[derive(Debug, Default)]
pub struct StateEffects {
    pub deferred_drops: Vec<Chunk>,
}

impl StateEffects {
    pub fn absorb(&mut self, mut other: StateEffects) {
        self.deferred_drops.append(&mut other.deferred_drops);
    }
}

/// Latest spectrogram row batches waiting for the UI to upload them.
///
/// Batches are stored per clip keyed by their first display row. A new
/// generation replaces the clip's older rows, and a batch covering rows that
/// already exist removes the overlapping entries, so memory stays bounded by
/// the clip's current spectrogram instead of growing while the UI is not
/// polling. [`Self::take_all`] moves the pending rows out of shared state in
/// one call; the UI uploads them to its own GPU outside the state lock.
#[derive(Default)]
pub struct SpectrogramBatchStore {
    clips: HashMap<ClipId, SpectrogramClipBatches>,
}

#[derive(Default)]
struct SpectrogramClipBatches {
    generation: u64,
    batches: BTreeMap<u64, SpectrogramBatch>,
}

impl SpectrogramBatchStore {
    pub fn insert(&mut self, batch: SpectrogramBatch) {
        let set = self
            .clips
            .entry(batch.clip_id)
            .or_insert_with(|| SpectrogramClipBatches {
                generation: batch.generation,
                batches: BTreeMap::new(),
            });
        if set.generation != batch.generation {
            set.generation = batch.generation;
            set.batches.clear();
        }
        let start = batch.first_row;
        let end = start.saturating_add(u64::from(batch.rows));
        let overlapping: Vec<u64> = set
            .batches
            .iter()
            .filter_map(|(&first_row, existing)| {
                let existing_end = first_row.saturating_add(u64::from(existing.rows));
                (first_row < end && start < existing_end).then_some(first_row)
            })
            .collect();
        for first_row in overlapping {
            set.batches.remove(&first_row);
        }
        set.batches.insert(start, batch);
    }

    pub fn remove_clip(&mut self, clip_id: ClipId) {
        self.clips.remove(&clip_id);
    }

    pub fn retain_clips(&mut self, mut keep: impl FnMut(ClipId) -> bool) {
        self.clips.retain(|clip_id, _| keep(*clip_id));
    }

    pub fn clear(&mut self) {
        self.clips.clear();
    }

    /// Move every pending batch out, ordered by clip and first row.
    pub fn take_all(&mut self) -> Vec<SpectrogramBatch> {
        let clips = std::mem::take(&mut self.clips);
        let mut ordered: Vec<(ClipId, BTreeMap<u64, SpectrogramBatch>)> = clips
            .into_iter()
            .map(|(clip_id, set)| (clip_id, set.batches))
            .collect();
        ordered.sort_by_key(|(clip_id, _)| *clip_id);
        let mut batches = Vec::new();
        for (_, set) in ordered {
            batches.extend(set.into_values());
        }
        batches
    }

    pub fn has_rows_for(&self, clip_id: ClipId) -> bool {
        self.clips
            .get(&clip_id)
            .is_some_and(|set| !set.batches.is_empty())
    }

    pub fn is_empty(&self) -> bool {
        self.clips.values().all(|set| set.batches.is_empty())
    }
}

/// Authoritative application state guarded by [`SharedState::state`].
pub struct CoreState {
    pub document_id: DocumentId,
    pub document: Document,
    pub chunks: ChunkRepository,
    pub history: DocumentHistory,
    pub ids: CoreIdAllocator,
    pub spectrogram_targets: SpectrogramTargets,
    pub max_storage_buffer_binding_size: u64,
    pub batch_target_ms: f64,
    pub processor_target_bin_width_hz: f64,
    pub transmit_buffer_size_ms: f64,
    pub playback: Option<PlaybackState>,
    pub playhead: f64,
    pub transport: TransportSettings,
    pub recordings: HashMap<RecordingId, RecordingState>,
    pub hardware_status: HardwareStatus,
    pub histories: HashMap<ProcessorId, ProcessorHistorySlot>,
    /// Aircraft derived from ADS-B processor output, shared with UI snapshots.
    pub aircraft: Arc<AircraftState>,
    pub next_history_instance: usize,
    pub processor_work: HashMap<ClipId, ProcessorClipWork>,
    pub spectrogram_work: HashMap<ClipId, SpectrogramClipWork>,
    pub spectrogram_views: HashMap<ClipId, Arc<SpectrogramViewMeta>>,
    pub spectrogram_batches: SpectrogramBatchStore,
    pub spectrogram_handoff: bool,
    pub meter_readings: BTreeMap<StreamId, MeterReading>,
    pub meter_enabled: bool,
    pub deferred_drops: Vec<Chunk>,
    /// Whether the core runtime has processor/spectrogram results left to
    /// calculate or feeds processors from a clip that may still receive
    /// samples.
    pub processing_busy: bool,
    /// Enabled processors with pending results or an unfinished input clip.
    pub busy_processors: BTreeSet<ProcessorId>,
    /// Smoothed fraction of recent core-thread time spent computing rather
    /// than waiting for the incoming command queue.
    pub core_utilization: f64,
}

impl CoreState {
    pub fn new(max_storage_buffer_binding_size: u64) -> Self {
        let mut ids = CoreIdAllocator::default();
        let document_id = ids.new_document();
        CoreState {
            document_id,
            document: Document::new(),
            chunks: ChunkRepository::new(),
            history: DocumentHistory::new(),
            ids,
            spectrogram_targets: SpectrogramTargets::default(),
            max_storage_buffer_binding_size,
            batch_target_ms: crate::preferences::DEFAULT_PROCESSING_BATCH_TARGET_MS,
            processor_target_bin_width_hz:
                crate::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
            transmit_buffer_size_ms: crate::preferences::DEFAULT_TRANSMIT_BUFFER_SIZE_MS,
            playback: None,
            playhead: 0.0,
            transport: TransportSettings::default(),
            recordings: HashMap::new(),
            hardware_status: HardwareStatus::default(),
            histories: HashMap::new(),
            aircraft: Arc::new(AircraftState::default()),
            next_history_instance: 1,
            processor_work: HashMap::new(),
            spectrogram_work: HashMap::new(),
            spectrogram_views: HashMap::new(),
            spectrogram_batches: SpectrogramBatchStore::default(),
            spectrogram_handoff: true,
            meter_readings: BTreeMap::new(),
            meter_enabled: false,
            deferred_drops: Vec::new(),
            processing_busy: false,
            busy_processors: BTreeSet::new(),
            core_utilization: 0.0,
        }
    }

    pub fn shared_chunk_count(&self) -> usize {
        self.chunks.chunk_count(self.document_id)
    }

    pub fn take_deferred_drops(&mut self) -> Vec<Chunk> {
        std::mem::take(&mut self.deferred_drops)
    }

    pub fn active_clips(&self) -> BTreeSet<ClipId> {
        self.recordings
            .values()
            .flat_map(|recording| recording.stream_to_clip.values().copied())
            .collect()
    }

    /// Latest document-time end of the clips belonging to active recordings.
    pub fn active_clip_extent(&self) -> Option<f64> {
        self.active_clips()
            .into_iter()
            .filter_map(|clip_id| self.document.clips.get(&clip_id))
            .map(|clip| clip.descriptor.time(clip.chunks.end_index() as f64))
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    pub fn is_recording(&self) -> bool {
        self.playback
            .as_ref()
            .is_some_and(|state| state.action.recording_id().is_some())
    }

    pub fn active_recording_id(&self) -> Option<RecordingId> {
        self.playback
            .as_ref()
            .and_then(|state| state.action.recording_id())
    }

    pub fn recording_clip_ids(&self, recording_id: RecordingId) -> Vec<ClipId> {
        self.recordings
            .get(&recording_id)
            .map(|recording| recording.stream_to_clip.values().copied().collect())
            .unwrap_or_default()
    }

    pub fn is_recording_known(&self, recording_id: RecordingId) -> bool {
        self.recordings.contains_key(&recording_id)
    }

    pub fn clip(&self, clip_id: ClipId) -> Option<&Clip> {
        self.document.clips.get(&clip_id)
    }

    pub fn processor(&self, processor_id: ProcessorId) -> Option<&ProcessorEntry> {
        self.document.processors.get(&processor_id)
    }

    /// Resolve a clip's chunk handles under the current state lock.
    pub fn resolve_clip(&self, clip_id: ClipId) -> Option<ClipData> {
        let clip = self.document.clips.get(&clip_id)?;
        let document_id = self.document_id;
        crate::document::resolve_clip(clip, |chunk_id| {
            self.chunks.get_cloned(document_id, chunk_id)
        })
    }

    /// Copy only the chunks intersecting `[start_index, end_index)` plus the
    /// metadata needed to execute one work item.
    pub fn clip_window(
        &self,
        clip_id: ClipId,
        first_chunk: isize,
        last_chunk: isize,
    ) -> Option<ClipWindow> {
        let clip = self.document.clips.get(&clip_id)?;
        let start = first_chunk.max(clip.chunks.start_index());
        let end = last_chunk.min(clip.chunks.end_index());
        let mut chunks = Vec::new();
        if start < end {
            for index in start..end {
                let chunk_id = *clip.chunks.get(index)?;
                let chunk = self.chunks.get_cloned(self.document_id, chunk_id)?;
                chunks.push((index, chunk));
            }
        }
        Some(ClipWindow {
            descriptor: clip.descriptor.clone(),
            start_index: clip.chunks.start_index(),
            end_index: clip.chunks.end_index(),
            chunks,
        })
    }

    /// Build a stored snapshot payload from the current document. The result
    /// holds metadata plus immutable chunk handles; GPU readbacks happen in
    /// [`SaveDocumentSnapshot::into_stored`] so callers can serialize outside
    /// the state lock.
    pub fn snapshot_for_save(&self) -> Result<SaveDocumentSnapshot, SaveError> {
        let mut clips = HashMap::new();
        for (clip_id, clip) in &self.document.clips {
            let mut chunk_ids = Vec::with_capacity(clip.chunks.len());
            let mut chunk_handles = Vec::with_capacity(clip.chunks.len());
            for chunk_id in clip.chunks.iter() {
                let chunk = self
                    .chunks
                    .get_cloned(self.document_id, *chunk_id)
                    .ok_or_else(|| {
                        SaveError::Gpu(format!(
                            "chunk {chunk_id} referenced by clip {clip_id} is missing"
                        ))
                    })?;
                chunk_ids.push(*chunk_id);
                chunk_handles.push(chunk);
            }
            clips.insert(
                *clip_id,
                SaveClipSnapshot {
                    descriptor: clip.descriptor.clone(),
                    start_index: clip.chunks.start_index(),
                    chunks: chunk_handles,
                },
            );
        }
        let processors = self
            .document
            .processors
            .iter()
            .map(|(id, entry)| (*id, entry.parameters.clone()))
            .collect();
        Ok(SaveDocumentSnapshot { clips, processors })
    }

    /// Synchronous test/helper save. Application saves go through
    /// `Core::save_document`, which moves GPU readback to the core thread;
    /// callers of this method must not hold the state lock.
    pub fn save_to_file(&self, path: &std::path::Path) -> Result<(), SaveError> {
        let snapshot = self.snapshot_for_save()?;
        let stored = snapshot.into_stored()?;
        write_stored_document(&stored, path)
    }

    /// Upload every unique chunk in `stored` to `device`/`queue`, returning a
    /// map keyed by stored chunk allocation id. Runs on the core thread's GPU
    /// outside the state lock.
    pub fn upload_stored_chunks(
        stored: &StoredDocument,
        device: &Device,
        queue: &Queue,
    ) -> HashMap<usize, Chunk> {
        let mut uploads = HashMap::new();
        for clip in stored.clips.values() {
            for stored_chunk in clip.chunks.iter() {
                let key = stored_chunk.allocation_id();
                if let std::collections::hash_map::Entry::Vacant(entry) = uploads.entry(key) {
                    let samples = stored_chunk.samples_arc();
                    entry.insert(Chunk::upload(device, queue, &samples));
                }
            }
        }
        uploads
    }

    /// Replace the whole document with loaded contents. Allocated IDs and
    /// names are fresh; runtime versions return to zero and derived state is
    /// rebuilt by engines after notification. Chunk GPU handles are supplied
    /// pre-uploaded by [`Self::upload_stored_chunks`] so no GPU work runs
    /// under the state lock.
    pub fn load_from_stored(
        &mut self,
        stored: StoredDocument,
        uploaded_chunks: Option<&HashMap<usize, Chunk>>,
    ) -> Result<StateEffects, LoadError> {
        let stored_clip_ids: std::collections::HashSet<ClipId> =
            stored.clips.keys().copied().collect();
        for (stored_clip_id, clip) in &stored.clips {
            validate_clip_descriptor(*stored_clip_id, &clip.descriptor)?;
        }
        validate_stored_for_device(&stored, self.max_storage_buffer_binding_size)?;
        if stored.clips.values().any(|clip| !clip.chunks.is_empty())
            && uploaded_chunks.is_none_or(HashMap::is_empty)
        {
            return Err(LoadError::GpuUnavailable);
        }
        for (processor_id, processor) in &stored.processors {
            for (field, value) in [
                ("start_time", processor.start_time),
                ("end_time", processor.end_time),
            ] {
                if let Some(value) = value
                    && !value.is_finite()
                {
                    return Err(LoadError::InvalidProcessorParameters {
                        processor_id: *processor_id,
                        field,
                        reason: "must be finite",
                    });
                }
            }
            if let Some(clip_id) = processor.associated_clip
                && !stored_clip_ids.contains(&clip_id)
            {
                return Err(LoadError::InvalidProcessorParameters {
                    processor_id: *processor_id,
                    field: "associated_clip",
                    reason: "references a missing clip",
                });
            }
        }

        let effects = self.clear_document_for_replacement();
        let document_id = self.ids.new_document();
        self.document_id = document_id;

        let mut clip_id_map = HashMap::new();
        let mut chunk_id_by_allocation: HashMap<usize, ChunkId> = HashMap::new();
        let mut new_document = Document::new();
        for (stored_clip_id, stored_clip) in stored.clips {
            self.ids.note_loaded_clip_name(&stored_clip.descriptor.name);
            let new_clip_id = self.ids.clip();
            clip_id_map.insert(stored_clip_id, new_clip_id);
            let mut clip = Clip::new(stored_clip.descriptor);
            clip.chunks = ChunkedDeque::starting_at(stored_clip.chunks.start_index());
            for stored_chunk in stored_clip.chunks.iter() {
                let key = stored_chunk.allocation_id();
                let chunk_id = match chunk_id_by_allocation.get(&key) {
                    Some(id) => *id,
                    None => {
                        let id = self.ids.chunk();
                        let chunk = uploaded_chunks
                            .and_then(|uploads| uploads.get(&key))
                            .cloned()
                            .ok_or(LoadError::GpuUnavailable)?;
                        self.chunks.insert(document_id, id, chunk);
                        chunk_id_by_allocation.insert(key, id);
                        id
                    }
                };
                clip.chunks.push_back(chunk_id);
            }
            new_document.clips.insert(new_clip_id, clip);
        }

        for (stored_processor_id, mut parameters) in stored.processors {
            if let Some(clip_id) = parameters.associated_clip {
                parameters.associated_clip = Some(*clip_id_map.get(&clip_id).ok_or(
                    LoadError::InvalidProcessorParameters {
                        processor_id: stored_processor_id,
                        field: "associated_clip",
                        reason: "references a missing clip",
                    },
                )?);
            }
            let processor_id = self.ids.processor();
            let entry = ProcessorEntry::new(parameters);
            if entry.enabled {
                let slot = self.make_history_slot(&entry);
                self.histories.insert(processor_id, slot);
            }
            new_document.processors.insert(processor_id, entry);
        }
        self.document = new_document;
        self.spectrogram_targets = SpectrogramTargets::default();
        Ok(effects)
    }

    /// Remove all current document-owned state, returning deferred drops.
    pub fn clear_document_for_replacement(&mut self) -> StateEffects {
        let old_id = self.document_id;
        let mut effects = StateEffects::default();
        effects
            .deferred_drops
            .extend(self.chunks.remove_document(old_id));
        effects.deferred_drops.append(&mut self.deferred_drops);
        self.document = Document::new();
        self.history.clear();
        self.recordings.clear();
        self.histories.clear();
        self.aircraft = Arc::new(AircraftState::default());
        self.processor_work.clear();
        self.spectrogram_work.clear();
        self.spectrogram_views.clear();
        self.spectrogram_batches.clear();
        self.meter_readings.clear();
        self.processing_busy = false;
        self.busy_processors.clear();
        self.playback = None;
        self.playhead = 0.0;
        self.transport = TransportSettings::default();
        effects
    }

    fn make_history_slot(&mut self, entry: &ProcessorEntry) -> ProcessorHistorySlot {
        let instance_id = self.next_history_instance;
        self.next_history_instance += 1;
        ProcessorHistorySlot {
            history: entry.parameters.specific_parameters.create_history(),
            instance_id,
        }
    }

    /// Add a processor with default history and return its fresh id.
    pub fn add_processor(&mut self, parameters: ProcessorParameters) -> ProcessorId {
        let processor_id = self.ids.processor();
        let entry = ProcessorEntry::new(parameters);
        if entry.enabled {
            let slot = self.make_history_slot(&entry);
            self.histories.insert(processor_id, slot);
        }
        self.document.processors.insert(processor_id, entry);
        processor_id
    }

    /// Replace processor parameters, returning whether anything changed and
    /// synchronously invalidating derived state on processing changes.
    pub fn set_processor_parameters(
        &mut self,
        processor_id: ProcessorId,
        parameters: ProcessorParameters,
    ) -> Option<StateEffects> {
        let entry = self.document.processors.get_mut(&processor_id)?;
        let old_version = entry.processing_version;
        if !entry.set_parameters(parameters) {
            return Some(StateEffects::default());
        }
        let processing_changed = entry.processing_version != old_version;
        let new_enabled = entry.enabled;
        let effects = StateEffects::default();
        if processing_changed {
            self.remove_aircraft_processor(processor_id);
            if new_enabled {
                let entry = self.document.processors.get(&processor_id).unwrap().clone();
                let slot = self.make_history_slot(&entry);
                self.histories.insert(processor_id, slot);
            } else {
                self.histories.remove(&processor_id);
            }
            for work in self.processor_work.values_mut() {
                work.attachments.remove(&processor_id);
            }
        }
        Some(effects)
    }

    pub fn remove_processor(&mut self, processor_id: ProcessorId) -> StateEffects {
        let effects = StateEffects::default();
        if self.document.processors.remove(&processor_id).is_some() {
            self.remove_aircraft_processor(processor_id);
            self.histories.remove(&processor_id);
            for work in self.processor_work.values_mut() {
                work.attachments.remove(&processor_id);
            }
        }
        effects
    }

    /// Snapshot a document for an edit precondition.
    pub fn record_undo_snapshot(&mut self) {
        self.history.record_before(self.document.clone());
    }

    pub fn undo_touches_transmit(&self) -> bool {
        self.history.undo_has_transmit_clips(&self.document)
    }

    pub fn redo_touches_transmit(&self) -> bool {
        self.history.redo_has_transmit_clips(&self.document)
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.history.undo(&self.document) else {
            return false;
        };
        let before = self.document.clone();
        self.document = previous;
        self.reconcile_after_replacement(before);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.history.redo(&self.document) else {
            return false;
        };
        let before = self.document.clone();
        self.document = next;
        self.reconcile_after_replacement(before);
        true
    }

    /// After an undo/redo snapshot replaces the document, drop histories and
    /// derived work for entities that vanished or whose content/processing
    /// mapping changed, keeping valid completed work for untouched clips.
    fn reconcile_after_replacement(&mut self, before: Document) {
        let old_clips = before.clips;
        let old_processors = before.processors;
        let replacements: Vec<(ProcessorId, ProcessorEntry)> = self
            .document
            .processors
            .iter()
            .filter_map(|(processor_id, entry)| {
                let needs_new_history = match old_processors.get(processor_id) {
                    Some(old) => {
                        old.processing_version != entry.processing_version
                            || old.associated_clip != entry.associated_clip
                            || old.enabled != entry.enabled
                            || old.start_time != entry.start_time
                            || old.end_time != entry.end_time
                            || old.specific_parameters != entry.specific_parameters
                    }
                    None => true,
                };
                (needs_new_history && entry.enabled).then(|| (*processor_id, entry.clone()))
            })
            .collect();
        let mut replaced_processors: HashSet<ProcessorId> = HashSet::new();
        for (processor_id, entry) in replacements {
            self.remove_aircraft_processor(processor_id);
            let slot = self.make_history_slot(&entry);
            self.histories.insert(processor_id, slot);
            replaced_processors.insert(processor_id);
        }
        let removed_processors: Vec<ProcessorId> = old_processors
            .keys()
            .copied()
            .filter(|processor_id| {
                self.document
                    .processors
                    .get(processor_id)
                    .is_none_or(|entry| !entry.enabled)
            })
            .collect();
        for processor_id in removed_processors {
            self.remove_aircraft_processor(processor_id);
        }
        self.histories
            .retain(|id, _| self.document.processors.get(id).is_some_and(|e| e.enabled));
        for work in self.processor_work.values_mut() {
            work.attachments.retain(|processor_id, _| {
                !replaced_processors.contains(processor_id)
                    && self.histories.contains_key(processor_id)
            });
        }

        let mut clear_histories_for: std::collections::HashSet<ClipId> =
            std::collections::HashSet::new();
        for (clip_id, old_clip) in &old_clips {
            let new_clip = self.document.clips.get(clip_id);
            let missing = new_clip.is_none();
            let content_changed =
                new_clip.is_some_and(|new| old_clip.versions.content != new.versions.content);
            let processing_changed = new_clip.is_some_and(|new| {
                old_clip.versions.processing_descriptor != new.versions.processing_descriptor
            });
            let spectrogram_changed = new_clip.is_some_and(|new| {
                old_clip.versions.spectrogram_descriptor != new.versions.spectrogram_descriptor
            });
            if missing || content_changed || processing_changed {
                self.processor_work.remove(clip_id);
                clear_histories_for.insert(*clip_id);
            }
            if missing || content_changed || spectrogram_changed {
                self.spectrogram_work.remove(clip_id);
                self.spectrogram_views.remove(clip_id);
                self.spectrogram_batches.remove_clip(*clip_id);
            }
        }
        for clip_id in clear_histories_for {
            self.remove_aircraft_clip(clip_id);
            for slot in self.histories.values_mut() {
                slot.history.clear_clip(clip_id);
            }
        }
        self.processor_work
            .retain(|clip_id, _| self.document.clips.contains_key(clip_id));
        self.spectrogram_work
            .retain(|clip_id, _| self.document.clips.contains_key(clip_id));
        self.spectrogram_views
            .retain(|clip_id, _| self.document.clips.contains_key(clip_id));
        self.spectrogram_batches
            .retain_clips(|clip_id| self.document.clips.contains_key(&clip_id));
    }

    /// Apply an authored clip metadata update (name/move); returns whether it
    /// changed and synchronously clears derived work when sample mapping
    /// changes.
    pub fn update_clip_descriptor(
        &mut self,
        clip_id: ClipId,
        descriptor: ClipDescriptor,
    ) -> Option<bool> {
        let clip = self.document.clips.get_mut(&clip_id)?;
        let old_processing = clip.versions.processing_descriptor;
        let old_spectrogram = clip.versions.spectrogram_descriptor;
        let changed = clip.update_descriptor(descriptor);
        let processing_changed = clip.versions.processing_descriptor != old_processing;
        let spectrogram_changed = clip.versions.spectrogram_descriptor != old_spectrogram;
        if processing_changed {
            self.invalidate_processor_clip(clip_id);
        }
        if spectrogram_changed {
            self.invalidate_spectrogram_clip(clip_id);
        }
        Some(changed)
    }

    /// Rebuild every processor and clear derived processor work because the
    /// shared front-end STFT geometry changed.
    pub fn invalidate_processor_processing(&mut self) -> StateEffects {
        let effects = StateEffects::default();
        if !self.aircraft.is_empty() {
            Arc::make_mut(&mut self.aircraft).clear();
        }
        for entry in self.document.processors.values_mut() {
            entry.bump_processing_version();
        }
        let enabled: Vec<(ProcessorId, ProcessorEntry)> = self
            .document
            .processors
            .iter()
            .filter(|(_, entry)| entry.enabled)
            .map(|(processor_id, entry)| (*processor_id, entry.clone()))
            .collect();
        self.histories.clear();
        for (processor_id, entry) in enabled {
            let slot = self.make_history_slot(&entry);
            self.histories.insert(processor_id, slot);
        }
        self.processor_work.clear();
        effects
    }

    pub fn invalidate_processor_clip(&mut self, clip_id: ClipId) {
        self.processor_work.remove(&clip_id);
        self.remove_aircraft_clip(clip_id);
        for slot in self.histories.values_mut() {
            slot.history.clear_clip(clip_id);
        }
    }

    fn remove_aircraft_clip(&mut self, clip_id: ClipId) {
        if !self.aircraft.is_empty() {
            Arc::make_mut(&mut self.aircraft).remove_clip(clip_id);
        }
    }

    fn remove_aircraft_processor(&mut self, processor_id: ProcessorId) {
        if !self.aircraft.is_empty() {
            Arc::make_mut(&mut self.aircraft).remove_processor(processor_id);
        }
    }

    pub fn invalidate_spectrogram_clip(&mut self, clip_id: ClipId) {
        self.spectrogram_work.remove(&clip_id);
        self.spectrogram_views.remove(&clip_id);
        self.spectrogram_batches.remove_clip(clip_id);
    }

    /// Delete clips, linked processors, and all localized derived state.
    pub fn delete_clips(&mut self, clip_ids: &[ClipId]) -> (Vec<ClipId>, StateEffects) {
        let effects = StateEffects::default();
        let mut removed = Vec::new();
        for clip_id in clip_ids {
            if self.document.clips.remove(clip_id).is_some() {
                removed.push(*clip_id);
                self.invalidate_processor_clip(*clip_id);
                self.invalidate_spectrogram_clip(*clip_id);
            }
        }
        let removed_processors = self.document.remove_processors_for_missing_clips();
        for processor_id in removed_processors {
            self.remove_aircraft_processor(processor_id);
            self.histories.remove(&processor_id);
            for work in self.processor_work.values_mut() {
                work.attachments.remove(&processor_id);
            }
        }
        (removed, effects)
    }

    /// Insert a clip from a resolved snapshot, registering its chunks under
    /// fresh ids in the current document repository.
    pub fn insert_clip_data(&mut self, clip: ClipData) -> ClipId {
        let clip_id = self.ids.clip();
        let document_id = self.document_id;
        let mut meta = Clip::new(clip.descriptor);
        meta.chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
        for chunk in clip.chunks.iter() {
            let chunk_id = self.ids.chunk();
            self.chunks.insert(document_id, chunk_id, chunk.clone());
            meta.chunks.push_back(chunk_id);
        }
        self.document.clips.insert(clip_id, meta);
        clip_id
    }

    /// Replace an existing clip's contents with a resolved snapshot,
    /// invalidating work tied to the old content.
    pub fn replace_clip_data(&mut self, clip_id: ClipId, clip: ClipData) -> Option<StateEffects> {
        let document_id = self.document_id;
        let (old_versions, old_descriptor) = {
            let old = self.document.clips.get(&clip_id)?;
            (old.versions, old.descriptor.clone())
        };
        let mut meta = Clip::new(clip.descriptor);
        meta.versions = old_versions;
        meta.versions
            .record_descriptor_change(&old_descriptor, &meta.descriptor);
        meta.chunks = ChunkedDeque::starting_at(clip.chunks.start_index());
        for chunk in clip.chunks.iter() {
            let chunk_id = self.ids.chunk();
            self.chunks.insert(document_id, chunk_id, chunk.clone());
            meta.chunks.push_back(chunk_id);
        }
        meta.versions.content = meta.versions.content.wrapping_add(1);
        self.document.clips.insert(clip_id, meta);
        // Replaced sample content always invalidates derived processor output
        // and spectrogram rows, even when the descriptor is unchanged.
        self.invalidate_processor_clip(clip_id);
        self.invalidate_spectrogram_clip(clip_id);
        Some(StateEffects {
            ..Default::default()
        })
    }

    /// Start a recording session and return its id.
    pub fn start_recording(
        &mut self,
        wall_clock_start_time: DateTime<Utc>,
        document_start_time: f64,
    ) -> RecordingId {
        let recording_id = self.ids.recording();
        self.recordings.insert(
            recording_id,
            RecordingState {
                wall_clock_start_time,
                document_start_time,
                stream_to_clip: BTreeMap::new(),
            },
        );
        recording_id
    }

    pub fn stop_recording(&mut self, recording_id: RecordingId) -> Vec<ClipId> {
        let clip_ids = self.recording_clip_ids(recording_id);
        self.recordings.remove(&recording_id);
        clip_ids
    }

    /// Append captured chunks to active recording clips. Returns effects and
    /// the clips that received chunks.
    pub fn append_recording_chunks(
        &mut self,
        recording_id: RecordingId,
        active_streams: &[(StreamId, Arc<ReceiveStreamDescriptor>)],
        chunks: Vec<RecordedChunk>,
    ) -> Result<(Vec<ClipId>, StateEffects), RecordingUpdateError> {
        let Some(recording) = self.recordings.get(&recording_id).cloned() else {
            return Err(RecordingUpdateError::UnknownRecording(recording_id));
        };
        // Chunks captured before the recording started may still be queued;
        // they are not part of this recording.
        let chunks: Vec<RecordedChunk> = chunks
            .into_iter()
            .filter(|item| item.time >= recording.wall_clock_start_time)
            .collect();
        let mut recording = recording;
        recording.stream_to_clip.retain(|stream_id, _| {
            active_streams
                .iter()
                .any(|(active_stream_id, _)| active_stream_id == stream_id)
        });

        let effects = StateEffects::default();
        // Validate and build every new clip before mutating state so a failed
        // clip creation cannot leave a partial update behind.
        let mut new_clips: Vec<(StreamId, ClipDescriptor)> = Vec::new();
        for item in &chunks {
            if recording.stream_to_clip.contains_key(&item.stream_id)
                || new_clips.iter().any(|(id, _)| *id == item.stream_id)
            {
                continue;
            }
            let Some((_, stream_descriptor)) = active_streams
                .iter()
                .find(|(stream_id, _)| *stream_id == item.stream_id)
            else {
                continue;
            };
            let (fft_size, averaging_count) = resolve_for_device(
                &self.spectrogram_targets,
                stream_descriptor.sample_rate,
                self.max_storage_buffer_binding_size,
            )
            .map_err(|error| {
                RecordingUpdateError::ClipCreationFailed(format!(
                    "cannot create a clip for a {} Hz stream: {error}",
                    stream_descriptor.sample_rate
                ))
            })?;
            let elapsed = item
                .time
                .signed_duration_since(recording.wall_clock_start_time)
                .as_seconds_f64();
            new_clips.push((
                item.stream_id,
                ClipDescriptor {
                    name: String::new(),
                    direction: ClipDirection::Receive,
                    frequency: stream_descriptor.frequency,
                    sample_rate: stream_descriptor.sample_rate,
                    reference_time: recording.document_start_time + elapsed,
                    chunk_size: stream_descriptor.chunk_size,
                    fft_size,
                    averaging_count,
                },
            ));
        }
        let mut allocated_clips = Vec::with_capacity(new_clips.len());
        for (stream_id, mut descriptor) in new_clips {
            descriptor.name = self.ids.clip_name().ok_or_else(|| {
                RecordingUpdateError::ClipCreationFailed(
                    "clip name counter is exhausted; cannot allocate another clip name".to_string(),
                )
            })?;
            allocated_clips.push((stream_id, self.ids.clip(), descriptor));
        }
        for (stream_id, clip_id, descriptor) in allocated_clips {
            self.document.clips.insert(clip_id, Clip::new(descriptor));
            recording.stream_to_clip.insert(stream_id, clip_id);
        }

        let mut changed_clips = Vec::new();
        let document_id = self.document_id;
        for item in chunks {
            let Some(clip_id) = recording.stream_to_clip.get(&item.stream_id).copied() else {
                continue;
            };
            let chunk_id = self.ids.chunk();
            self.chunks.insert(document_id, chunk_id, item.chunk);
            if let Some(clip) = self.document.clips.get_mut(&clip_id) {
                clip.push_chunk(chunk_id);
                // Appends keep existing prefix progress usable.
                let content_version = clip.versions.content;
                if let Some(work) = self.processor_work.get_mut(&clip_id) {
                    work.clip_content_version = content_version;
                }
                if let Some(work) = self.spectrogram_work.get_mut(&clip_id) {
                    work.clip_content_version = content_version;
                }
                if !changed_clips.contains(&clip_id) {
                    changed_clips.push(clip_id);
                }
            }
        }
        self.recordings.insert(recording_id, recording);
        Ok((changed_clips, effects))
    }

    /// Trim a live recording clip from the front to `new_start_index`.
    pub fn trim_recording_clip(
        &mut self,
        clip_id: ClipId,
        new_start_index: isize,
    ) -> Option<StateEffects> {
        let clip = self.document.clips.get_mut(&clip_id)?;
        if !clip.remove_front_chunks(new_start_index) {
            return None;
        }
        let content_version = clip.versions.content;
        if let Some(work) = self.processor_work.get_mut(&clip_id) {
            work.clip_content_version = content_version;
        }
        if let Some(work) = self.spectrogram_work.get_mut(&clip_id) {
            work.clip_content_version = content_version;
        }
        Some(StateEffects {
            ..Default::default()
        })
    }

    /// Drop chunks no longer referenced by live state or undo/redo snapshots.
    pub fn cleanup_unreferenced_chunks(&mut self) {
        let mut referenced: HashSet<ChunkId> = self
            .document
            .clips
            .values()
            .flat_map(|clip| clip.chunks.iter().copied())
            .collect();
        referenced.extend(self.history.referenced_chunk_ids());
        let removed = self.chunks.retain_referenced(self.document_id, &referenced);
        for chunk in removed {
            self.deferred_drops.push(chunk);
        }
    }
}

/// Snapshot of a clip's metadata plus only the immutable chunk handles in a
/// requested logical chunk-index window.
#[derive(Clone, Debug)]
pub struct ClipWindow {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub end_index: isize,
    pub chunks: Vec<(isize, Chunk)>,
}

impl ClipWindow {
    pub fn chunk(&self, index: isize) -> Option<&Chunk> {
        self.chunks
            .binary_search_by_key(&index, |(i, _)| *i)
            .ok()
            .map(|position| &self.chunks[position].1)
    }

    pub fn format_at(&self, index: isize) -> Option<IqFormat> {
        self.chunk(index).map(Chunk::format)
    }
}

/// Owned save snapshot built under the state lock, then serialized off-lock.
pub struct SaveDocumentSnapshot {
    pub clips: HashMap<ClipId, SaveClipSnapshot>,
    pub processors: BTreeMap<ProcessorId, ProcessorParameters>,
}

pub struct SaveClipSnapshot {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub chunks: Vec<Chunk>,
}

impl SaveDocumentSnapshot {
    pub fn into_stored(self) -> Result<StoredDocument, SaveError> {
        let mut clips = BTreeMap::new();
        let mut downloaded: HashMap<usize, Arc<crate::hardware::RawIqSamples>> = HashMap::new();
        for (clip_id, clip) in self.clips {
            let mut chunks = ChunkedDeque::starting_at(clip.start_index);
            for chunk in clip.chunks {
                let key = chunk.allocation_id();
                let samples = match downloaded.get(&key) {
                    Some(samples) => Arc::clone(samples),
                    None => {
                        let samples = Arc::new(chunk.read_samples().map_err(SaveError::Gpu)?);
                        downloaded.insert(key, Arc::clone(&samples));
                        samples
                    }
                };
                chunks.push_back(crate::document::StoredChunk::new(samples));
            }
            clips.insert(
                clip_id,
                crate::document::StoredClip {
                    descriptor: clip.descriptor,
                    chunks,
                },
            );
        }
        Ok(StoredDocument {
            clips,
            processors: self.processors,
        })
    }
}

/// Shared mutex state.
pub struct SharedState {
    pub state: Mutex<CoreState>,
}

impl SharedState {
    pub fn new(max_storage_buffer_binding_size: u64) -> Arc<Self> {
        Arc::new(SharedState {
            state: Mutex::new(CoreState::new(max_storage_buffer_binding_size)),
        })
    }

    pub fn lock(&self) -> MutexGuard<'_, CoreState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Run `f` with mutable access to one processor's history under the
    /// shared-state lock.
    pub fn with_history<R>(
        &self,
        processor_id: ProcessorId,
        f: impl FnOnce(usize, &mut Box<dyn ProcessorHistory>) -> R,
    ) -> Option<R> {
        let mut state = self.lock();
        let slot = state.histories.get_mut(&processor_id)?;
        Some(f(slot.instance_id, &mut slot.history))
    }
}

impl CoreState {
    /// Allocate a fresh default clip name under the state lock.
    pub fn allocate_clip_name(&mut self) -> Option<String> {
        self.ids.clip_name()
    }

    /// Apply buffered processor outputs to the current history slot under the
    /// state lock. ADS-B outputs also update the derived aircraft state.
    /// Returns false if the processor/history instance changed.
    pub fn apply_processor_outputs(
        &mut self,
        processor_id: ProcessorId,
        instance_id: usize,
        outputs: Vec<crate::processor::ProcessorOutput>,
    ) -> bool {
        let is_adsb = self
            .document
            .processors
            .get(&processor_id)
            .is_some_and(|entry| {
                matches!(
                    entry.parameters.specific_parameters,
                    crate::processor::SpecificProcessorParameters::Adsb(_)
                )
            });
        let Some(slot) = self.histories.get_mut(&processor_id) else {
            return false;
        };
        if slot.instance_id != instance_id {
            return false;
        }
        if is_adsb {
            let aircraft = Arc::make_mut(&mut self.aircraft);
            for output in outputs {
                let output =
                    crate::processor::adsb::ingest_aircraft_output(aircraft, processor_id, output);
                slot.history.apply_output(output);
            }
        } else {
            for output in outputs {
                slot.history.apply_output(output);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::ClipDescriptor;
    use crate::hardware::RawIqSamples;
    use crate::processor::{SpecificProcessorParameters, am::AmProcessorParameters};
    use num_complex::Complex;

    fn descriptor(name: &str) -> ClipDescriptor {
        ClipDescriptor {
            name: name.to_string(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn add_clip(state: &mut CoreState, name: &str) -> ClipId {
        let id = state.ids.clip();
        state.document.clips.insert(id, Clip::new(descriptor(name)));
        id
    }

    #[test]
    fn processor_versions_invalidate_only_processing_changes() {
        let mut state = CoreState::new(u64::MAX);
        let clip_id = add_clip(&mut state, "Clip");
        let processor_id = state.add_processor(ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(Default::default()),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let instance = state.histories[&processor_id].instance_id;
        let mut work = ProcessorClipWork {
            clip_processing_descriptor_version: 0,
            clip_content_version: 0,
            stream_start_index: 0,
            stream_start_sample: 0,
            next_sample: 0,
            processed_samples: 0,
            finished: false,
            processed_end_chunk: 0,
            attachments: BTreeMap::from([(
                processor_id,
                ProcessorAttachment {
                    processing_version: 0,
                    replay_pending: false,
                    ended: false,
                },
            )]),
        };
        state.processor_work.insert(clip_id, work.clone());

        // A display-only rename keeps the history instance, work, and version.
        let mut parameters = state.document.processors[&processor_id].parameters.clone();
        parameters.name = "Renamed".into();
        state
            .set_processor_parameters(processor_id, parameters.clone())
            .unwrap();
        assert_eq!(
            state.document.processors[&processor_id].processing_version,
            0
        );
        assert_eq!(state.document.processors[&processor_id].display_version, 1);
        assert_eq!(state.histories[&processor_id].instance_id, instance);
        assert!(
            state.processor_work[&clip_id]
                .attachments
                .contains_key(&processor_id)
        );

        // A processing change replaces the history and detaches work.
        parameters.enabled = false;
        state
            .set_processor_parameters(processor_id, parameters)
            .unwrap();
        assert_eq!(
            state.document.processors[&processor_id].processing_version,
            1
        );
        assert!(!state.histories.contains_key(&processor_id));
        assert!(
            !state.processor_work[&clip_id]
                .attachments
                .contains_key(&processor_id)
        );

        // Re-enabling creates a fresh history instance and clears stale work.
        let mut enabled = state.document.processors[&processor_id].parameters.clone();
        enabled.enabled = true;
        let _ = state
            .set_processor_parameters(processor_id, enabled)
            .unwrap();
        let new_instance = state.histories[&processor_id].instance_id;
        assert_ne!(new_instance, instance);
        work.attachments.clear();
        assert_eq!(
            state.processor_work.get(&clip_id),
            Some(&ProcessorClipWork {
                attachments: BTreeMap::new(),
                ..work
            })
        );
    }

    #[test]
    fn descriptor_edits_localize_invalidation_by_version_semantics() {
        let mut state = CoreState::new(u64::MAX);
        let clip_id = add_clip(&mut state, "Clip");
        let processor_id = state.add_processor(ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(Default::default()),
            associated_clip: None,
            start_time: None,
            end_time: None,
        });
        state.processor_work.insert(
            clip_id,
            ProcessorClipWork {
                clip_processing_descriptor_version: 0,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
                processed_end_chunk: 0,
                attachments: BTreeMap::new(),
            },
        );
        state.spectrogram_work.insert(
            clip_id,
            SpectrogramClipWork {
                clip_spectrogram_descriptor_version: 0,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
            },
        );

        // Rename: only metadata version.
        let mut moved = state.document.clips[&clip_id].descriptor.clone();
        moved.name = "Renamed".into();
        state.update_clip_descriptor(clip_id, moved).unwrap();
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.versions.metadata, 1);
        assert_eq!(clip.versions.processing_descriptor, 0);
        assert_eq!(clip.versions.spectrogram_descriptor, 0);
        assert!(state.processor_work.contains_key(&clip_id));
        assert!(state.spectrogram_work.contains_key(&clip_id));

        // Time/frequency move: invalidates processor mapping, not spectrogram.
        let mut moved = clip.descriptor.clone();
        moved.reference_time += 1.0;
        moved.frequency += 1e6;
        state.update_clip_descriptor(clip_id, moved).unwrap();
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.versions.processing_descriptor, 1);
        assert_eq!(clip.versions.spectrogram_descriptor, 0);
        assert!(!state.processor_work.contains_key(&clip_id));
        assert!(state.spectrogram_work.contains_key(&clip_id));
        assert!(state.histories[&processor_id].history.name() == "FM Demodulator");

        // FFT change: invalidates spectrogram; processor mapping stays valid.
        state.processor_work.insert(
            clip_id,
            ProcessorClipWork {
                clip_processing_descriptor_version: 1,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
                processed_end_chunk: 0,
                attachments: BTreeMap::new(),
            },
        );
        let mut updated = clip.descriptor.clone();
        updated.fft_size *= 2;
        state.update_clip_descriptor(clip_id, updated).unwrap();
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.versions.processing_descriptor, 1);
        assert_eq!(clip.versions.spectrogram_descriptor, 1);
        assert!(state.processor_work.contains_key(&clip_id));
        assert!(!state.spectrogram_work.contains_key(&clip_id));

        // Direction change: invalidates processor analysis eligibility, not
        // spectrogram computation.
        let mut transmit = clip.descriptor.clone();
        transmit.direction = crate::document::ClipDirection::Transmit;
        state.update_clip_descriptor(clip_id, transmit).unwrap();
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.versions.metadata, 4);
        assert_eq!(clip.versions.processing_descriptor, 2);
        assert_eq!(clip.versions.spectrogram_descriptor, 1);
        assert!(!state.processor_work.contains_key(&clip_id));
    }

    #[test]
    fn undo_and_redo_restore_versions_ids_and_invalidate_derived_work() {
        let mut state = CoreState::new(u64::MAX);
        let clip_id = add_clip(&mut state, "Original");
        let processor_id = state.add_processor(ProcessorParameters {
            name: "AM".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Am(AmProcessorParameters::default()),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let history_before = state.histories[&processor_id].instance_id;

        let mut renamed = state.document.clips[&clip_id].descriptor.clone();
        renamed.name = "Renamed".into();
        state.record_undo_snapshot();
        state.update_clip_descriptor(clip_id, renamed).unwrap();
        state.processor_work.insert(
            clip_id,
            ProcessorClipWork {
                clip_processing_descriptor_version: 0,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
                processed_end_chunk: 0,
                attachments: BTreeMap::new(),
            },
        );
        assert_eq!(state.document.clips[&clip_id].versions.metadata, 1);

        assert!(state.undo());
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.descriptor.name, "Original");
        assert_eq!(clip.versions.metadata, 0);
        // Rename-only history swaps keep valid processor work; histories for
        // processors unchanged by the swap stay usable.
        assert!(state.processor_work.contains_key(&clip_id));
        assert!(state.document.processors.contains_key(&processor_id));

        assert!(state.redo());
        assert_eq!(state.document.clips[&clip_id].descriptor.name, "Renamed");
        assert_eq!(state.document.clips[&clip_id].versions.metadata, 1);
        // Undo/redo clears derived work but processor history slots remain
        // compatible when processing parameters did not change.
        assert_eq!(state.histories[&processor_id].instance_id, history_before);
    }

    #[test]
    fn delete_clips_removes_linked_processors_and_localized_work() {
        if crate::test_gpu::gpu().is_none() {
            eprintln!("no GPU adapter, skipping clip deletion state test");
            return;
        }
        let mut state = CoreState::new(u64::MAX);
        let first = add_clip(&mut state, "First");
        let second = add_clip(&mut state, "Second");
        let all = state.add_processor(ProcessorParameters {
            name: "All".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(Default::default()),
            associated_clip: None,
            start_time: None,
            end_time: None,
        });
        let linked = state.add_processor(ProcessorParameters {
            name: "Linked".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(Default::default()),
            associated_clip: Some(first),
            start_time: None,
            end_time: None,
        });
        state.spectrogram_views.insert(
            first,
            Arc::new(crate::spectrogram_pipeline::SpectrogramViewMeta {
                descriptor: descriptor("First"),
                start_index: 0,
                end_index: 1,
                fft_size: 4,
                row_period: 0.1,
                generation: 1,
                processor_internal_bytes: 0,
                rebuild_progress: None,
                error: None,
            }),
        );
        let (removed, _effects) = state.delete_clips(&[first]);
        assert_eq!(removed, vec![first]);
        assert!(!state.document.clips.contains_key(&first));
        assert!(!state.document.processors.contains_key(&linked));
        assert!(state.document.processors.contains_key(&all));
        assert!(state.document.clips.contains_key(&second));
        assert!(state.spectrogram_views.is_empty());
    }

    #[test]
    fn replaced_clip_content_invalidates_processor_and_spectrogram_derived_state() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping clip replacement invalidation test");
            return;
        };
        let mut state = CoreState::new(device.limits().max_storage_buffer_binding_size);
        let processor_id = state.add_processor(ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: SpecificProcessorParameters::Fm(Default::default()),
            associated_clip: None,
            start_time: None,
            end_time: None,
        });
        let document_id = state.document_id;
        let clip_id = state.ids.clip();
        let mut clip = Clip::new(descriptor("Clip"));
        let chunk_id = state.ids.chunk();
        state.chunks.insert(
            document_id,
            chunk_id,
            Chunk::upload(
                &device,
                &queue,
                &RawIqSamples::CF32(vec![Complex::new(0.0, 0.0); 128].into_boxed_slice()),
            ),
        );
        clip.chunks.push_back(chunk_id);
        state.document.clips.insert(clip_id, clip);
        state.processor_work.insert(
            clip_id,
            ProcessorClipWork {
                clip_processing_descriptor_version: 0,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
                processed_end_chunk: 0,
                attachments: BTreeMap::from([(
                    processor_id,
                    ProcessorAttachment {
                        processing_version: 0,
                        replay_pending: false,
                        ended: false,
                    },
                )]),
            },
        );
        state.spectrogram_work.insert(
            clip_id,
            SpectrogramClipWork {
                clip_spectrogram_descriptor_version: 0,
                clip_content_version: 0,
                stream_start_index: 0,
                stream_start_sample: 0,
                next_sample: 0,
                processed_samples: 0,
                finished: false,
            },
        );
        state.spectrogram_views.insert(
            clip_id,
            Arc::new(crate::spectrogram_pipeline::SpectrogramViewMeta {
                descriptor: descriptor("Clip"),
                start_index: 0,
                end_index: 1,
                fft_size: 4,
                row_period: 0.1,
                generation: 1,
                processor_internal_bytes: 0,
                rebuild_progress: None,
                error: None,
            }),
        );

        let mut chunks = ChunkedDeque::new();
        chunks.push_back(Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(vec![Complex::new(1.0, 0.0); 128].into_boxed_slice()),
        ));
        state
            .replace_clip_data(
                clip_id,
                ClipData {
                    descriptor: descriptor("Clip"),
                    chunks,
                },
            )
            .unwrap();
        assert!(!state.processor_work.contains_key(&clip_id));
        assert!(!state.spectrogram_work.contains_key(&clip_id));
        assert!(!state.spectrogram_views.contains_key(&clip_id));
        assert_eq!(state.document.clips[&clip_id].versions.content, 1);
    }

    #[test]
    fn recording_append_creates_clip_bumps_content_and_stop_returns_ids() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping recording state test");
            return;
        };
        let mut state = CoreState::new(device.limits().max_storage_buffer_binding_size);
        let recording_id = state.start_recording(Utc::now(), 10.0);
        let descriptor = Arc::new(ReceiveStreamDescriptor {
            device_id: "test".into(),
            stream_index: 0,
            frequency: 100e6,
            sample_rate: 2.4e6,
            start_time: Utc::now(),
            chunk_size: 4,
        });
        let chunk = Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(vec![Complex::new(1.0, 0.0); 4].into_boxed_slice()),
        );
        let (clips, _) = state
            .append_recording_chunks(
                recording_id,
                &[(1, descriptor)],
                vec![RecordedChunk {
                    stream_id: 1,
                    time: Utc::now(),
                    chunk: chunk.clone(),
                }],
            )
            .unwrap();
        assert_eq!(clips.len(), 1);
        let clip_id = clips[0];
        assert_eq!(state.active_clips(), BTreeSet::from([clip_id]));
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.chunks.len(), 1);
        assert_eq!(clip.versions.content, 1);
        assert_eq!(state.recording_clip_ids(recording_id), vec![clip_id]);
        assert_eq!(state.ids.clip(), clip_id + 1, "clip IDs are never reused");

        assert!(state.trim_recording_clip(clip_id, 1).is_some());
        let clip = &state.document.clips[&clip_id];
        assert_eq!(clip.chunks.start_index(), 1);
        assert_eq!(clip.versions.content, 2);

        let stopped = state.stop_recording(recording_id);
        assert_eq!(stopped, vec![clip_id]);
        assert!(state.active_clips().is_empty());
        assert!(state.recording_clip_ids(recording_id).is_empty());
    }

    #[test]
    fn recording_append_ignores_chunks_captured_before_start() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping pre-start recording test");
            return;
        };
        let mut state = CoreState::new(device.limits().max_storage_buffer_binding_size);
        let started_at = Utc::now();
        let recording_id = state.start_recording(started_at, 0.0);
        let descriptor = Arc::new(ReceiveStreamDescriptor {
            device_id: "test".into(),
            stream_index: 0,
            frequency: 100e6,
            sample_rate: 2.4e6,
            start_time: started_at,
            chunk_size: 4,
        });
        let samples = Arc::new(RawIqSamples::CF32(
            vec![Complex::new(1.0, 0.0); 4].into_boxed_slice(),
        ));
        let stale = Chunk::upload(
            &device,
            &queue,
            &RawIqSamples::CF32(vec![Complex::new(1.0, 0.0); 4].into_boxed_slice()),
        );
        let current = Chunk::upload(&device, &queue, &samples);
        let (clips, _) = state
            .append_recording_chunks(
                recording_id,
                &[(1, descriptor)],
                vec![
                    RecordedChunk {
                        stream_id: 1,
                        time: started_at - chrono::Duration::milliseconds(10),
                        chunk: stale,
                    },
                    RecordedChunk {
                        stream_id: 1,
                        time: started_at,
                        chunk: current,
                    },
                ],
            )
            .unwrap();
        assert_eq!(clips.len(), 1);
        let clip = &state.document.clips[&clips[0]];
        assert_eq!(clip.chunks.len(), 1);
        assert!(clip.descriptor.reference_time >= 0.0);
    }

    #[test]
    fn spectrogram_batch_store_discards_outdated_rows_and_generations() {
        let batch = |clip_id: ClipId, generation: u64, first_row: u64, rows: u32| {
            crate::spectrogram_pipeline::SpectrogramBatch {
                clip_id,
                generation,
                first_row,
                fft_size: 4,
                rows,
                powers: vec![0.0; rows as usize * 4],
                levels: [0.0; 4],
            }
        };
        let mut store = SpectrogramBatchStore::default();
        store.insert(batch(1, 1, 0, 2));
        store.insert(batch(1, 1, 2, 2));
        assert!(store.has_rows_for(1));
        let taken = store.take_all();
        assert_eq!(taken.len(), 2);
        assert_eq!(taken[0].first_row, 0);
        assert_eq!(taken[1].first_row, 2);
        assert!(store.is_empty());

        // A new generation drops every older row, and an overlapping batch
        // replaces the rows it covers instead of accumulating duplicates.
        store.insert(batch(1, 1, 0, 4));
        store.insert(batch(1, 2, 0, 2));
        store.insert(batch(1, 2, 0, 1));
        let taken = store.take_all();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].generation, 2);
        assert_eq!(taken[0].rows, 1);

        store.insert(batch(1, 2, 4, 1));
        store.insert(batch(2, 2, 0, 1));
        store.remove_clip(1);
        let taken = store.take_all();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].clip_id, 2);
    }
}
