//! Change-driven clip processing engines.
//!
//! The processor and spectrogram engines are driven by the single core loop in
//! `src/processing.rs`. On each step the engine locks central state,
//! synchronizes hot engine structures with document metadata and committed
//! work, copies one work item's inputs (descriptor, shape, and only the
//! immutable chunk handles intersecting that item), unlocks, executes on the
//! GPU, then re-locks to validate the work and publish its result. A failed
//! validation drops the result and invalidates the affected derived state so
//! processing resumes from an earlier valid point. GPU flushes that end a
//! processor's clip (including `end_clip`) and GPU buffer allocations run in
//! the unlocked execution step, not while holding the state lock.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use wgpu::{Buffer, BufferUsages, Device, Queue};

use crate::{
    batch::{BatchCadence, IqFormat, processor_quantum_samples, spectrogram_quantum_samples},
    core_state::{
        ClipWindow, CoreState, ProcessorAttachment, ProcessorClipWork, SpectrogramClipWork,
    },
    document::{Chunk, ChunkId, ClipDescriptor, ClipDirection, ClipId, ProcessorId},
    processor::{BatchInput, Processor, ProcessorOutput, center_in_clip},
    spectrogram_pipeline::{PipelineCache, SpectrogramPipeline},
};

// ---------------------------------------------------------------------------
// Clip shape and batch cadence
// ---------------------------------------------------------------------------

/// Metadata summary of a clip's retained sample range, copied under the state
/// lock for scheduling and engine hot state.
#[derive(Clone, Debug)]
pub(crate) struct ClipShape {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub end_index: isize,
    pub last_chunk_len: usize,
    pub format: Option<IqFormat>,
}

impl ClipShape {
    pub fn from_state(state: &CoreState, clip_id: ClipId) -> Option<ClipShape> {
        let clip = state.document.clips.get(&clip_id)?;
        let start_index = clip.chunks.start_index();
        let end_index = clip.chunks.end_index();
        let format = clip
            .chunks
            .front()
            .and_then(|id| state.chunks.get(state.document_id, *id))
            .map(Chunk::format);
        let last_chunk_len = clip
            .chunks
            .get(end_index - 1)
            .and_then(|id| state.chunks.get(state.document_id, *id))
            .map(Chunk::len)
            .unwrap_or(0);
        Some(ClipShape {
            descriptor: clip.descriptor.clone(),
            start_index,
            end_index,
            last_chunk_len,
            format,
        })
    }

    pub fn sample_bounds(&self) -> (i128, i128) {
        let chunk_size = self.descriptor.chunk_size.max(1) as i128;
        let start = self.start_index as i128 * chunk_size;
        let end = if self.end_index > self.start_index {
            (self.end_index - 1) as i128 * chunk_size
                + (self.last_chunk_len as i128).min(chunk_size)
        } else {
            self.end_index as i128 * chunk_size
        };
        (start, end)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BatchPlan {
    samples: u64,
    is_tail: bool,
    start_sample: i128,
    start_time: f64,
}

enum BatchPeek {
    Waiting,
    Finished,
    Ready(BatchPlan),
}

/// One cadence accumulator and GPU input buffer. Samples are assembled on the
/// GPU by copying from the committed chunk handles in a [`ClipWindow`].
struct BatchStream {
    quantum_samples: usize,
    cadence: BatchCadence,
    input_buffer: Option<Buffer>,
    input_capacity_samples: u64,
    format: Option<IqFormat>,
    next_sample: i128,
    stream_start_sample: i128,
    processed_samples: u64,
    source_start_index: isize,
    end_sample: Option<i128>,
    finished: bool,
    error: Option<String>,
}

impl BatchStream {
    fn new(
        shape: &ClipShape,
        quantum_samples: usize,
        target_ms: f64,
        start_sample: i128,
        end_sample: Option<i128>,
    ) -> BatchStream {
        let quantum_samples = quantum_samples.max(1);
        let cadence = BatchCadence::new(target_ms, shape.descriptor.sample_rate, quantum_samples);
        let (clip_start, clip_end) = shape.sample_bounds();
        let start_sample = start_sample.clamp(clip_start, clip_end);
        BatchStream {
            quantum_samples,
            cadence,
            input_buffer: None,
            input_capacity_samples: 0,
            format: shape.format,
            next_sample: start_sample,
            stream_start_sample: start_sample,
            processed_samples: 0,
            source_start_index: shape.start_index,
            end_sample,
            finished: false,
            error: None,
        }
    }

    fn restart_from_sample(&mut self, shape: &ClipShape, start_sample: i128) {
        let (clip_start, clip_end) = shape.sample_bounds();
        let start_sample = start_sample.clamp(clip_start, clip_end);
        self.format = shape.format;
        self.next_sample = start_sample;
        self.stream_start_sample = start_sample;
        self.processed_samples = 0;
        self.source_start_index = shape.start_index;
        self.finished = false;
        self.error = None;
    }

    fn ensure_input_capacity(&mut self, device: &Device, samples: u64) {
        if self.input_buffer.is_some() && samples <= self.input_capacity_samples {
            return;
        }
        self.input_capacity_samples = samples.max(1);
        self.input_buffer = Some(create_input_buffer(device, self.input_capacity_samples));
    }

    fn release_working_buffers(&mut self) {
        self.input_buffer = None;
        self.input_capacity_samples = 0;
    }

    fn set_target_ms(&mut self, target_ms: f64) {
        self.cadence.set_target_ms(target_ms);
    }

    fn available_samples(&self, shape: &ClipShape) -> u64 {
        let (_, clip_end) = shape.sample_bounds();
        let end = match self.end_sample {
            Some(end) => clip_end.min(end),
            None => clip_end,
        };
        (end - self.next_sample).max(0) as u64
    }

    fn peek_batch(&self, shape: &ClipShape, active: bool) -> BatchPeek {
        if self.finished {
            return BatchPeek::Waiting;
        }
        let available = self.available_samples(shape);
        let (_, clip_end) = shape.sample_bounds();
        let end_bound_reached = self.end_sample.is_some_and(|end| end <= clip_end);
        let required = self.cadence.required_samples();
        if available >= required && required > 0 {
            return BatchPeek::Ready(BatchPlan {
                samples: required,
                is_tail: false,
                start_sample: self.next_sample,
                start_time: shape.descriptor.reference_time
                    + self.next_sample as f64 / shape.descriptor.sample_rate,
            });
        }
        if !active || end_bound_reached {
            if available > 0 {
                return BatchPeek::Ready(BatchPlan {
                    samples: available,
                    is_tail: true,
                    start_sample: self.next_sample,
                    start_time: shape.descriptor.reference_time
                        + self.next_sample as f64 / shape.descriptor.sample_rate,
                });
            }
            return BatchPeek::Finished;
        }
        BatchPeek::Waiting
    }

    fn assemble_batch(
        &mut self,
        device: &Device,
        queue: &Queue,
        copy: &mut crate::ByteCopy,
        window: &ClipWindow,
        plan: &BatchPlan,
    ) -> Result<IqFormat, String> {
        let format = self
            .format
            .or_else(|| window.format_at(window.start_index))
            .or_else(|| window.chunks.first().map(|(_, chunk)| chunk.format()))
            .ok_or_else(|| "clip batch has no sample format".to_string())?;
        self.format = Some(format);
        self.ensure_input_capacity(device, plan.samples);
        let buffer = self
            .input_buffer
            .as_ref()
            .expect("input buffer allocated by ensure_input_capacity");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip batch assembly"),
        });
        crate::clip_gpu::copy_clip_samples(
            copy,
            device,
            &mut encoder,
            window,
            format,
            plan.start_sample,
            plan.samples,
            buffer,
        )?;
        queue.submit([encoder.finish()]);
        Ok(format)
    }

    fn drain_batch(&mut self, plan: &BatchPlan) {
        self.next_sample = plan.start_sample + plan.samples as i128;
        self.processed_samples = self.processed_samples.saturating_add(plan.samples);
        if !plan.is_tail {
            self.cadence.commit_batch();
        }
    }

    fn absolute_processed_end(&self) -> i128 {
        self.stream_start_sample + self.processed_samples as i128
    }

    fn processed_end_chunk(&self, shape: &ClipShape) -> isize {
        if self.finished {
            return shape.end_index;
        }
        let chunk_size = shape.descriptor.chunk_size.max(1) as i128;
        let index = self.absolute_processed_end().div_euclid(chunk_size) as isize;
        index.clamp(shape.start_index, shape.end_index)
    }

    fn handle_expiry(&mut self, shape: &ClipShape, new_start_index: isize) {
        let chunk_size = shape.descriptor.chunk_size.max(1) as i128;
        let new_start_sample = new_start_index as i128 * chunk_size;
        if new_start_sample > self.stream_start_sample {
            let processed_end = self.absolute_processed_end();
            if new_start_sample >= self.next_sample {
                self.next_sample = self.next_sample.max(new_start_sample);
                self.stream_start_sample = new_start_sample;
                self.processed_samples = 0;
            } else {
                self.stream_start_sample = new_start_sample;
                self.processed_samples = (processed_end - new_start_sample).max(0) as u64;
            }
        }
        self.source_start_index = new_start_index;
    }
}

fn create_input_buffer(device: &Device, samples: u64) -> Buffer {
    let bytes = samples.saturating_mul(8).max(4).next_multiple_of(4);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip batch input"),
        size: bytes,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

// ---------------------------------------------------------------------------
// Processor engine
// ---------------------------------------------------------------------------

struct WorkerProcessor {
    processor: Box<dyn Processor>,
    associated_clip: Option<ClipId>,
    center_frequency: f64,
    start_time: Option<f64>,
    end_time: Option<f64>,
    processing_version: u64,
    history_instance: usize,
}

impl WorkerProcessor {
    fn processes(&self, clip_id: ClipId, descriptor: &ClipDescriptor) -> bool {
        descriptor.direction == ClipDirection::Receive
            && self
                .associated_clip
                .is_none_or(|associated| associated == clip_id)
            && center_in_clip(self.center_frequency, descriptor)
    }

    fn start_sample(&self, shape: &ClipShape) -> i128 {
        let (clip_start, clip_end) = shape.sample_bounds();
        let Some(start_time) = self.start_time else {
            return clip_start;
        };
        if !start_time.is_finite() {
            return clip_start;
        }
        let offset = (start_time - shape.descriptor.reference_time) * shape.descriptor.sample_rate;
        if offset.is_nan() || offset <= clip_start as f64 {
            clip_start
        } else if offset >= clip_end as f64 {
            clip_end
        } else {
            (offset.ceil() as i128).clamp(clip_start, clip_end)
        }
    }

    fn end_sample(&self, shape: &ClipShape) -> Option<i128> {
        let end_time = self.end_time?;
        if !end_time.is_finite() {
            return None;
        }
        let (clip_start, _) = shape.sample_bounds();
        let offset = (end_time - shape.descriptor.reference_time) * shape.descriptor.sample_rate;
        if offset.is_nan() || offset <= clip_start as f64 {
            Some(clip_start)
        } else {
            Some((offset.ceil() as i128).max(clip_start))
        }
    }

    fn batch_in_range(&self, shape: &ClipShape, start_sample: i128) -> bool {
        start_sample >= self.start_sample(shape)
            && self
                .end_sample(shape)
                .is_none_or(|end_sample| start_sample < end_sample)
    }
}

/// Cursor for a processor catching up over the shared front end's already
/// processed span.
struct ReplayProgress {
    next_sample: i128,
    started: bool,
    cadence: BatchCadence,
}

struct ProcessorClipPipeline {
    clip_id: ClipId,
    shape: ClipShape,
    stream: BatchStream,
    processors: BTreeSet<ProcessorId>,
    replay_pending: BTreeMap<ProcessorId, ReplayProgress>,
    ended_processors: BTreeSet<ProcessorId>,
    start_pending: BTreeSet<ProcessorId>,
    processing_descriptor_version: u64,
    content_version: u64,
}

impl ProcessorClipPipeline {
    fn new(
        state: &CoreState,
        clip_id: ClipId,
        shape: ClipShape,
        processors: &BTreeMap<ProcessorId, WorkerProcessor>,
        target_ms: f64,
        target_bin_width_hz: f64,
    ) -> Option<ProcessorClipPipeline> {
        let descriptor = &shape.descriptor;
        let matching: Vec<ProcessorId> = processors
            .iter()
            .filter(|(_, p)| p.processes(clip_id, descriptor))
            .map(|(id, _)| *id)
            .collect();
        if matching.is_empty() {
            return None;
        }
        let start_sample = matching
            .iter()
            .filter_map(|id| processors.get(id).map(|p| p.start_sample(&shape)))
            .min()
            .unwrap_or_else(|| shape.sample_bounds().0);
        let end_sample = stream_end_sample(processors, &shape, clip_id);
        let quantum = processor_quantum_samples(descriptor, target_bin_width_hz);
        let stream = BatchStream::new(&shape, quantum, target_ms, start_sample, end_sample);
        let clip = state.document.clips.get(&clip_id);
        Some(ProcessorClipPipeline {
            clip_id,
            shape,
            stream,
            processors: BTreeSet::new(),
            replay_pending: BTreeMap::new(),
            ended_processors: BTreeSet::new(),
            start_pending: BTreeSet::new(),
            processing_descriptor_version: clip.map_or(0, |c| c.versions.processing_descriptor),
            content_version: clip.map_or(0, |c| c.versions.content),
        })
    }

    fn begin_replay(&mut self, processor_id: ProcessorId, start_sample: i128, shape: &ClipShape) {
        let cadence = BatchCadence::new(
            self.stream.cadence.target_ms(),
            shape.descriptor.sample_rate,
            self.stream.quantum_samples,
        );
        self.replay_pending.insert(
            processor_id,
            ReplayProgress {
                next_sample: start_sample,
                started: false,
                cadence,
            },
        );
    }

    fn update_stream_end(&mut self, processors: &BTreeMap<ProcessorId, WorkerProcessor>) {
        let end_sample = stream_end_sample(processors, &self.shape, self.clip_id);
        if self.stream.end_sample != end_sample {
            self.stream.end_sample = end_sample;
            self.stream.format = self.shape.format;
            // A changed end bound can reopen a stream that previously stopped
            // at an earlier processor range.
            self.stream.finished = false;
        }
    }

    fn processed_end_chunk(&self) -> isize {
        if self.processors.is_empty() || self.stream.finished {
            self.shape.end_index
        } else {
            self.stream.processed_end_chunk(&self.shape)
        }
    }
}

fn stream_end_sample(
    processors: &BTreeMap<ProcessorId, WorkerProcessor>,
    shape: &ClipShape,
    clip_id: ClipId,
) -> Option<i128> {
    let mut latest = None;
    for processor in processors
        .values()
        .filter(|p| p.processes(clip_id, &shape.descriptor))
    {
        let end = processor.end_sample(shape)?;
        latest = Some(latest.map_or(end, |current: i128| current.max(end)));
    }
    latest
}

/// One processor work item copied from state under the lock.
pub(crate) struct ProcessorWorkItem {
    pub clip_id: ClipId,
    pub processor_id: Option<ProcessorId>,
    pub plan: BatchPlan,
    pub window: ClipWindow,
    token: ProcessorToken,
    replay: bool,
    replay_end: i128,
    start_processors: Vec<ProcessorId>,
    end_processors: Vec<(ProcessorId, usize)>,
    end_only: bool,
}

#[derive(Clone, Debug)]
struct ProcessorToken {
    document_id: u64,
    processing_descriptor_version: u64,
    content_version: u64,
    chunks: Vec<(isize, ChunkId, usize)>,
    stream_start_index: isize,
    stream_start_sample: i128,
    next_sample: i128,
    processed_samples: u64,
    finished: bool,
    replay_processor: Option<(ProcessorId, usize)>,
    participants: Vec<(ProcessorId, u64, usize)>,
}

/// Result of executing one processor work item outside the state lock.
pub(crate) struct ProcessorExecution {
    outputs: Vec<(ProcessorId, usize, Vec<ProcessorOutput>)>,
    failed: bool,
}

pub struct ProcessorEngine {
    device: Device,
    queue: Queue,
    copy: crate::ByteCopy,
    group: crate::processor::ProcessorGroup,
    processors: BTreeMap<ProcessorId, WorkerProcessor>,
    clips: BTreeMap<ClipId, ProcessorClipPipeline>,
    target_ms: f64,
    target_bin_width_hz: f64,
    needs_reset: BTreeSet<ClipId>,
    deferred_resets: Vec<(ProcessorId, ClipId)>,
    deferred_drops: Vec<Box<dyn Processor>>,
    retired_pipelines: Vec<ProcessorClipPipeline>,
    /// Processors whose clip range completed; their GPU flush runs outside the
    /// state lock as an end-only work item.
    pending_ends: BTreeMap<ClipId, Vec<(ProcessorId, usize)>>,
}

impl ProcessorEngine {
    pub fn new(device: Device, queue: Queue) -> ProcessorEngine {
        let copy = crate::ByteCopy::new(&device).expect("could not create byte copy stage");
        ProcessorEngine {
            device,
            queue,
            copy,
            group: crate::processor::new_processor_group(),
            processors: BTreeMap::new(),
            clips: BTreeMap::new(),
            target_ms: crate::preferences::DEFAULT_PROCESSING_BATCH_TARGET_MS,
            target_bin_width_hz: crate::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
            needs_reset: BTreeSet::new(),
            deferred_resets: Vec::new(),
            deferred_drops: Vec::new(),
            retired_pipelines: Vec::new(),
            pending_ends: BTreeMap::new(),
        }
    }

    /// Processors with results still to calculate, or attached to an
    /// unfinished clip that may gain samples.
    pub(crate) fn busy_processors(&self) -> BTreeSet<ProcessorId> {
        let mut busy = BTreeSet::new();
        for pipeline in self.clips.values() {
            for processor_id in &pipeline.processors {
                if !self.processors.contains_key(processor_id) {
                    continue;
                }
                let replay_pending = pipeline.replay_pending.contains_key(processor_id);
                let finished = pipeline.stream.finished && !replay_pending;
                let ended = pipeline.ended_processors.contains(processor_id)
                    && !pipeline.start_pending.contains(processor_id)
                    && !replay_pending;
                if !finished && !ended {
                    busy.insert(*processor_id);
                }
            }
        }
        busy
    }

    /// Perform deferred GPU reset/drop work after releasing the state lock.
    pub fn flush_deferred(&mut self) {
        for (processor_id, clip_id) in std::mem::take(&mut self.deferred_resets) {
            if let Some(worker) = self.processors.get_mut(&processor_id) {
                worker.processor.reset_clip(clip_id);
                let _ = worker.processor.take_outputs();
            }
        }
        self.deferred_drops.clear();
        self.retired_pipelines.clear();
        for pipeline in self.clips.values_mut() {
            if pipeline.stream.finished {
                pipeline.stream.release_working_buffers();
            }
        }
    }

    fn queue_pipeline_resets(
        pipeline: &ProcessorClipPipeline,
        queue: &mut Vec<(ProcessorId, ClipId)>,
    ) {
        for processor_id in &pipeline.processors {
            queue.push((*processor_id, pipeline.clip_id));
        }
    }

    /// Synchronize hot processors and clip pipelines with `state`, recreating
    /// invalidated work locally, then choose one work item. Returns `None`
    /// when every clip is caught up.
    pub(crate) fn sync_and_select(&mut self, state: &mut CoreState) -> Option<ProcessorWorkItem> {
        self.target_ms = state.batch_target_ms;
        self.target_bin_width_hz = state.processor_target_bin_width_hz;
        if !self.needs_reset.is_empty() {
            let pending: Vec<ClipId> = self.needs_reset.iter().copied().collect();
            self.needs_reset.clear();
            for clip_id in pending {
                self.reset_clip_and_invalidate(state, clip_id);
            }
        }
        self.sync_processors(state);
        self.sync_clips(state);
        self.select_work(state)
    }

    fn reset_clip_and_invalidate(&mut self, state: &mut CoreState, clip_id: ClipId) {
        self.pending_ends.remove(&clip_id);
        if let Some(pipeline) = self.clips.remove(&clip_id) {
            Self::queue_pipeline_resets(&pipeline, &mut self.deferred_resets);
            self.retired_pipelines.push(pipeline);
        }
        state.invalidate_processor_clip(clip_id);
    }

    fn sync_processors(&mut self, state: &mut CoreState) {
        // Remove processors that vanished, were disabled, changed processing
        // parameters, or whose state history was replaced.
        let current_ids: BTreeSet<ProcessorId> = state
            .document
            .processors
            .iter()
            .filter(|(_, entry)| entry.enabled)
            .map(|(id, _)| *id)
            .collect();
        let remove: Vec<ProcessorId> = self
            .processors
            .iter()
            .filter_map(|(id, worker)| {
                let keep = current_ids.contains(id)
                    && state.document.processors.get(id).is_some_and(|entry| {
                        entry.processing_version == worker.processing_version
                            && state
                                .histories
                                .get(id)
                                .is_some_and(|slot| slot.instance_id == worker.history_instance)
                    });
                (!keep).then_some(*id)
            })
            .collect();
        for processor_id in remove {
            if let Some(worker) = self.processors.remove(&processor_id) {
                for clip_id in self.clips.keys().copied().collect::<Vec<_>>() {
                    if let Some(pipeline) = self.clips.get_mut(&clip_id) {
                        if pipeline.processors.remove(&processor_id) {
                            self.deferred_resets.push((processor_id, clip_id));
                        }
                        pipeline.replay_pending.remove(&processor_id);
                        pipeline.ended_processors.remove(&processor_id);
                        pipeline.start_pending.remove(&processor_id);
                    }
                }
                for ends in self.pending_ends.values_mut() {
                    ends.retain(|(pid, _)| *pid != processor_id);
                }
                self.pending_ends.retain(|_, ends| !ends.is_empty());
                self.deferred_drops.push(worker.processor);
            }
        }
        for (processor_id, entry) in &state.document.processors {
            if !entry.enabled {
                continue;
            }
            if self.processors.contains_key(processor_id) {
                continue;
            }
            let Some(slot) = state.histories.get(processor_id) else {
                continue;
            };
            let (center_frequency, _) =
                entry.parameters.specific_parameters.band_center_bandwidth();
            let processor = entry.parameters.specific_parameters.create_processor(
                &self.device,
                &self.queue,
                self.group,
                self.target_bin_width_hz,
            );
            self.processors.insert(
                *processor_id,
                WorkerProcessor {
                    processor,
                    associated_clip: entry.associated_clip,
                    center_frequency,
                    start_time: entry.start_time,
                    end_time: entry.end_time,
                    processing_version: entry.processing_version,
                    history_instance: slot.instance_id,
                },
            );
        }
    }

    fn sync_clips(&mut self, state: &mut CoreState) {
        let present: BTreeSet<ClipId> = state.document.clips.keys().copied().collect();
        let remove_clips: Vec<ClipId> = self
            .clips
            .keys()
            .filter(|id| !present.contains(id))
            .copied()
            .collect();
        for clip_id in remove_clips {
            self.reset_clip_and_invalidate(state, clip_id);
        }

        let clip_ids: Vec<ClipId> = state.document.clips.keys().copied().collect();
        for clip_id in clip_ids {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let matching: BTreeSet<ProcessorId> = self
                .processors
                .iter()
                .filter(|(pid, worker)| {
                    worker.processes(clip_id, &shape.descriptor)
                        && state
                            .histories
                            .get(pid)
                            .is_some_and(|slot| slot.instance_id == worker.history_instance)
                })
                .map(|(pid, _)| *pid)
                .collect();

            if matching.is_empty() {
                self.pending_ends.remove(&clip_id);
                if let Some(pipeline) = self.clips.remove(&clip_id) {
                    Self::queue_pipeline_resets(&pipeline, &mut self.deferred_resets);
                    self.retired_pipelines.push(pipeline);
                }
                if state.processor_work.remove(&clip_id).is_some() {
                    state.invalidate_processor_clip(clip_id);
                }
                continue;
            }

            let work_missing = !state.processor_work.contains_key(&clip_id);
            let descriptor_version = state
                .document
                .clips
                .get(&clip_id)
                .map_or(0, |clip| clip.versions.processing_descriptor);
            let pipeline_bad = self.clips.get(&clip_id).is_none_or(|pipeline| {
                work_missing || pipeline.processing_descriptor_version != descriptor_version
            });

            if pipeline_bad {
                self.pending_ends.remove(&clip_id);
                if let Some(old) = self.clips.remove(&clip_id) {
                    Self::queue_pipeline_resets(&old, &mut self.deferred_resets);
                    self.retired_pipelines.push(old);
                }
                // Delete stale work and history so this rebuild is not an
                // orphan.
                state.processor_work.remove(&clip_id);
                state.invalidate_processor_clip(clip_id);
                let Some(mut pipeline) = ProcessorClipPipeline::new(
                    state,
                    clip_id,
                    shape.clone(),
                    &self.processors,
                    self.target_ms,
                    self.target_bin_width_hz,
                ) else {
                    continue;
                };
                for processor_id in matching.iter().copied() {
                    let Some(worker) = self.processors.get(&processor_id) else {
                        continue;
                    };
                    let start = worker.start_sample(&shape);
                    let processed_end = pipeline.stream.absolute_processed_end();
                    let end = worker.end_sample(&shape);
                    pipeline.processors.insert(processor_id);
                    pipeline.start_pending.insert(processor_id);
                    if pipeline.stream.processed_samples > 0 && start < processed_end {
                        pipeline.begin_replay(processor_id, start, &shape);
                    } else if pipeline.stream.finished && end.is_some_and(|e| processed_end >= e) {
                        pipeline.ended_processors.insert(processor_id);
                    }
                }
                pipeline.update_stream_end(&self.processors);
                self.clips.insert(clip_id, pipeline);
                state.invalidate_processor_clip(clip_id);
                self.publish_work(state, clip_id);
                continue;
            }

            let pipeline = self.clips.get_mut(&clip_id).expect("checked present above");
            let old_start = pipeline.shape.start_index;
            let new_start = shape.start_index;
            if new_start > old_start {
                pipeline.stream.handle_expiry(&shape, new_start);
                pipeline.shape = shape.clone();
            } else {
                if pipeline.shape.descriptor != shape.descriptor {
                    pipeline.shape.descriptor = shape.descriptor.clone();
                }
                if pipeline.shape.end_index != shape.end_index
                    || pipeline.shape.last_chunk_len != shape.last_chunk_len
                    || pipeline.shape.format != shape.format
                {
                    pipeline.shape = shape.clone();
                }
            }
            pipeline.stream.set_target_ms(self.target_ms);
            for progress in pipeline.replay_pending.values_mut() {
                progress.cadence.set_target_ms(self.target_ms);
            }
            pipeline.processing_descriptor_version = shape_version_processing(state, clip_id);
            pipeline.content_version = shape_version_content(state, clip_id);

            // Attach newly matching processors.
            let to_attach: Vec<ProcessorId> = matching
                .iter()
                .copied()
                .filter(|id| !pipeline.processors.contains(id))
                .collect();
            for processor_id in to_attach {
                let Some(worker) = self.processors.get(&processor_id) else {
                    continue;
                };
                let start = worker.start_sample(&shape);
                let processed_end = pipeline.stream.absolute_processed_end();
                if pipeline.stream.processed_samples == 0
                    && start < pipeline.stream.stream_start_sample
                {
                    pipeline.stream.restart_from_sample(&shape, start);
                }
                pipeline.processors.insert(processor_id);
                pipeline.start_pending.insert(processor_id);
                pipeline.ended_processors.remove(&processor_id);
                pipeline.update_stream_end(&self.processors);
                if pipeline.stream.processed_samples > 0 && start < processed_end {
                    pipeline.begin_replay(processor_id, start, &shape);
                } else if pipeline.stream.finished {
                    pipeline.start_pending.remove(&processor_id);
                    pipeline.ended_processors.insert(processor_id);
                }
            }

            // Detach processors that no longer match or whose versions changed.
            let detach: Vec<ProcessorId> = pipeline
                .processors
                .iter()
                .copied()
                .filter(|id| !matching.contains(id))
                .collect();
            for processor_id in detach {
                pipeline.processors.remove(&processor_id);
                pipeline.replay_pending.remove(&processor_id);
                pipeline.ended_processors.remove(&processor_id);
                pipeline.start_pending.remove(&processor_id);
                self.deferred_resets.push((processor_id, clip_id));
                if let Some(ends) = self.pending_ends.get_mut(&clip_id) {
                    ends.retain(|(pid, _)| *pid != processor_id);
                }
            }
            if self.pending_ends.get(&clip_id).is_some_and(Vec::is_empty) {
                self.pending_ends.remove(&clip_id);
            }
            pipeline
                .replay_pending
                .retain(|id, _| pipeline.processors.contains(id));
            pipeline
                .ended_processors
                .retain(|id| pipeline.processors.contains(id));
            pipeline.update_stream_end(&self.processors);
            self.publish_work(state, clip_id);
        }
    }

    fn publish_work(&self, state: &mut CoreState, clip_id: ClipId) {
        let Some(pipeline) = self.clips.get(&clip_id) else {
            state.processor_work.remove(&clip_id);
            return;
        };
        let mut attachments = BTreeMap::new();
        for processor_id in &pipeline.processors {
            let Some(worker) = self.processors.get(processor_id) else {
                continue;
            };
            attachments.insert(
                *processor_id,
                ProcessorAttachment {
                    processing_version: worker.processing_version,
                    replay_pending: pipeline.replay_pending.contains_key(processor_id),
                    ended: pipeline.ended_processors.contains(processor_id),
                },
            );
        }
        state.processor_work.insert(
            clip_id,
            ProcessorClipWork {
                clip_processing_descriptor_version: pipeline.processing_descriptor_version,
                clip_content_version: pipeline.content_version,
                stream_start_index: pipeline.shape.start_index,
                stream_start_sample: pipeline.stream.stream_start_sample,
                next_sample: pipeline.stream.next_sample,
                processed_samples: pipeline.stream.processed_samples,
                finished: pipeline.stream.finished,
                processed_end_chunk: pipeline.processed_end_chunk(),
                attachments,
            },
        );
    }

    fn select_work(&mut self, state: &mut CoreState) -> Option<ProcessorWorkItem> {
        // Mark processors whose ranges are complete and finish clips that have
        // no more samples. Their GPU flush and output publication run outside
        // the state lock as an end-only work item.
        let active_clips = state.active_clips();
        let clip_ids: Vec<ClipId> = self.clips.keys().copied().collect();
        for clip_id in clip_ids {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let active = active_clips.contains(&clip_id);
            let mut due_ends: Vec<(ProcessorId, usize)> = Vec::new();
            {
                let Some(pipeline) = self.clips.get_mut(&clip_id) else {
                    continue;
                };
                let ended_now: Vec<ProcessorId> = pipeline
                    .processors
                    .iter()
                    .copied()
                    .filter(|pid| {
                        !pipeline.ended_processors.contains(pid)
                            && !pipeline.replay_pending.contains_key(pid)
                            && self.processors.get(pid).is_some_and(|w| {
                                w.end_sample(&shape)
                                    .is_some_and(|end| pipeline.stream.next_sample >= end)
                            })
                    })
                    .collect();
                for pid in ended_now {
                    pipeline.ended_processors.insert(pid);
                    let never_started = pipeline.start_pending.remove(&pid);
                    if never_started {
                        continue;
                    }
                    if let Some(instance_id) = self
                        .processors
                        .get(&pid)
                        .map(|worker| worker.history_instance)
                    {
                        due_ends.push((pid, instance_id));
                    }
                }
                if matches!(
                    pipeline.stream.peek_batch(&shape, active),
                    BatchPeek::Finished
                ) && !pipeline.stream.finished
                {
                    pipeline.stream.finished = true;
                    for pid in pipeline.processors.iter().copied() {
                        if pipeline.replay_pending.contains_key(&pid) {
                            continue;
                        }
                        if pipeline.start_pending.remove(&pid) {
                            pipeline.ended_processors.insert(pid);
                            continue;
                        }
                        if pipeline.ended_processors.insert(pid)
                            && let Some(instance_id) = self
                                .processors
                                .get(&pid)
                                .map(|worker| worker.history_instance)
                        {
                            due_ends.push((pid, instance_id));
                        }
                    }
                }
            }
            if !due_ends.is_empty() {
                self.pending_ends
                    .entry(clip_id)
                    .or_default()
                    .extend(due_ends);
            }
        }
        // Publish any finish/end bookkeeping before choosing work.
        let clip_ids: Vec<ClipId> = self.clips.keys().copied().collect();
        for clip_id in clip_ids {
            self.publish_work(state, clip_id);
        }
        if let Some(clip_id) = self.pending_ends.keys().next().copied()
            && let Some(item) = self.take_end_work(state, clip_id)
        {
            return Some(item);
        }

        // Replay work first, in clip-id order. Each work item processes one
        // cadence batch so received chunks and spectrogram work keep their
        // priority between replay batches.
        let replay_candidates: Vec<(ClipId, ProcessorId)> = self
            .clips
            .iter()
            .filter_map(|(clip_id, pipeline)| {
                pipeline
                    .replay_pending
                    .keys()
                    .next()
                    .map(|processor_id| (*clip_id, *processor_id))
            })
            .collect();
        for (clip_id, processor_id) in replay_candidates {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let (range_start, end_sample, processed_end) = {
                let Some(pipeline) = self.clips.get(&clip_id) else {
                    continue;
                };
                let Some(worker) = self.processors.get(&processor_id) else {
                    if let Some(pipeline) = self.clips.get_mut(&clip_id) {
                        pipeline.replay_pending.remove(&processor_id);
                    }
                    continue;
                };
                (
                    worker.start_sample(&shape),
                    worker.end_sample(&shape),
                    pipeline.stream.absolute_processed_end(),
                )
            };
            let range_end = end_sample.map_or(processed_end, |end| processed_end.min(end));
            let next_batch = {
                let Some(pipeline) = self.clips.get_mut(&clip_id) else {
                    continue;
                };
                let Some(progress) = pipeline.replay_pending.get_mut(&processor_id) else {
                    continue;
                };
                if progress.next_sample < range_start {
                    progress.next_sample = range_start;
                }
                if progress.next_sample >= range_end {
                    None
                } else {
                    let required = progress.cadence.required_samples();
                    let remaining = (range_end - progress.next_sample) as u64;
                    let samples = remaining.min(required);
                    Some((progress.next_sample, samples, samples < required))
                }
            };
            let Some((start_sample, samples, is_tail)) = next_batch else {
                let mut end_instance = None;
                {
                    let pipeline = self.clips.get_mut(&clip_id).unwrap();
                    pipeline.replay_pending.remove(&processor_id);
                    let end_reached = pipeline.stream.finished
                        || end_sample.is_some_and(|end| processed_end >= end || range_start >= end);
                    if end_reached && pipeline.processors.contains(&processor_id) {
                        pipeline.ended_processors.insert(processor_id);
                        let never_started = pipeline.start_pending.remove(&processor_id);
                        if !never_started {
                            end_instance = self
                                .processors
                                .get(&processor_id)
                                .map(|worker| worker.history_instance);
                        }
                    }
                }
                if let Some(instance_id) = end_instance {
                    self.pending_ends
                        .entry(clip_id)
                        .or_default()
                        .push((processor_id, instance_id));
                }
                self.publish_work(state, clip_id);
                if self.pending_ends.contains_key(&clip_id)
                    && let Some(item) = self.take_end_work(state, clip_id)
                {
                    return Some(item);
                }
                continue;
            };
            let chunk_size = shape.descriptor.chunk_size.max(1) as i128;
            let first = start_sample.div_euclid(chunk_size) as isize;
            let last = (start_sample + samples as i128 - 1).div_euclid(chunk_size) as isize;
            let window = match state.clip_window(clip_id, first, last + 1) {
                Some(window) => window,
                None => {
                    let pipeline = self.clips.get_mut(&clip_id).unwrap();
                    pipeline.replay_pending.remove(&processor_id);
                    self.publish_work(state, clip_id);
                    continue;
                }
            };
            let token = self.make_token(state, clip_id, &window, Some((processor_id, range_end)));
            let start_processors = self
                .clips
                .get_mut(&clip_id)
                .map(|pipeline| pipeline.start_pending.iter().copied().collect::<Vec<_>>())
                .unwrap_or_default();
            if let Some(pipeline) = self.clips.get_mut(&clip_id) {
                pipeline.start_pending.clear();
            }
            return Some(ProcessorWorkItem {
                clip_id,
                processor_id: Some(processor_id),
                plan: BatchPlan {
                    samples,
                    is_tail,
                    start_sample,
                    start_time: shape.descriptor.reference_time
                        + start_sample as f64 / shape.descriptor.sample_rate,
                },
                window,
                token,
                replay: true,
                replay_end: range_end,
                start_processors,
                end_processors: Vec::new(),
                end_only: false,
            });
        }

        // Normal batches: choose earliest start time across clips.
        let active = state.active_clips();
        let clip_ids: Vec<ClipId> = self.clips.keys().copied().collect();
        let mut best: Option<(f64, ClipId, BatchPlan)> = None;
        for clip_id in clip_ids {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let Some(pipeline) = self.clips.get_mut(&clip_id) else {
                continue;
            };
            if pipeline.processors.is_empty()
                || !pipeline.replay_pending.is_empty()
                || pipeline.stream.finished
            {
                continue;
            }
            let active_clip = active.contains(&clip_id);
            if let BatchPeek::Ready(plan) = pipeline.stream.peek_batch(&shape, active_clip) {
                let replace = match &best {
                    None => true,
                    Some((time, id, _)) => {
                        plan.start_time < *time || (plan.start_time == *time && clip_id < *id)
                    }
                };
                if replace {
                    best = Some((plan.start_time, clip_id, plan));
                }
            }
        }
        let (_, clip_id, plan) = best?;
        let shape = ClipShape::from_state(state, clip_id)?;
        let chunk_size = shape.descriptor.chunk_size.max(1) as i128;
        let first = plan.start_sample.div_euclid(chunk_size) as isize;
        let last = (plan.start_sample + plan.samples as i128 - 1).div_euclid(chunk_size) as isize;
        let window = state.clip_window(clip_id, first, last + 1)?;
        let token = self.make_token(state, clip_id, &window, None);
        let start_processors = self
            .clips
            .get_mut(&clip_id)
            .map(|pipeline| pipeline.start_pending.iter().copied().collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(pipeline) = self.clips.get_mut(&clip_id) {
            pipeline.start_pending.clear();
        }
        Some(ProcessorWorkItem {
            clip_id,
            processor_id: None,
            plan,
            window,
            token,
            replay: false,
            replay_end: 0,
            start_processors,
            end_processors: Vec::new(),
            end_only: false,
        })
    }

    fn take_end_work(&mut self, state: &CoreState, clip_id: ClipId) -> Option<ProcessorWorkItem> {
        let end_processors = self.pending_ends.remove(&clip_id)?;
        if end_processors.is_empty() {
            return None;
        }
        let shape = ClipShape::from_state(state, clip_id)?;
        let window = ClipWindow {
            descriptor: shape.descriptor,
            start_index: shape.start_index,
            end_index: shape.end_index,
            chunks: Vec::new(),
        };
        let token = self.make_token(state, clip_id, &window, None);
        Some(ProcessorWorkItem {
            clip_id,
            processor_id: None,
            plan: BatchPlan {
                samples: 0,
                is_tail: true,
                start_sample: 0,
                start_time: 0.0,
            },
            window,
            token,
            replay: false,
            replay_end: 0,
            start_processors: Vec::new(),
            end_processors,
            end_only: true,
        })
    }

    fn make_token(
        &self,
        state: &CoreState,
        clip_id: ClipId,
        window: &ClipWindow,
        replay: Option<(ProcessorId, i128)>,
    ) -> ProcessorToken {
        let pipeline = self.clips.get(&clip_id).expect("selected pipeline");
        let chunks: Vec<(isize, ChunkId, usize)> = window
            .chunks
            .iter()
            .map(|(index, chunk)| {
                let chunk_id = state
                    .document
                    .clips
                    .get(&clip_id)
                    .and_then(|clip| clip.chunks.get(*index).copied())
                    .unwrap_or(usize::MAX);
                (*index, chunk_id, chunk.len())
            })
            .collect();
        let participants = pipeline
            .processors
            .iter()
            .filter_map(|pid| {
                let worker = self.processors.get(pid)?;
                Some((*pid, worker.processing_version, worker.history_instance))
            })
            .collect();
        let replay_processor = replay.map(|(pid, _)| {
            let worker = self.processors.get(&pid);
            (pid, worker.map_or(0, |w| w.history_instance))
        });
        ProcessorToken {
            document_id: state.document_id,
            processing_descriptor_version: pipeline.processing_descriptor_version,
            content_version: state
                .document
                .clips
                .get(&clip_id)
                .map_or(0, |clip| clip.versions.content),
            chunks,
            stream_start_index: pipeline.shape.start_index,
            stream_start_sample: pipeline.stream.stream_start_sample,
            next_sample: pipeline.stream.next_sample,
            processed_samples: pipeline.stream.processed_samples,
            finished: pipeline.stream.finished,
            replay_processor,
            participants,
        }
    }

    /// Execute one work item with no state lock held.
    pub(crate) fn execute(&mut self, item: &ProcessorWorkItem) -> ProcessorExecution {
        if item.end_only {
            let mut outputs: Vec<(ProcessorId, usize, Vec<ProcessorOutput>)> = Vec::new();
            for (processor_id, instance_id) in &item.end_processors {
                if let Some(worker) = self.processors.get_mut(processor_id) {
                    worker.processor.end_clip(item.clip_id);
                    let produced = worker.processor.take_outputs();
                    outputs.push((*processor_id, *instance_id, produced));
                }
            }
            return ProcessorExecution {
                outputs,
                failed: false,
            };
        }
        let mut outputs: Vec<(ProcessorId, usize, Vec<ProcessorOutput>)> = Vec::new();
        if !item.start_processors.is_empty()
            && let Some(pipeline) = self.clips.get(&item.clip_id)
        {
            let descriptor = pipeline.shape.descriptor.clone();
            for processor_id in &item.start_processors {
                if let Some(worker) = self.processors.get_mut(processor_id) {
                    worker.processor.start_clip(item.clip_id, &descriptor);
                }
            }
        }
        let failed = if item.replay {
            self.execute_replay(item, &mut outputs)
        } else {
            self.execute_batch(item, &mut outputs)
        };
        ProcessorExecution { outputs, failed }
    }

    fn execute_replay(
        &mut self,
        item: &ProcessorWorkItem,
        outputs: &mut Vec<(ProcessorId, usize, Vec<ProcessorOutput>)>,
    ) -> bool {
        let Some(processor_id) = item.processor_id else {
            return true;
        };
        let Some(worker_entry) = self.processors.get(&processor_id) else {
            return true;
        };
        let format = match self
            .clips
            .get(&item.clip_id)
            .and_then(|pipeline| pipeline.shape.format)
        {
            Some(format) => format,
            None => return true,
        };
        let instance_id = worker_entry.history_instance;
        let start_sample = item.plan.start_sample;
        let samples = item.plan.samples;
        let Some(pipeline) = self.clips.get_mut(&item.clip_id) else {
            return true;
        };
        let reset_front_end = pipeline
            .replay_pending
            .get(&processor_id)
            .is_none_or(|progress| !progress.started);
        pipeline.stream.ensure_input_capacity(&self.device, samples);
        let buffer = pipeline
            .stream
            .input_buffer
            .as_ref()
            .expect("input buffer allocated");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Clip replay batch"),
            });
        if let Err(error) = crate::clip_gpu::copy_clip_samples(
            &mut self.copy,
            &self.device,
            &mut encoder,
            &item.window,
            format,
            start_sample,
            samples,
            buffer,
        ) {
            log::error!("clip {}: replay assembly failed: {error}", item.clip_id);
            return true;
        }
        self.queue.submit([encoder.finish()]);
        let batch = BatchInput {
            buffer,
            format,
            samples,
            start_time: item.plan.start_time,
            reset_front_end,
        };
        let mut produced = Vec::new();
        if let Some(worker) = self.processors.get_mut(&processor_id) {
            worker.processor.begin_batch(item.clip_id, &batch);
            worker.processor.flush_clip(item.clip_id);
            produced.append(&mut worker.processor.take_outputs());
        }
        let mut finished_replay = false;
        if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
            if let Some(progress) = pipeline.replay_pending.get_mut(&processor_id) {
                let required = progress.cadence.required_samples();
                progress.next_sample = start_sample + samples as i128;
                progress.started = true;
                if samples == required {
                    progress.cadence.commit_batch();
                }
                finished_replay = samples < required || progress.next_sample >= item.replay_end;
            }
            if finished_replay {
                pipeline.replay_pending.remove(&processor_id);
                let in_list = pipeline.processors.contains(&processor_id);
                let end_reached = pipeline.stream.finished
                    || self
                        .processors
                        .get(&processor_id)
                        .and_then(|w| w.end_sample(&pipeline.shape))
                        .is_some_and(|end| pipeline.stream.absolute_processed_end() >= end);
                if in_list && end_reached && pipeline.ended_processors.insert(processor_id) {
                    if let Some(worker) = self.processors.get_mut(&processor_id) {
                        worker.processor.end_clip(item.clip_id);
                        produced.append(&mut worker.processor.take_outputs());
                    }
                }
            }
        }
        outputs.push((processor_id, instance_id, produced));
        false
    }

    fn execute_batch(
        &mut self,
        item: &ProcessorWorkItem,
        outputs: &mut Vec<(ProcessorId, usize, Vec<ProcessorOutput>)>,
    ) -> bool {
        let Some(shape) = self.clips.get(&item.clip_id).map(|p| p.shape.clone()) else {
            return true;
        };
        let ended_now: Vec<ProcessorId> = self
            .clips
            .get(&item.clip_id)
            .map(|pipeline| {
                pipeline
                    .processors
                    .iter()
                    .copied()
                    .filter(|pid| {
                        !pipeline.ended_processors.contains(pid)
                            && self.processors.get(pid).is_some_and(|w| {
                                w.end_sample(&shape)
                                    .is_some_and(|end| item.plan.start_sample >= end)
                            })
                    })
                    .collect()
            })
            .unwrap_or_default();
        for pid in ended_now {
            if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
                pipeline.ended_processors.insert(pid);
                if let Some(worker) = self.processors.get_mut(&pid) {
                    worker.processor.end_clip(item.clip_id);
                    let produced = worker.processor.take_outputs();
                    outputs.push((pid, worker.history_instance, produced));
                }
            }
        }
        let participants: Vec<ProcessorId> = self
            .clips
            .get(&item.clip_id)
            .map(|pipeline| {
                pipeline
                    .processors
                    .iter()
                    .copied()
                    .filter(|pid| {
                        !pipeline.ended_processors.contains(pid)
                            && self.processors.get(pid).is_some_and(|worker| {
                                worker.batch_in_range(&shape, item.plan.start_sample)
                            })
                    })
                    .collect()
            })
            .unwrap_or_default();
        if participants.is_empty() {
            if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
                pipeline.stream.drain_batch(&item.plan);
            }
            return false;
        }
        let Some(pipeline) = self.clips.get_mut(&item.clip_id) else {
            return true;
        };
        let assembly = {
            let stream = &mut pipeline.stream;
            stream.assemble_batch(
                &self.device,
                &self.queue,
                &mut self.copy,
                &item.window,
                &item.plan,
            )
        };
        let format = match assembly {
            Ok(format) => format,
            Err(error) => {
                log::error!("clip {} processor batch: {error}", item.clip_id);
                if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
                    pipeline.stream.error = Some(error);
                }
                return true;
            }
        };
        let buffer = pipeline
            .stream
            .input_buffer
            .as_ref()
            .expect("assembled batch has an input buffer");
        let batch = BatchInput {
            buffer,
            format,
            samples: item.plan.samples,
            start_time: item.plan.start_time,
            reset_front_end: false,
        };
        for pid in &participants {
            if let Some(worker) = self.processors.get_mut(pid) {
                worker.processor.begin_batch(item.clip_id, &batch);
            }
        }
        for pid in &participants {
            if let Some(worker) = self.processors.get_mut(pid) {
                worker.processor.flush_clip(item.clip_id);
                let produced = worker.processor.take_outputs();
                outputs.push((*pid, worker.history_instance, produced));
            }
        }
        if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
            pipeline.stream.drain_batch(&item.plan);
        }
        false
    }

    /// Validate and publish one executed work item under the state lock.
    pub(crate) fn commit(
        &mut self,
        state: &mut CoreState,
        item: ProcessorWorkItem,
        execution: ProcessorExecution,
    ) -> bool {
        if execution.failed {
            if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
                pipeline.stream.finished = true;
                if pipeline.stream.error.is_none() {
                    pipeline.stream.error = Some("processor batch execution failed".to_string());
                }
            }
            if self.validate_token_for_commit(state, &item) {
                self.publish_work(state, item.clip_id);
                return true;
            }
            state.invalidate_processor_clip(item.clip_id);
            if let Some(pipeline) = self.clips.remove(&item.clip_id) {
                Self::queue_pipeline_resets(&pipeline, &mut self.deferred_resets);
                self.retired_pipelines.push(pipeline);
            }
            self.needs_reset.insert(item.clip_id);
            return false;
        }
        let valid = self.validate_and_commit(state, &item, execution);
        if valid {
            self.publish_work(state, item.clip_id);
            return true;
        }
        // Failed or orphaned: drop buffered outputs, delete work and hot clip
        // state so the next loop resumes from an earlier valid point.
        state.invalidate_processor_clip(item.clip_id);
        if let Some(pipeline) = self.clips.remove(&item.clip_id) {
            Self::queue_pipeline_resets(&pipeline, &mut self.deferred_resets);
            self.retired_pipelines.push(pipeline);
        }
        self.needs_reset.insert(item.clip_id);
        false
    }

    fn validate_token_for_commit(&self, state: &CoreState, item: &ProcessorWorkItem) -> bool {
        let token = &item.token;
        if state.document_id != token.document_id
            || !state.document.clips.contains_key(&item.clip_id)
        {
            return false;
        }
        let Some(clip) = state.document.clips.get(&item.clip_id) else {
            return false;
        };
        if clip.versions.processing_descriptor != token.processing_descriptor_version
            || clip.versions.content != token.content_version
        {
            return false;
        }
        for (index, chunk_id, len) in &token.chunks {
            let Some(current_id) = clip.chunks.get(*index).copied() else {
                return false;
            };
            if current_id != *chunk_id {
                return false;
            }
            if state
                .chunks
                .get(state.document_id, *chunk_id)
                .is_none_or(|chunk| chunk.len() != *len)
            {
                return false;
            }
        }
        let Some(work) = state.processor_work.get(&item.clip_id) else {
            return false;
        };
        if work.stream_start_index != token.stream_start_index
            || work.stream_start_sample != token.stream_start_sample
            || work.next_sample != token.next_sample
            || work.processed_samples != token.processed_samples
            || work.finished != token.finished
            || work.clip_processing_descriptor_version != token.processing_descriptor_version
        {
            return false;
        }
        if let Some((pid, instance_id)) = token.replay_processor {
            let Some(entry) = state.document.processors.get(&pid) else {
                return false;
            };
            if !entry.enabled
                || !work.attachments.contains_key(&pid)
                || state
                    .histories
                    .get(&pid)
                    .is_none_or(|slot| slot.instance_id != instance_id)
            {
                return false;
            }
        }
        for (pid, processing_version, history_instance) in &token.participants {
            let Some(entry) = state.document.processors.get(pid) else {
                return false;
            };
            if !entry.enabled
                || entry.processing_version != *processing_version
                || state
                    .histories
                    .get(pid)
                    .is_none_or(|slot| slot.instance_id != *history_instance)
            {
                return false;
            }
        }
        true
    }

    fn validate_and_commit(
        &self,
        state: &mut CoreState,
        item: &ProcessorWorkItem,
        execution: ProcessorExecution,
    ) -> bool {
        if !self.validate_token_for_commit(state, item) {
            return false;
        }
        for (pid, instance_id, outputs) in execution.outputs {
            if !state.apply_processor_outputs(pid, instance_id, outputs) {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Spectrogram engine
// ---------------------------------------------------------------------------

struct SpectrogramClipPipeline {
    shape: ClipShape,
    stream: BatchStream,
    spectrogram: Option<SpectrogramPipeline>,
    spectrogram_descriptor_version: u64,
    content_version: u64,
    generation: u64,
}

fn shape_version_processing(state: &CoreState, clip_id: ClipId) -> u64 {
    state
        .document
        .clips
        .get(&clip_id)
        .map_or(0, |clip| clip.versions.processing_descriptor)
}

fn shape_version_content(state: &CoreState, clip_id: ClipId) -> u64 {
    state
        .document
        .clips
        .get(&clip_id)
        .map_or(0, |clip| clip.versions.content)
}

/// One spectrogram work item copied from state under the lock.
pub(crate) struct SpectrogramWorkItem {
    pub clip_id: ClipId,
    pub plan: BatchPlan,
    pub window: ClipWindow,
    token: SpectrogramToken,
}

#[derive(Clone, Debug)]
struct SpectrogramToken {
    document_id: u64,
    descriptor_version: u64,
    content_version: u64,
    chunks: Vec<(isize, ChunkId, usize)>,
    stream_start_index: isize,
    stream_start_sample: i128,
    next_sample: i128,
    processed_samples: u64,
    finished: bool,
}

/// Result of one spectrogram GPU batch, produced off-lock.
pub(crate) struct SpectrogramExecution {
    view: Option<crate::spectrogram_pipeline::SpectrogramViewMeta>,
    batch: Option<crate::spectrogram_pipeline::SpectrogramBatchData>,
    failed: bool,
}

pub struct SpectrogramEngine {
    device: Device,
    queue: Queue,
    copy: crate::ByteCopy,
    pipelines: Arc<PipelineCache>,
    clips: BTreeMap<ClipId, SpectrogramClipPipeline>,
    target_ms: f64,
    needs_reset: BTreeSet<ClipId>,
    retired_pipelines: Vec<SpectrogramClipPipeline>,
    finish_pending: BTreeSet<ClipId>,
    next_generation: u64,
}

impl SpectrogramClipPipeline {
    fn new(shape: ClipShape, target_ms: f64) -> SpectrogramClipPipeline {
        let quantum = spectrogram_quantum_samples(&shape.descriptor);
        let stream = BatchStream::new(&shape, quantum, target_ms, shape.sample_bounds().0, None);
        SpectrogramClipPipeline {
            shape,
            stream,
            spectrogram: None,
            spectrogram_descriptor_version: 0,
            content_version: 0,
            generation: 0,
        }
    }

    fn sync_descriptor(&mut self, descriptor: ClipDescriptor) {
        if self.shape.descriptor != descriptor {
            self.shape.descriptor = descriptor.clone();
            if let Some(spectrogram) = &mut self.spectrogram {
                *spectrogram.descriptor_mut() = descriptor;
            }
        }
    }

    fn handle_expiry(&mut self, shape: &ClipShape) {
        let new_start = shape.start_index;
        self.stream.handle_expiry(shape, new_start);
        if let Some(spectrogram) = &mut self.spectrogram {
            spectrogram.expire_to(new_start);
        }
        self.shape.start_index = new_start;
        if self.shape.end_index != shape.end_index
            || self.shape.last_chunk_len != shape.last_chunk_len
        {
            self.shape.end_index = shape.end_index;
            self.shape.last_chunk_len = shape.last_chunk_len;
            self.shape.format = shape.format;
        }
    }

    fn ensure_spectrogram(
        &mut self,
        device: &Device,
        queue: &Queue,
        pipelines: &Arc<PipelineCache>,
        max_batch_samples: u64,
    ) {
        if self.spectrogram.is_none() {
            let mut spectrogram = SpectrogramPipeline::new(
                device,
                queue,
                Arc::clone(pipelines),
                self.shape.descriptor.clone(),
                self.shape.start_index,
                max_batch_samples,
            );
            spectrogram.set_max_batch_samples(max_batch_samples);
            self.spectrogram = Some(spectrogram);
        }
    }

    fn build_view(&mut self) -> Option<crate::spectrogram_pipeline::SpectrogramViewMeta> {
        let generation = self.generation;
        let spectrogram = self.spectrogram.as_mut()?;
        spectrogram.set_span(self.shape.start_index, self.shape.end_index);
        spectrogram.set_progress(None);
        let mut view = spectrogram.view_meta(generation);
        if self.stream.error.is_some() {
            view.error = self.stream.error.clone();
        }
        Some(view)
    }

    fn finish(&mut self) {
        self.stream.finished = true;
        self.stream.release_working_buffers();
        if let Some(spectrogram) = &mut self.spectrogram {
            spectrogram.release_working_buffers();
        }
    }
}

impl SpectrogramEngine {
    pub fn new(device: Device, queue: Queue) -> SpectrogramEngine {
        let copy = crate::ByteCopy::new(&device).expect("could not create byte copy stage");
        SpectrogramEngine {
            device,
            queue,
            copy,
            pipelines: Arc::new(PipelineCache::new()),
            clips: BTreeMap::new(),
            target_ms: crate::preferences::DEFAULT_PROCESSING_BATCH_TARGET_MS,
            needs_reset: BTreeSet::new(),
            retired_pipelines: Vec::new(),
            finish_pending: BTreeSet::new(),
            next_generation: 1,
        }
    }

    /// Whether any clip has spectrogram rows still to calculate.
    pub(crate) fn has_pending_work(&self) -> bool {
        self.clips
            .values()
            .any(|pipeline| !pipeline.stream.finished)
    }

    /// Complete expensive buffer release and pipeline destruction after the
    /// state lock has been released.
    pub fn flush_deferred(&mut self) {
        for clip_id in std::mem::take(&mut self.finish_pending) {
            if let Some(pipeline) = self.clips.get_mut(&clip_id) {
                pipeline.finish();
            }
        }
        self.retired_pipelines.clear();
    }

    fn retire_pipeline(&mut self, clip_id: ClipId) {
        self.finish_pending.remove(&clip_id);
        if let Some(pipeline) = self.clips.remove(&clip_id) {
            self.retired_pipelines.push(pipeline);
        }
    }

    pub(crate) fn sync_and_select(&mut self, state: &mut CoreState) -> Option<SpectrogramWorkItem> {
        self.target_ms = state.batch_target_ms;
        if !self.needs_reset.is_empty() {
            let pending: Vec<ClipId> = self.needs_reset.iter().copied().collect();
            self.needs_reset.clear();
            for clip_id in pending {
                self.retire_pipeline(clip_id);
                state.invalidate_spectrogram_clip(clip_id);
            }
        }
        self.sync_clips(state);
        self.select_work(state)
    }

    fn publish_view(&mut self, state: &mut CoreState, clip_id: ClipId) {
        if let Some(pipeline) = self.clips.get_mut(&clip_id)
            && let Some(view) = pipeline.build_view()
        {
            state.spectrogram_views.insert(clip_id, Arc::new(view));
        }
    }

    fn publish_work(&self, state: &mut CoreState, clip_id: ClipId) {
        let Some(pipeline) = self.clips.get(&clip_id) else {
            state.spectrogram_work.remove(&clip_id);
            return;
        };
        state.spectrogram_work.insert(
            clip_id,
            SpectrogramClipWork {
                clip_spectrogram_descriptor_version: pipeline.spectrogram_descriptor_version,
                clip_content_version: pipeline.content_version,
                stream_start_index: pipeline.shape.start_index,
                stream_start_sample: pipeline.stream.stream_start_sample,
                next_sample: pipeline.stream.next_sample,
                processed_samples: pipeline.stream.processed_samples,
                finished: pipeline.stream.finished,
            },
        );
    }

    fn sync_clips(&mut self, state: &mut CoreState) {
        let present: BTreeSet<ClipId> = state.document.clips.keys().copied().collect();
        let remove: Vec<ClipId> = self
            .clips
            .keys()
            .filter(|id| !present.contains(id))
            .copied()
            .collect();
        for clip_id in remove {
            self.retire_pipeline(clip_id);
            state.spectrogram_work.remove(&clip_id);
            state.spectrogram_views.remove(&clip_id);
        }

        let clip_ids: Vec<ClipId> = state.document.clips.keys().copied().collect();
        for clip_id in clip_ids {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let descriptor_version = state
                .document
                .clips
                .get(&clip_id)
                .map_or(0, |clip| clip.versions.spectrogram_descriptor);
            let content_version = state
                .document
                .clips
                .get(&clip_id)
                .map_or(0, |clip| clip.versions.content);
            let work_missing = !state.spectrogram_work.contains_key(&clip_id);
            let pipeline_bad = self.clips.get(&clip_id).is_none_or(|pipeline| {
                work_missing || pipeline.spectrogram_descriptor_version != descriptor_version
            });
            if pipeline_bad {
                self.retire_pipeline(clip_id);
                state.invalidate_spectrogram_clip(clip_id);
                let mut pipeline = SpectrogramClipPipeline::new(shape, self.target_ms);
                pipeline.spectrogram_descriptor_version = descriptor_version;
                pipeline.content_version = content_version;
                pipeline.generation = self.next_generation;
                self.next_generation = self.next_generation.wrapping_add(1).max(1);
                self.clips.insert(clip_id, pipeline);
                self.publish_work(state, clip_id);
                self.publish_view(state, clip_id);
                continue;
            }

            let pipeline = self.clips.get_mut(&clip_id).expect("checked present above");
            pipeline.stream.set_target_ms(self.target_ms);
            pipeline.spectrogram_descriptor_version = descriptor_version;
            pipeline.content_version = content_version;
            let old_start = pipeline.shape.start_index;
            let mut descriptor_changed = false;
            if shape.start_index > old_start {
                pipeline.handle_expiry(&shape);
                descriptor_changed = true;
            }
            if pipeline.shape.descriptor != shape.descriptor {
                pipeline.sync_descriptor(shape.descriptor.clone());
                pipeline.shape.descriptor = shape.descriptor.clone();
                descriptor_changed = true;
            }
            if pipeline.shape.end_index != shape.end_index
                || pipeline.shape.last_chunk_len != shape.last_chunk_len
            {
                pipeline.shape.end_index = shape.end_index;
                pipeline.shape.last_chunk_len = shape.last_chunk_len;
                pipeline.shape.format = shape.format;
                descriptor_changed = true;
            }
            self.publish_work(state, clip_id);
            if descriptor_changed {
                self.publish_view(state, clip_id);
            }
        }
    }

    fn select_work(&mut self, state: &mut CoreState) -> Option<SpectrogramWorkItem> {
        let active = state.active_clips();
        let clip_ids: Vec<ClipId> = self.clips.keys().copied().collect();
        let mut finished = Vec::new();
        let mut best: Option<(f64, ClipId, BatchPlan)> = None;
        for clip_id in clip_ids {
            let Some(shape) = ClipShape::from_state(state, clip_id) else {
                continue;
            };
            let Some(pipeline) = self.clips.get(&clip_id) else {
                continue;
            };
            match pipeline
                .stream
                .peek_batch(&shape, active.contains(&clip_id))
            {
                BatchPeek::Waiting => {}
                BatchPeek::Finished => finished.push(clip_id),
                BatchPeek::Ready(plan) => {
                    let replace = match &best {
                        None => true,
                        Some((time, id, _)) => {
                            plan.start_time < *time || (plan.start_time == *time && clip_id < *id)
                        }
                    };
                    if replace {
                        best = Some((plan.start_time, clip_id, plan));
                    }
                }
            }
        }
        for clip_id in finished {
            let should_finish = self
                .clips
                .get(&clip_id)
                .is_some_and(|pipeline| !pipeline.stream.finished);
            if should_finish {
                if let Some(pipeline) = self.clips.get_mut(&clip_id) {
                    pipeline.stream.finished = true;
                }
                self.finish_pending.insert(clip_id);
                self.publish_work(state, clip_id);
                self.publish_view(state, clip_id);
            }
        }
        let (_, clip_id, plan) = best?;
        let shape = ClipShape::from_state(state, clip_id)?;
        let chunk_size = shape.descriptor.chunk_size.max(1) as i128;
        let first = plan.start_sample.div_euclid(chunk_size) as isize;
        let last = (plan.start_sample + plan.samples as i128 - 1).div_euclid(chunk_size) as isize;
        let window = state.clip_window(clip_id, first, last + 1)?;
        let pipeline = self.clips.get(&clip_id)?;
        let chunks: Vec<(isize, ChunkId, usize)> = window
            .chunks
            .iter()
            .map(|(index, chunk)| {
                let chunk_id = state
                    .document
                    .clips
                    .get(&clip_id)
                    .and_then(|clip| clip.chunks.get(*index).copied())
                    .unwrap_or(usize::MAX);
                (*index, chunk_id, chunk.len())
            })
            .collect();
        let token = SpectrogramToken {
            document_id: state.document_id,
            descriptor_version: pipeline.spectrogram_descriptor_version,
            content_version: state
                .document
                .clips
                .get(&clip_id)
                .map_or(0, |clip| clip.versions.content),
            chunks,
            stream_start_index: pipeline.shape.start_index,
            stream_start_sample: pipeline.stream.stream_start_sample,
            next_sample: pipeline.stream.next_sample,
            processed_samples: pipeline.stream.processed_samples,
            finished: pipeline.stream.finished,
        };
        Some(SpectrogramWorkItem {
            clip_id,
            plan,
            window,
            token,
        })
    }

    pub(crate) fn execute(&mut self, item: &SpectrogramWorkItem) -> SpectrogramExecution {
        let Some(pipeline) = self.clips.get_mut(&item.clip_id) else {
            return SpectrogramExecution {
                view: None,
                batch: None,
                failed: true,
            };
        };
        pipeline.stream.set_target_ms(self.target_ms);
        let max_batch = pipeline.stream.cadence.max_batch_samples();
        pipeline.ensure_spectrogram(&self.device, &self.queue, &self.pipelines, max_batch);
        if let Some(spectrogram) = &mut pipeline.spectrogram {
            spectrogram.set_max_batch_samples(max_batch);
        }
        let assembled = pipeline.stream.assemble_batch(
            &self.device,
            &self.queue,
            &mut self.copy,
            &item.window,
            &item.plan,
        );
        let format = match assembled {
            Ok(format) => format,
            Err(error) => {
                log::error!("clip {} spectrogram batch: {error}", item.clip_id);
                pipeline.stream.error = Some(error);
                pipeline.finish();
                return SpectrogramExecution {
                    view: None,
                    batch: None,
                    failed: true,
                };
            }
        };
        let chunks = item.plan.samples / pipeline.stream.quantum_samples as u64;
        let batch = if chunks > 0 {
            let buffer = pipeline
                .stream
                .input_buffer
                .as_ref()
                .expect("assembled batch has an input buffer");
            pipeline
                .spectrogram
                .as_mut()
                .expect("spectrogram initialized above")
                .process_batch(buffer, format, chunks as usize)
        } else {
            None
        };
        pipeline.stream.drain_batch(&item.plan);
        SpectrogramExecution {
            view: pipeline.build_view(),
            batch,
            failed: false,
        }
    }

    pub(crate) fn commit(
        &mut self,
        state: &mut CoreState,
        item: SpectrogramWorkItem,
        execution: SpectrogramExecution,
    ) -> bool {
        let token_valid = self.validate(state, &item);
        if token_valid {
            if execution.failed {
                if let Some(pipeline) = self.clips.get_mut(&item.clip_id) {
                    pipeline.stream.finished = true;
                }
                self.finish_pending.insert(item.clip_id);
                self.publish_work(state, item.clip_id);
                self.publish_view(state, item.clip_id);
                return true;
            }
            self.publish_work(state, item.clip_id);
            if let Some(batch) = execution.batch {
                let generation = self
                    .clips
                    .get(&item.clip_id)
                    .map_or(0, |pipeline| pipeline.generation);
                if state.spectrogram_handoff {
                    state.spectrogram_batches.insert(
                        crate::spectrogram_pipeline::SpectrogramBatch {
                            clip_id: item.clip_id,
                            generation,
                            first_row: batch.first_row,
                            fft_size: batch.fft_size,
                            rows: batch.rows,
                            powers: batch.powers,
                            levels: batch.levels,
                        },
                    );
                }
            }
            if let Some(view) = execution.view {
                state.spectrogram_views.insert(item.clip_id, Arc::new(view));
            }
            return true;
        }
        state.invalidate_spectrogram_clip(item.clip_id);
        self.retire_pipeline(item.clip_id);
        self.needs_reset.insert(item.clip_id);
        false
    }

    fn validate(&self, state: &CoreState, item: &SpectrogramWorkItem) -> bool {
        let token = &item.token;
        if state.document_id != token.document_id {
            return false;
        }
        let Some(clip) = state.document.clips.get(&item.clip_id) else {
            return false;
        };
        if clip.versions.spectrogram_descriptor != token.descriptor_version
            || clip.versions.content != token.content_version
        {
            return false;
        }
        for (index, chunk_id, len) in &token.chunks {
            let Some(current_id) = clip.chunks.get(*index).copied() else {
                return false;
            };
            if current_id != *chunk_id {
                return false;
            }
            if state
                .chunks
                .get(state.document_id, *chunk_id)
                .is_none_or(|chunk| chunk.len() != *len)
            {
                return false;
            }
        }
        let Some(work) = state.spectrogram_work.get(&item.clip_id) else {
            return false;
        };
        work.stream_start_index == token.stream_start_index
            && work.stream_start_sample == token.stream_start_sample
            && work.next_sample == token.next_sample
            && work.processed_samples == token.processed_samples
            && work.finished == token.finished
            && work.clip_spectrogram_descriptor_version == token.descriptor_version
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::Clip;
    use crate::hardware::RawIqSamples;
    use crate::processor::fm::FmProcessorParameters;
    use num_complex::Complex;

    fn descriptor(name: &str, fft_size: usize) -> ClipDescriptor {
        ClipDescriptor {
            name: name.to_string(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 256,
            fft_size,
            averaging_count: 1,
        }
    }

    fn tone_chunk() -> RawIqSamples {
        RawIqSamples::CF32(
            (0..256)
                .map(|index| {
                    let phase = index as f32 * 0.05;
                    Complex::new(0.8 * phase.cos(), 0.8 * phase.sin())
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    }

    fn state_with_clip(
        device: &Device,
        queue: &Queue,
        clip_descriptor: ClipDescriptor,
        chunks: usize,
    ) -> (CoreState, ClipId) {
        let mut state = CoreState::new(device.limits().max_storage_buffer_binding_size);
        let document_id = state.document_id;
        let clip_id = state.ids.clip();
        let mut clip = Clip::new(clip_descriptor);
        for _ in 0..chunks {
            let chunk_id = state.ids.chunk();
            state.chunks.insert(
                document_id,
                chunk_id,
                Chunk::upload(device, queue, &tone_chunk()),
            );
            clip.chunks.push_back(chunk_id);
        }
        state.document.clips.insert(clip_id, clip);
        (state, clip_id)
    }

    #[test]
    fn spectrogram_engine_discovers_work_and_rebuilds_after_descriptor_edit() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping spectrogram engine test");
            return;
        };
        let (mut state, clip_id) = state_with_clip(&device, &queue, descriptor("Clip", 256), 8);
        let mut engine = SpectrogramEngine::new(device, queue);
        for _ in 0..100 {
            let Some(item) = engine.sync_and_select(&mut state) else {
                break;
            };
            let execution = engine.execute(&item);
            assert!(execution.view.is_some() || execution.failed);
            assert!(engine.commit(&mut state, item, execution));
        }
        let work = state.spectrogram_work.get(&clip_id).unwrap();
        assert!(work.finished);
        assert_eq!(work.clip_spectrogram_descriptor_version, 0);
        let view = state.spectrogram_views.get(&clip_id).unwrap();
        assert_eq!(view.descriptor.fft_size, 256);
        assert!(state.spectrogram_batches.has_rows_for(clip_id));

        // A spectrogram-relevant descriptor change invalidates the view and
        // completed work synchronously; the engine later rebuilds it.
        let mut changed = state.document.clips[&clip_id].descriptor.clone();
        changed.fft_size = 512;
        assert_eq!(state.update_clip_descriptor(clip_id, changed), Some(true));
        assert!(!state.spectrogram_views.contains_key(&clip_id));
        assert!(!state.spectrogram_work.contains_key(&clip_id));
        assert!(!state.spectrogram_batches.has_rows_for(clip_id));

        for _ in 0..100 {
            let Some(item) = engine.sync_and_select(&mut state) else {
                break;
            };
            let execution = engine.execute(&item);
            assert!(engine.commit(&mut state, item, execution));
        }
        let work = state.spectrogram_work.get(&clip_id).unwrap();
        assert!(work.finished);
        assert_eq!(work.clip_spectrogram_descriptor_version, 1);
        let view = state.spectrogram_views.get(&clip_id).unwrap();
        assert_eq!(view.descriptor.fft_size, 512);

        // Deleting the clip removes the view; the engine has no work for it.
        state.delete_clips(&[clip_id]);
        assert!(engine.sync_and_select(&mut state).is_none());
        assert!(state.spectrogram_views.is_empty());
        assert!(state.spectrogram_work.is_empty());
        assert!(state.spectrogram_batches.is_empty());
    }

    #[test]
    fn processor_engine_publishes_completed_work_and_rejects_orphans() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping processor engine test");
            return;
        };
        let (mut state, clip_id) = state_with_clip(&device, &queue, descriptor("Clip", 256), 8);
        let processor_id = state.add_processor(crate::processor::ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: crate::processor::SpecificProcessorParameters::Fm(
                FmProcessorParameters::default(),
            ),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let mut engine = ProcessorEngine::new(device, queue);

        // Start the first work item, then invalidate the clip before commit.
        let item = engine.sync_and_select(&mut state).expect("work item");
        engine.flush_deferred();
        let execution = engine.execute(&item);
        let mut moved = state.document.clips[&clip_id].descriptor.clone();
        moved.reference_time += 5.0;
        state.update_clip_descriptor(clip_id, moved);
        assert!(
            !engine.commit(&mut state, item, execution),
            "work for an invalidated clip must not publish"
        );
        assert!(state.processor_work.is_empty());
        assert!(state.histories.contains_key(&processor_id));

        // The engine resumes from the new descriptor and completes the clip.
        for _ in 0..200 {
            let Some(item) = engine.sync_and_select(&mut state) else {
                break;
            };
            engine.flush_deferred();
            let execution = engine.execute(&item);
            assert!(engine.commit(&mut state, item, execution));
        }
        let work = state.processor_work.get(&clip_id).unwrap();
        assert!(work.finished);
        assert!(work.attachments.contains_key(&processor_id));
        assert!(!work.attachments[&processor_id].replay_pending);

        // Removing the processor and deleting the clip leaves no derived work.
        state.remove_processor(processor_id);
        assert!(engine.sync_and_select(&mut state).is_none());
        state.delete_clips(&[clip_id]);
        assert!(engine.sync_and_select(&mut state).is_none());
        assert!(state.processor_work.is_empty());
        assert!(state.spectrogram_work.is_empty());
    }

    #[test]
    fn processor_engine_ignores_transmit_clips_and_restarts_receive_clips() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping processor direction test");
            return;
        };
        let (mut state, clip_id) = state_with_clip(&device, &queue, descriptor("Clip", 256), 8);
        let processor_id = state.add_processor(crate::processor::ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: crate::processor::SpecificProcessorParameters::Fm(
                FmProcessorParameters::default(),
            ),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let mut engine = ProcessorEngine::new(device, queue);
        let run_to_completion = |engine: &mut ProcessorEngine, state: &mut CoreState| -> bool {
            let mut ran = false;
            for _ in 0..300 {
                let Some(item) = engine.sync_and_select(state) else {
                    break;
                };
                ran = true;
                engine.flush_deferred();
                let execution = engine.execute(&item);
                assert!(engine.commit(state, item, execution));
            }
            ran
        };
        assert!(run_to_completion(&mut engine, &mut state));
        assert!(state.processor_work[&clip_id].finished);

        let mut transmit = state.document.clips[&clip_id].descriptor.clone();
        transmit.direction = ClipDirection::Transmit;
        state.update_clip_descriptor(clip_id, transmit).unwrap();
        assert!(!state.processor_work.contains_key(&clip_id));
        assert!(
            engine.sync_and_select(&mut state).is_none(),
            "Transmit clips are ineligible for processor analysis"
        );
        engine.flush_deferred();
        assert!(state.processor_work.is_empty());

        let mut receive = state.document.clips[&clip_id].descriptor.clone();
        receive.direction = ClipDirection::Receive;
        state.update_clip_descriptor(clip_id, receive).unwrap();
        assert!(run_to_completion(&mut engine, &mut state));
        let work = state.processor_work.get(&clip_id).expect("receive work");
        assert!(work.finished);
        assert!(work.attachments.contains_key(&processor_id));
        assert!(!work.attachments[&processor_id].replay_pending);
    }

    #[test]
    fn processor_engine_starts_clips_after_unlocking_for_initial_work() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping deferred start test");
            return;
        };
        let (mut state, clip_id) = state_with_clip(&device, &queue, descriptor("Clip", 256), 8);
        let processor_id = state.add_processor(crate::processor::ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: crate::processor::SpecificProcessorParameters::Fm(
                FmProcessorParameters::default(),
            ),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let mut engine = ProcessorEngine::new(device, queue);
        let item = engine.sync_and_select(&mut state).expect("work item");
        assert!(
            item.start_processors.contains(&processor_id),
            "start_clip is deferred into the unlocked work item"
        );
        engine.flush_deferred();
        let execution = engine.execute(&item);
        assert!(engine.commit(&mut state, item, execution));
        assert!(state.processor_work.contains_key(&clip_id));
    }

    #[test]
    fn processor_replay_work_is_split_into_cadence_batches() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping replay batching test");
            return;
        };
        let (mut state, clip_id) = state_with_clip(&device, &queue, descriptor("Clip", 256), 256);
        let processor_id = state.add_processor(crate::processor::ProcessorParameters {
            name: "FM".into(),
            enabled: true,
            specific_parameters: crate::processor::SpecificProcessorParameters::Fm(
                FmProcessorParameters::default(),
            ),
            associated_clip: Some(clip_id),
            start_time: None,
            end_time: None,
        });
        let mut engine = ProcessorEngine::new(device, queue);
        let run_to_completion =
            |engine: &mut ProcessorEngine, state: &mut CoreState| -> Vec<(bool, u64)> {
                let mut items = Vec::new();
                for _ in 0..300 {
                    let Some(item) = engine.sync_and_select(state) else {
                        break;
                    };
                    items.push((item.replay, item.plan.samples));
                    engine.flush_deferred();
                    let execution = engine.execute(&item);
                    assert!(engine.commit(state, item, execution));
                }
                items
            };
        let initial = run_to_completion(&mut engine, &mut state);
        assert!(!initial.is_empty());
        assert!(state.processor_work[&clip_id].finished);

        // Changing a processor parameter replays the processed span one
        // cadence batch per work item rather than all at once.
        let mut parameters = state.document.processors[&processor_id].parameters.clone();
        match &mut parameters.specific_parameters {
            crate::processor::SpecificProcessorParameters::Fm(fm) => {
                fm.frequency += 10_000.0;
            }
            _ => unreachable!("expected FM processor"),
        }
        state
            .set_processor_parameters(processor_id, parameters)
            .expect("processor exists");
        let replay = run_to_completion(&mut engine, &mut state);
        let replay_batches: Vec<u64> = replay
            .iter()
            .filter_map(|(replay, samples)| replay.then_some(*samples))
            .collect();
        assert!(
            replay_batches.len() > 1,
            "replay should span multiple work items: {replay_batches:?}"
        );
        assert!(
            replay_batches.iter().all(|samples| *samples < 256 * 256),
            "a replay work item processed the whole clip: {replay_batches:?}"
        );
        let work = state.processor_work.get(&clip_id).expect("clip work");
        assert!(work.finished);
        assert!(!work.attachments[&processor_id].replay_pending);
    }
}
