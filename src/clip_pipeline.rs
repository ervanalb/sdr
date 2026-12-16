//! Clip processing streams and independent engines.
//!
//! Each document clip has two independent streaming cadences on the analysis
//! worker:
//!
//! * a processor stream, quantized to the FM shared STFT FFT size, which
//!   uploads each batch to its own GPU buffer and delivers it to the clip's
//!   FM processor channels; and
//! * a spectrogram stream, quantized to the clip's spectrogram FFT size, which
//!   uploads each batch to its own GPU buffer and feeds the streaming
//!   spectrogram pipeline.
//!
//! Both cadences target the configured processing batch duration (15 ms by
//! default) but maintain independent accumulators, remainder buffers, input
//! buffers, and submissions. They run in separate worker engines so a
//! processor catch-up or late-join replay cannot stall spectrogram updates.
//!
//! Processors receive late-join replay batches through the processor upload
//! buffer: the replay resets the shared FM front end and advances only the
//! joining channel, leaving already-processed channels untouched.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use wgpu::{Buffer, BufferUsages, Device, Queue};

use crate::{
    batch::{BatchCadence, IqFormat, processor_quantum_samples, spectrogram_quantum_samples},
    document::{Clip, ClipDescriptor, ClipId, Document},
    processor::{BatchInput, Processor},
    spectrogram_pipeline::{PipelineCache, SpectrogramPipeline, SpectrogramStore},
};

pub type ProcessorInstanceId = usize;

struct WorkerProcessor {
    processor: Box<dyn Processor>,
    associated_clip: Option<ClipId>,
}

impl WorkerProcessor {
    fn processes(&self, clip_id: ClipId) -> bool {
        self.associated_clip
            .map_or(true, |associated| associated == clip_id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BatchPlan {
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

/// One sample stream's cadence accumulator, remainder buffer, and GPU upload
/// buffer. Processor and spectrogram streams each own an independent instance.
struct BatchStream {
    quantum_samples: usize,
    cadence: BatchCadence,
    input_buffer: Buffer,
    input_capacity_samples: u64,
    format: Option<IqFormat>,
    /// Samples fetched from the document but not yet emitted in a batch.
    pending_raw: Vec<u8>,
    /// Absolute sample coordinate of `pending_raw[0]`, relative to the clip's
    /// `reference_time`.
    pending_start_sample: i128,
    /// Next document chunk index to append to `pending_raw`.
    next_fetch_chunk: isize,
    /// Absolute sample coordinate where the current retained stream starts.
    stream_start_sample: i128,
    /// Number of samples emitted from this stream so far.
    processed_samples: u64,
    /// Chunk index this stream last synchronized with.
    source_start_index: isize,
    finished: bool,
    error: Option<String>,
}

impl BatchStream {
    fn new(device: &Device, clip: &Clip, quantum_samples: usize, target_ms: f64) -> BatchStream {
        let descriptor = &clip.descriptor;
        let quantum_samples = quantum_samples.max(1);
        let cadence = BatchCadence::new(target_ms, descriptor.sample_rate, quantum_samples);
        let input_capacity_samples = cadence.max_batch_samples().max(1);
        let input_buffer = create_input_buffer(device, input_capacity_samples);
        let start_index = clip.chunks.start_index();
        let start_sample = start_index as i128 * descriptor.chunk_size as i128;
        BatchStream {
            quantum_samples,
            cadence,
            input_buffer,
            input_capacity_samples,
            format: None,
            pending_raw: Vec::new(),
            pending_start_sample: start_sample,
            next_fetch_chunk: start_index,
            stream_start_sample: start_sample,
            processed_samples: 0,
            source_start_index: start_index,
            finished: false,
            error: None,
        }
    }

    fn ensure_input_capacity(&mut self, device: &Device, samples: u64) {
        if samples <= self.input_capacity_samples {
            return;
        }
        self.input_capacity_samples = samples;
        self.input_buffer = create_input_buffer(device, samples);
    }

    fn set_target_ms(&mut self, target_ms: f64, device: &Device) -> bool {
        if !self.cadence.set_target_ms(target_ms) {
            return false;
        }
        self.ensure_input_capacity(device, self.cadence.max_batch_samples());
        true
    }

    fn pending_samples(&self) -> u64 {
        match self.format {
            Some(format) => self.pending_raw.len() as u64 / format.bytes_per_sample() as u64,
            None => 0,
        }
    }

    fn fill_pending(&mut self, clip: &Clip) {
        let required = self.cadence.required_samples();
        while self.pending_samples() < required && self.next_fetch_chunk < clip.chunks.end_index() {
            let Some(chunk) = clip.chunks.get(self.next_fetch_chunk) else {
                self.next_fetch_chunk += 1;
                continue;
            };
            let format = IqFormat::of(chunk.as_ref());
            match self.format {
                Some(existing) if existing != format => {
                    let message = "clip stream received a different IQ sample format".to_string();
                    log::error!("{message}");
                    self.error.get_or_insert(message);
                    self.next_fetch_chunk += 1;
                    continue;
                }
                None => self.format = Some(format),
                _ => {}
            }
            self.pending_raw
                .extend_from_slice(IqFormat::bytes_of(chunk.as_ref()));
            self.next_fetch_chunk += 1;
        }
    }

    fn batch_start_time(&self, descriptor: &ClipDescriptor, start_sample: i128) -> f64 {
        descriptor.reference_time + start_sample as f64 / descriptor.sample_rate
    }

    fn peek_batch(&mut self, clip: &Clip, active: bool) -> BatchPeek {
        if self.finished {
            return BatchPeek::Waiting;
        }
        self.fill_pending(clip);
        let pending = self.pending_samples();
        let required = self.cadence.required_samples();
        let fetched_all = self.next_fetch_chunk >= clip.chunks.end_index();
        if pending >= required && required > 0 {
            let start_sample = self.pending_start_sample;
            return BatchPeek::Ready(BatchPlan {
                samples: required,
                is_tail: false,
                start_sample,
                start_time: self.batch_start_time(&clip.descriptor, start_sample),
            });
        }
        if !active && fetched_all {
            if pending > 0 {
                let start_sample = self.pending_start_sample;
                return BatchPeek::Ready(BatchPlan {
                    samples: pending,
                    is_tail: true,
                    start_sample,
                    start_time: self.batch_start_time(&clip.descriptor, start_sample),
                });
            }
            return BatchPeek::Finished;
        }
        BatchPeek::Waiting
    }

    /// Upload the batch's samples to this stream's own input buffer.
    fn upload_batch(
        &mut self,
        device: &Device,
        queue: &Queue,
        plan: &BatchPlan,
    ) -> Result<IqFormat, String> {
        let format = self
            .format
            .ok_or_else(|| "clip batch has no sample format".to_string())?;
        self.ensure_input_capacity(device, plan.samples);
        let byte_len = (plan.samples as usize)
            .saturating_mul(format.bytes_per_sample())
            .min(self.pending_raw.len());
        upload_bytes(queue, &self.input_buffer, &self.pending_raw[..byte_len]);
        Ok(format)
    }

    fn drain_batch(&mut self, plan: &BatchPlan) {
        let Some(format) = self.format else {
            return;
        };
        let bytes = plan.samples as usize * format.bytes_per_sample();
        let bytes = bytes.min(self.pending_raw.len());
        self.pending_raw.drain(..bytes);
        self.pending_start_sample += plan.samples as i128;
        self.processed_samples = self.processed_samples.saturating_add(plan.samples);
        if !plan.is_tail {
            self.cadence.commit_batch();
        }
    }

    fn absolute_processed_end(&self) -> i128 {
        self.stream_start_sample + self.processed_samples as i128
    }

    fn processed_end_chunk(&self, clip: &Clip) -> isize {
        if self.finished {
            return clip.chunks.end_index();
        }
        let chunk_size = clip.descriptor.chunk_size.max(1) as i128;
        let index = self.absolute_processed_end().div_euclid(chunk_size) as isize;
        index.clamp(clip.chunks.start_index(), clip.chunks.end_index())
    }

    fn handle_expiry(&mut self, clip: &Clip, new_start_index: isize) {
        let chunk_size = clip.descriptor.chunk_size.max(1) as i128;
        let new_start_sample = new_start_index as i128 * chunk_size;
        if new_start_sample > self.stream_start_sample {
            let processed_end = self.absolute_processed_end();
            if new_start_sample >= self.pending_start_sample {
                if let Some(format) = self.format {
                    let pending = self.pending_samples();
                    let drop_samples = (new_start_sample - self.pending_start_sample)
                        .min(pending as i128)
                        .max(0) as usize;
                    if drop_samples > 0 {
                        let bytes = drop_samples * format.bytes_per_sample();
                        self.pending_raw.drain(..bytes.min(self.pending_raw.len()));
                        self.pending_start_sample += drop_samples as i128;
                    }
                }
                if new_start_sample > self.pending_start_sample {
                    self.pending_raw.clear();
                    self.pending_start_sample = new_start_sample;
                }
                self.stream_start_sample = new_start_sample;
                self.processed_samples = 0;
            } else {
                self.stream_start_sample = new_start_sample;
                self.processed_samples = (processed_end - new_start_sample).max(0) as u64;
            }
        }
        self.next_fetch_chunk = self.next_fetch_chunk.max(new_start_index);
        self.source_start_index = new_start_index;
    }
}

/// One clip's processor cadence and attached FM processor channels.
struct ProcessorClipPipeline {
    clip_id: ClipId,
    descriptor: ClipDescriptor,
    stream: BatchStream,
    fm_processors: Vec<ProcessorInstanceId>,
    /// Attached processors that still need a catch-up replay.
    replay_pending: BTreeSet<ProcessorInstanceId>,
}

impl ProcessorClipPipeline {
    fn new(device: &Device, clip_id: ClipId, clip: &Clip, target_ms: f64) -> Self {
        let descriptor = clip.descriptor.clone();
        let quantum = processor_quantum_samples(&descriptor);
        let stream = BatchStream::new(device, clip, quantum, target_ms);
        ProcessorClipPipeline {
            clip_id,
            descriptor,
            stream,
            fm_processors: Vec::new(),
            replay_pending: BTreeSet::new(),
        }
    }

    fn processed_end_chunk(&self, clip: &Clip) -> isize {
        if self.fm_processors.is_empty() || self.stream.finished {
            return clip.chunks.end_index();
        }
        self.stream.processed_end_chunk(clip)
    }

    fn attach_processor(
        &mut self,
        processor_id: ProcessorInstanceId,
        processors: &mut BTreeMap<ProcessorInstanceId, WorkerProcessor>,
    ) {
        if self.fm_processors.contains(&processor_id) {
            return;
        }
        let Some(entry) = processors.get_mut(&processor_id) else {
            return;
        };
        if !entry.processes(self.clip_id) {
            return;
        }
        entry.processor.start_clip(self.clip_id, &self.descriptor);
        self.fm_processors.push(processor_id);
        if self.stream.processed_samples > 0 {
            self.replay_pending.insert(processor_id);
        } else {
            // A previously finished empty stream must re-evaluate the new
            // processor from the clip start.
            self.stream.finished = false;
        }
    }

    fn sync_descriptor(&mut self, descriptor: &ClipDescriptor) {
        if self.descriptor != *descriptor {
            self.descriptor = descriptor.clone();
        }
    }

    fn handle_expiry(&mut self, clip: &Clip, new_start_index: isize) {
        self.stream.handle_expiry(clip, new_start_index);
    }
}

/// One clip's spectrogram cadence and streaming spectrogram state.
struct SpectrogramClipPipeline {
    clip_id: ClipId,
    descriptor: ClipDescriptor,
    stream: BatchStream,
    spectrogram: SpectrogramPipeline,
    /// Total source chunks for an in-progress rebuild.
    rebuild_total_chunks: Option<u64>,
}

impl SpectrogramClipPipeline {
    fn new(
        device: &Device,
        queue: &Queue,
        pipelines: &Arc<PipelineCache>,
        clip_id: ClipId,
        clip: &Clip,
        target_ms: f64,
        rebuilding: bool,
    ) -> Self {
        let descriptor = clip.descriptor.clone();
        let start_index = clip.chunks.start_index();
        let quantum = spectrogram_quantum_samples(&descriptor);
        let stream = BatchStream::new(device, clip, quantum, target_ms);
        let spectrogram = SpectrogramPipeline::new(
            device,
            queue,
            Arc::clone(pipelines),
            descriptor.clone(),
            start_index,
            stream.cadence.max_batch_samples(),
        );
        SpectrogramClipPipeline {
            clip_id,
            descriptor,
            stream,
            spectrogram,
            rebuild_total_chunks: rebuilding.then(|| clip.chunks.len() as u64),
        }
    }

    fn set_target_ms(&mut self, target_ms: f64, device: &Device) {
        if self.stream.set_target_ms(target_ms, device) {
            let max_batch_samples = self.stream.cadence.max_batch_samples();
            self.spectrogram.set_max_batch_samples(max_batch_samples);
        }
    }

    fn rebuild_progress(&self) -> Option<(u64, u64)> {
        let total = self.rebuild_total_chunks?;
        let chunk_size = self.descriptor.chunk_size.max(1) as u64;
        let processed = (self.stream.processed_samples / chunk_size).min(total);
        if processed >= total || self.stream.finished {
            None
        } else {
            Some((processed, total))
        }
    }

    fn sync_descriptor(&mut self, descriptor: &ClipDescriptor) {
        if self.descriptor != *descriptor {
            self.descriptor = descriptor.clone();
            *self.spectrogram.descriptor_mut() = descriptor.clone();
        }
    }

    fn handle_expiry(&mut self, clip: &Clip, new_start_index: isize) {
        self.stream.handle_expiry(clip, new_start_index);
        self.spectrogram.expire_to(new_start_index);
    }

    fn publish(&mut self, store: &SpectrogramStore, clip: &Clip) {
        let progress = self.rebuild_progress();
        self.spectrogram
            .set_span(clip.chunks.start_index(), clip.chunks.end_index());
        self.spectrogram.set_progress(progress);
        store.publish(self.clip_id, self.spectrogram.view());
        if let Some(error) = &self.stream.error {
            store.set_error(Some(error.clone()));
        }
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

fn upload_bytes(queue: &Queue, buffer: &Buffer, bytes: &[u8]) {
    if bytes.len().is_multiple_of(4) {
        queue.write_buffer(buffer, 0, bytes);
    } else {
        let padded_len = bytes.len().next_multiple_of(4);
        let mut padded = vec![0u8; padded_len];
        padded[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(buffer, 0, &padded);
    }
}

/// Engine owning clip processor streams and worker-side processors.
pub struct ProcessorPipelineEngine {
    device: Device,
    queue: Queue,
    processors: BTreeMap<ProcessorInstanceId, WorkerProcessor>,
    clips: BTreeMap<ClipId, ProcessorClipPipeline>,
    target_ms: f64,
}

impl ProcessorPipelineEngine {
    pub fn new(device: Device, queue: Queue) -> ProcessorPipelineEngine {
        ProcessorPipelineEngine {
            device,
            queue,
            processors: BTreeMap::new(),
            clips: BTreeMap::new(),
            target_ms: crate::processor::fm::processing_batch_target_ms(),
        }
    }

    pub fn add_processor(
        &mut self,
        processor_id: ProcessorInstanceId,
        associated_clip: Option<ClipId>,
        processor: Box<dyn Processor>,
    ) {
        self.processors.insert(
            processor_id,
            WorkerProcessor {
                processor,
                associated_clip,
            },
        );
        for pipeline in self.clips.values_mut() {
            pipeline.attach_processor(processor_id, &mut self.processors);
        }
    }

    pub fn remove_processor(&mut self, processor_id: ProcessorInstanceId) {
        let Some(mut entry) = self.processors.remove(&processor_id) else {
            return;
        };
        for (clip_id, pipeline) in self.clips.iter_mut() {
            if pipeline.fm_processors.contains(&processor_id) {
                pipeline.fm_processors.retain(|id| *id != processor_id);
                pipeline.replay_pending.remove(&processor_id);
                entry.processor.end_clip(*clip_id);
            }
        }
    }

    pub fn set_target_ms(&mut self, target_ms: f64) {
        self.target_ms = target_ms;
        for pipeline in self.clips.values_mut() {
            pipeline.stream.set_target_ms(target_ms, &self.device);
        }
    }

    pub fn sync_document(&mut self, document: &Document, reset: bool) {
        let ProcessorPipelineEngine {
            device,
            processors,
            clips,
            target_ms,
            ..
        } = self;
        if reset {
            for entry in processors.values_mut() {
                entry.processor.reset();
            }
            clips.clear();
            for (clip_id, clip) in &document.clips {
                let needed = processors.values().any(|p| p.processes(*clip_id));
                if !needed {
                    continue;
                }
                let mut pipeline = ProcessorClipPipeline::new(device, *clip_id, clip, *target_ms);
                let ids: Vec<_> = processors.keys().copied().collect();
                for processor_id in ids {
                    pipeline.attach_processor(processor_id, processors);
                }
                clips.insert(*clip_id, pipeline);
            }
        } else {
            let missing: Vec<ClipId> = clips
                .keys()
                .filter(|clip_id| !document.clips.contains_key(clip_id))
                .copied()
                .collect();
            for clip_id in missing {
                if let Some(mut pipeline) = clips.remove(&clip_id) {
                    for processor_id in pipeline.fm_processors.drain(..) {
                        if let Some(entry) = processors.get_mut(&processor_id) {
                            entry.processor.end_clip(clip_id);
                        }
                    }
                    pipeline.replay_pending.clear();
                }
            }
            for (clip_id, clip) in &document.clips {
                if let Some(pipeline) = clips.get_mut(clip_id) {
                    pipeline.sync_descriptor(&clip.descriptor);
                    let ids: Vec<_> = processors.keys().copied().collect();
                    for processor_id in ids {
                        pipeline.attach_processor(processor_id, processors);
                    }
                } else {
                    let needed = processors.values().any(|p| p.processes(*clip_id));
                    if !needed {
                        continue;
                    }
                    let mut pipeline =
                        ProcessorClipPipeline::new(device, *clip_id, clip, *target_ms);
                    let ids: Vec<_> = processors.keys().copied().collect();
                    for processor_id in ids {
                        pipeline.attach_processor(processor_id, processors);
                    }
                    clips.insert(*clip_id, pipeline);
                }
            }
            for pipeline in clips.values_mut() {
                let live: Vec<_> = pipeline
                    .fm_processors
                    .iter()
                    .copied()
                    .filter(|processor_id| processors.contains_key(processor_id))
                    .collect();
                pipeline.fm_processors = live;
                pipeline
                    .replay_pending
                    .retain(|processor_id| processors.contains_key(processor_id));
            }
        }

        for pipeline in clips.values_mut() {
            pipeline.stream.set_target_ms(*target_ms, device);
        }
    }

    pub fn apply_expiry(&mut self, document: &Document) {
        let ProcessorPipelineEngine {
            processors, clips, ..
        } = self;
        let missing: Vec<ClipId> = clips
            .keys()
            .filter(|clip_id| !document.clips.contains_key(clip_id))
            .copied()
            .collect();
        for clip_id in missing {
            if let Some(mut pipeline) = clips.remove(&clip_id) {
                for processor_id in pipeline.fm_processors.drain(..) {
                    if let Some(entry) = processors.get_mut(&processor_id) {
                        entry.processor.end_clip(clip_id);
                    }
                }
                pipeline.replay_pending.clear();
            }
        }
        for (clip_id, clip) in &document.clips {
            if let Some(pipeline) = clips.get_mut(clip_id) {
                pipeline.sync_descriptor(&clip.descriptor);
                let new_start = clip.chunks.start_index();
                if pipeline.stream.source_start_index != new_start {
                    pipeline.handle_expiry(clip, new_start);
                }
            }
        }
    }

    /// Process ready processor batches across clips in chronological order.
    /// Returns true when `should_stop` aborted the pass.
    pub fn advance(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        should_stop: &dyn Fn() -> bool,
    ) -> bool {
        let ProcessorPipelineEngine {
            device,
            queue,
            processors,
            clips,
            ..
        } = self;

        if process_replays(device, queue, processors, clips, document, should_stop) {
            return true;
        }

        loop {
            if should_stop() {
                return true;
            }
            let mut finished = Vec::new();
            let mut best: Option<(f64, ClipId, BatchPlan)> = None;
            for (clip_id, pipeline) in clips.iter_mut() {
                if pipeline.fm_processors.is_empty() {
                    continue;
                }
                let Some(clip) = document.clips.get(clip_id) else {
                    continue;
                };
                let active = active_clips.contains(clip_id);
                match pipeline.stream.peek_batch(clip, active) {
                    BatchPeek::Waiting => {}
                    BatchPeek::Finished => finished.push(*clip_id),
                    BatchPeek::Ready(plan) => {
                        let replace = match &best {
                            None => true,
                            Some((time, id, _)) => {
                                plan.start_time < *time
                                    || (plan.start_time == *time && *clip_id < *id)
                            }
                        };
                        if replace {
                            best = Some((plan.start_time, *clip_id, plan));
                        }
                    }
                }
            }
            for clip_id in finished {
                if let Some(pipeline) = clips.get_mut(&clip_id) {
                    if pipeline.stream.finished {
                        continue;
                    }
                    pipeline.stream.finished = true;
                    for processor_id in &pipeline.fm_processors {
                        if let Some(entry) = processors.get_mut(processor_id) {
                            entry.processor.end_clip(clip_id);
                        }
                    }
                }
            }
            let Some((_, clip_id, plan)) = best else {
                break;
            };
            if should_stop() {
                return true;
            }
            let Some(pipeline) = clips.get_mut(&clip_id) else {
                continue;
            };
            if let Err(error) = execute_processor_batch(device, queue, processors, pipeline, &plan)
            {
                log::error!("clip {clip_id} processor batch: {error}");
                pipeline.stream.error.get_or_insert(error);
                pipeline.stream.finished = true;
            } else {
                pipeline.stream.drain_batch(&plan);
            }
        }
        false
    }

    /// Per-clip processed end chunk index for processor-wait progress.
    pub fn processed_ends(&self, document: &Document) -> BTreeMap<ClipId, isize> {
        let mut ends = BTreeMap::new();
        for (clip_id, clip) in &document.clips {
            let end = self
                .clips
                .get(clip_id)
                .map_or(clip.chunks.end_index(), |pipeline| {
                    pipeline.processed_end_chunk(clip)
                });
            ends.insert(*clip_id, end);
        }
        ends
    }

    pub fn processor_ids(&self) -> Vec<ProcessorInstanceId> {
        self.processors.keys().copied().collect()
    }
}

/// Engine owning spectrogram streams and publishing views into a shared store.
pub struct SpectrogramEngine {
    device: Device,
    queue: Queue,
    pipelines: Arc<PipelineCache>,
    store: SpectrogramStore,
    clips: BTreeMap<ClipId, SpectrogramClipPipeline>,
    target_ms: f64,
}

impl SpectrogramEngine {
    pub fn new(device: Device, queue: Queue, store: SpectrogramStore) -> SpectrogramEngine {
        store.clear();
        SpectrogramEngine {
            device,
            queue,
            pipelines: Arc::new(PipelineCache::new()),
            store,
            clips: BTreeMap::new(),
            target_ms: crate::processor::fm::processing_batch_target_ms(),
        }
    }

    pub fn set_target_ms(&mut self, target_ms: f64) {
        self.target_ms = target_ms;
        for pipeline in self.clips.values_mut() {
            pipeline.set_target_ms(target_ms, &self.device);
        }
        for pipeline in self.clips.values_mut() {
            let progress = pipeline.rebuild_progress();
            pipeline.spectrogram.set_progress(progress);
            self.store
                .publish(pipeline.clip_id, pipeline.spectrogram.view());
        }
    }

    pub fn sync_document(&mut self, document: &Document, reset: bool) {
        let SpectrogramEngine {
            device,
            queue,
            pipelines,
            store,
            clips,
            target_ms,
        } = self;
        if reset {
            let old_ids: BTreeSet<ClipId> = clips.keys().copied().collect();
            clips.clear();
            store.clear();
            for (clip_id, clip) in &document.clips {
                let pipeline = SpectrogramClipPipeline::new(
                    device,
                    queue,
                    pipelines,
                    *clip_id,
                    clip,
                    *target_ms,
                    old_ids.contains(clip_id),
                );
                clips.insert(*clip_id, pipeline);
            }
        } else {
            let missing: Vec<ClipId> = clips
                .keys()
                .filter(|clip_id| !document.clips.contains_key(clip_id))
                .copied()
                .collect();
            for clip_id in missing {
                clips.remove(&clip_id);
                store.remove(clip_id);
            }
            for (clip_id, clip) in &document.clips {
                if let Some(pipeline) = clips.get_mut(clip_id) {
                    pipeline.sync_descriptor(&clip.descriptor);
                } else {
                    let pipeline = SpectrogramClipPipeline::new(
                        device, queue, pipelines, *clip_id, clip, *target_ms, false,
                    );
                    clips.insert(*clip_id, pipeline);
                }
            }
        }

        for pipeline in clips.values_mut() {
            pipeline.set_target_ms(*target_ms, device);
        }
        for pipeline in clips.values_mut() {
            if let Some(clip) = document.clips.get(&pipeline.clip_id) {
                pipeline.publish(store, clip);
            }
        }
    }

    pub fn apply_expiry(&mut self, document: &Document) {
        let SpectrogramEngine { store, clips, .. } = self;
        let missing: Vec<ClipId> = clips
            .keys()
            .filter(|clip_id| !document.clips.contains_key(clip_id))
            .copied()
            .collect();
        for clip_id in missing {
            clips.remove(&clip_id);
            store.remove(clip_id);
        }
        for (clip_id, clip) in &document.clips {
            if let Some(pipeline) = clips.get_mut(clip_id) {
                pipeline.sync_descriptor(&clip.descriptor);
                let new_start = clip.chunks.start_index();
                if pipeline.stream.source_start_index != new_start {
                    pipeline.handle_expiry(clip, new_start);
                }
                pipeline.publish(store, clip);
            }
        }
    }

    /// Process ready spectrogram batches across clips in chronological order.
    /// Returns true when `should_stop` aborted the pass.
    pub fn advance(
        &mut self,
        document: &Document,
        active_clips: &BTreeSet<ClipId>,
        should_stop: &dyn Fn() -> bool,
    ) -> bool {
        let SpectrogramEngine {
            device,
            queue,
            store,
            clips,
            ..
        } = self;
        loop {
            if should_stop() {
                return true;
            }
            let mut finished = Vec::new();
            let mut best: Option<(f64, ClipId, BatchPlan)> = None;
            for (clip_id, pipeline) in clips.iter_mut() {
                let Some(clip) = document.clips.get(clip_id) else {
                    continue;
                };
                let active = active_clips.contains(clip_id);
                match pipeline.stream.peek_batch(clip, active) {
                    BatchPeek::Waiting => {}
                    BatchPeek::Finished => finished.push(*clip_id),
                    BatchPeek::Ready(plan) => {
                        let replace = match &best {
                            None => true,
                            Some((time, id, _)) => {
                                plan.start_time < *time
                                    || (plan.start_time == *time && *clip_id < *id)
                            }
                        };
                        if replace {
                            best = Some((plan.start_time, *clip_id, plan));
                        }
                    }
                }
            }
            for clip_id in finished {
                if let Some(pipeline) = clips.get_mut(&clip_id) {
                    if pipeline.stream.finished {
                        continue;
                    }
                    pipeline.stream.finished = true;
                    if let Some(clip) = document.clips.get(&clip_id) {
                        pipeline.publish(store, clip);
                    }
                }
            }
            let Some((_, clip_id, plan)) = best else {
                break;
            };
            if should_stop() {
                return true;
            }
            let Some(clip) = document.clips.get(&clip_id) else {
                continue;
            };
            let Some(pipeline) = clips.get_mut(&clip_id) else {
                continue;
            };
            if let Err(error) = execute_spectrogram_batch(device, queue, pipeline, &plan) {
                log::error!("clip {clip_id} spectrogram batch: {error}");
                pipeline.stream.error.get_or_insert(error);
                pipeline.stream.finished = true;
            } else {
                pipeline.stream.drain_batch(&plan);
            }
            pipeline.publish(store, clip);
        }
        false
    }
}

fn execute_processor_batch(
    device: &Device,
    queue: &Queue,
    processors: &mut BTreeMap<ProcessorInstanceId, WorkerProcessor>,
    pipeline: &mut ProcessorClipPipeline,
    plan: &BatchPlan,
) -> Result<(), String> {
    let format = pipeline.stream.upload_batch(device, queue, plan)?;
    let fm_chunks = plan.samples / pipeline.stream.quantum_samples as u64;
    if fm_chunks == 0 || pipeline.fm_processors.is_empty() {
        return Ok(());
    }
    let batch = BatchInput {
        buffer: &pipeline.stream.input_buffer,
        format,
        samples: plan.samples,
        start_time: plan.start_time,
        reset_front_end: false,
    };
    for processor_id in &pipeline.fm_processors {
        if let Some(entry) = processors.get_mut(processor_id) {
            entry.processor.begin_batch(pipeline.clip_id, &batch);
        }
    }
    for processor_id in &pipeline.fm_processors {
        if let Some(entry) = processors.get_mut(processor_id) {
            entry.processor.flush_clip(pipeline.clip_id);
        }
    }
    Ok(())
}

fn execute_spectrogram_batch(
    device: &Device,
    queue: &Queue,
    pipeline: &mut SpectrogramClipPipeline,
    plan: &BatchPlan,
) -> Result<(), String> {
    let SpectrogramClipPipeline {
        stream,
        spectrogram,
        ..
    } = pipeline;
    let format = stream.upload_batch(device, queue, plan)?;
    let chunks = plan.samples / stream.quantum_samples as u64;
    let submission = if chunks > 0 {
        spectrogram.process_batch(&stream.input_buffer, format, chunks as usize)
    } else {
        None
    };
    if let Some(submission) = submission {
        if let Err(error) = device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        }) {
            log::debug!("spectrogram batch wait ended early: {error}");
        }
    }
    Ok(())
}

fn read_sample_range(clip: &Clip, format: IqFormat, start: i128, end: i128) -> Option<Vec<u8>> {
    if end <= start {
        return Some(Vec::new());
    }
    let chunk_size = clip.descriptor.chunk_size as i128;
    if chunk_size <= 0 {
        return None;
    }
    let bytes_per_sample = format.bytes_per_sample() as i128;
    let expected = (end - start) * bytes_per_sample;
    if expected <= 0 || expected > usize::MAX as i128 {
        return None;
    }
    let mut out = Vec::with_capacity(expected as usize);
    let start_chunk = start.div_euclid(chunk_size) as isize;
    let end_chunk = (end - 1).div_euclid(chunk_size) as isize;
    for chunk_index in start_chunk..=end_chunk {
        let chunk = clip.chunks.get(chunk_index)?;
        if IqFormat::of(chunk.as_ref()) != format {
            return None;
        }
        let data = IqFormat::bytes_of(chunk.as_ref());
        let chunk_start = chunk_index as i128 * chunk_size;
        let local_start = (start.max(chunk_start) - chunk_start) as i128;
        let local_end = (end.min(chunk_start + chunk_size) - chunk_start) as i128;
        let byte_start = (local_start * bytes_per_sample) as usize;
        let byte_end = ((local_end * bytes_per_sample) as usize).min(data.len());
        if byte_start >= byte_end {
            continue;
        }
        out.extend_from_slice(&data[byte_start..byte_end]);
    }
    if out.len() != expected as usize {
        return None;
    }
    Some(out)
}

fn process_replays(
    device: &Device,
    queue: &Queue,
    processors: &mut BTreeMap<ProcessorInstanceId, WorkerProcessor>,
    clips: &mut BTreeMap<ClipId, ProcessorClipPipeline>,
    document: &Document,
    should_stop: &dyn Fn() -> bool,
) -> bool {
    let replay_ids: Vec<ClipId> = clips
        .iter()
        .filter(|(_, pipeline)| {
            !pipeline.replay_pending.is_empty() && pipeline.stream.processed_samples > 0
        })
        .map(|(clip_id, _)| *clip_id)
        .collect();
    for clip_id in replay_ids {
        if should_stop() {
            return true;
        }
        let Some(clip) = document.clips.get(&clip_id) else {
            continue;
        };
        let Some(pipeline) = clips.get(&clip_id) else {
            continue;
        };
        let Some(format) = pipeline.stream.format else {
            continue;
        };
        let replay_processors: Vec<_> = pipeline.replay_pending.iter().copied().collect();
        let range_start = pipeline.stream.stream_start_sample;
        let range_end = pipeline.stream.absolute_processed_end();
        let Some(bytes) = read_sample_range(clip, format, range_start, range_end) else {
            log::error!("clip {clip_id}: retained samples unavailable for replay");
            if let Some(pipeline) = clips.get_mut(&clip_id) {
                pipeline.replay_pending.clear();
            }
            continue;
        };
        let total_samples = bytes.len() as u64 / format.bytes_per_sample() as u64;
        let quantum = pipeline.stream.quantum_samples;
        let sample_rate = pipeline.descriptor.sample_rate;
        let reference_time = pipeline.descriptor.reference_time;
        let target_ms = pipeline.stream.cadence.target_ms();
        let mut cadence = BatchCadence::new(target_ms, sample_rate, quantum);
        let mut offset_samples = 0u64;
        let mut first_batch = true;
        while offset_samples < total_samples {
            let remaining = total_samples - offset_samples;
            let required = cadence.required_samples();
            let samples = remaining.min(required);
            let byte_start = offset_samples as usize * format.bytes_per_sample();
            let byte_end = (offset_samples + samples) as usize * format.bytes_per_sample();
            {
                let pipeline = clips.get_mut(&clip_id).unwrap();
                pipeline.stream.ensure_input_capacity(device, samples);
                upload_bytes(
                    queue,
                    &pipeline.stream.input_buffer,
                    &bytes[byte_start..byte_end],
                );
            }
            let start_sample = range_start + offset_samples as i128;
            let start_time = reference_time + start_sample as f64 / sample_rate;
            {
                let pipeline = clips.get_mut(&clip_id).unwrap();
                let batch = BatchInput {
                    buffer: &pipeline.stream.input_buffer,
                    format,
                    samples,
                    start_time,
                    reset_front_end: first_batch,
                };
                for processor_id in &replay_processors {
                    if let Some(entry) = processors.get_mut(processor_id) {
                        entry.processor.begin_batch(clip_id, &batch);
                    }
                }
                for processor_id in &replay_processors {
                    if let Some(entry) = processors.get_mut(processor_id) {
                        entry.processor.flush_clip(clip_id);
                    }
                }
            }
            offset_samples += samples;
            first_batch = false;
            if samples == required {
                cadence.commit_batch();
            } else {
                break;
            }
        }
        if let Some(pipeline) = clips.get_mut(&clip_id) {
            pipeline
                .replay_pending
                .retain(|processor_id| !replay_processors.contains(processor_id));
            if pipeline.stream.finished {
                for processor_id in &replay_processors {
                    if let Some(entry) = processors.get_mut(processor_id) {
                        entry.processor.end_clip(clip_id);
                    }
                }
                pipeline
                    .fm_processors
                    .retain(|processor_id| !replay_processors.contains(processor_id));
            }
        }
    }
    false
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::Chunk,
        hardware::RawIqSamples,
        processor::{
            Processor,
            fm::{FmMessage, FmProcessor, FmProcessorParameters},
        },
    };
    use num_complex::Complex;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, channel};

    fn gpu() -> Option<(Device, Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr clip pipeline test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn descriptor(name: &str) -> ClipDescriptor {
        ClipDescriptor {
            name: name.into(),
            frequency: 100e6,
            sample_rate: 20_000.0,
            reference_time: 0.0,
            chunk_size: 256,
            fft_size: 128,
            averaging_count: 2,
        }
    }

    fn document_with_samples(
        descriptor: ClipDescriptor,
        chunk_count: usize,
        base: f32,
    ) -> Document {
        let mut chunks = ChunkedDeque::new();
        for chunk_index in 0..chunk_count {
            let samples = (0..descriptor.chunk_size)
                .map(|index| {
                    let n = chunk_index * descriptor.chunk_size + index;
                    Complex::new(base + n as f32, -(n as f32))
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

    #[derive(Debug, Clone, PartialEq)]
    enum MockCall {
        Reset,
        Start(ClipId),
        End(ClipId),
        Begin {
            samples: u64,
            start_time: f64,
            reset_front_end: bool,
            format: IqFormat,
        },
        Flush,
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

        fn begin_batch(&mut self, _clip_id: ClipId, batch: &BatchInput<'_>) {
            self.calls.lock().unwrap().push(MockCall::Begin {
                samples: batch.samples,
                start_time: batch.start_time,
                reset_front_end: batch.reset_front_end,
                format: batch.format,
            });
        }

        fn flush_clip(&mut self, _clip_id: ClipId) {
            self.calls.lock().unwrap().push(MockCall::Flush);
        }

        fn end_clip(&mut self, clip_id: ClipId) {
            self.calls.lock().unwrap().push(MockCall::End(clip_id));
        }
    }

    fn mock() -> (Arc<Mutex<Vec<MockCall>>>, Box<dyn Processor>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            Arc::clone(&calls),
            Box::new(MockProcessor {
                calls: Arc::clone(&calls),
            }),
        )
    }

    fn begin_sizes(calls: &[MockCall]) -> Vec<u64> {
        calls
            .iter()
            .filter_map(|call| match call {
                MockCall::Begin { samples, .. } => Some(*samples),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn processor_and_spectrogram_streams_use_independent_cadences() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip pipeline test");
            return;
        };
        let store = SpectrogramStore::new();
        let mut spectrogram_engine =
            SpectrogramEngine::new(device.clone(), queue.clone(), store.clone());
        let mut engine = ProcessorPipelineEngine::new(device, queue);
        engine.set_target_ms(15.0);
        spectrogram_engine.set_target_ms(15.0);
        let (calls, processor) = mock();
        engine.add_processor(1, None, processor);
        let document = document_with_samples(descriptor("Clip"), 4, 0.1);
        engine.sync_document(&document, false);
        spectrogram_engine.sync_document(&document, false);
        assert!(!engine.advance(&document, &BTreeSet::new(), &|| false));
        assert!(!spectrogram_engine.advance(&document, &BTreeSet::new(), &|| false));

        let calls = calls.lock().unwrap().clone();
        assert!(matches!(calls.first(), Some(MockCall::Start(1))));
        assert!(matches!(calls.last(), Some(MockCall::End(1))));
        // Processor cadence quantizes to the 8-sample FM STFT FFT, independent
        // of the 128-sample spectrogram FFT.
        let sizes = begin_sizes(&calls);
        assert_eq!(sizes, vec![296, 304, 296, 128]);
        let flushes = calls
            .iter()
            .filter(|call| matches!(call, MockCall::Flush))
            .count();
        assert_eq!(flushes, sizes.len());
        let mut expected_start = 0.0;
        for call in &calls {
            if let MockCall::Begin {
                samples,
                start_time,
                reset_front_end,
                format,
            } = call
            {
                assert_eq!(*format, IqFormat::F32);
                assert!(!*reset_front_end);
                assert!((*start_time - expected_start).abs() < 1e-9);
                expected_start += *samples as f64 / 20_000.0;
            }
        }

        let pipeline = engine.clips.get(&1).expect("processor clip pipeline");
        assert_eq!(pipeline.stream.quantum_samples, 8);
        assert_eq!(pipeline.stream.processed_samples, 1024);
        let spectrogram_pipeline = spectrogram_engine
            .clips
            .get(&1)
            .expect("spectrogram clip pipeline");
        assert_eq!(spectrogram_pipeline.stream.quantum_samples, 128);
        assert_eq!(spectrogram_pipeline.stream.processed_samples, 1024);

        let snapshot = store.snapshot();
        let graphics = snapshot.get(&1).expect("published spectrogram view");
        assert_eq!(graphics.descriptor.name, "Clip");
        let rows: u64 = graphics
            .segments
            .iter()
            .map(|segment| segment.valid_rows as u64)
            .sum();
        assert_eq!(rows, 8, "1024 samples at FFT 128 and averaging 2");
        assert_eq!(graphics.end_index, 4);
    }

    #[test]
    fn late_join_replays_only_the_new_processor_then_streams_processor_batches() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip pipeline replay test");
            return;
        };
        let document = document_with_samples(descriptor("Clip"), 4, 0.1);
        let mut active = BTreeSet::new();
        active.insert(1);
        let mut engine = ProcessorPipelineEngine::new(device, queue);
        engine.set_target_ms(15.0);
        let (first_calls, first) = mock();
        engine.add_processor(1, None, first);
        engine.sync_document(&document, false);
        assert!(!engine.advance(&document, &active, &|| false));

        let first_initial = first_calls.lock().unwrap().clone();
        assert_eq!(begin_sizes(&first_initial), vec![296, 304, 296]);
        assert!(
            !first_initial
                .iter()
                .any(|call| matches!(call, MockCall::End(_)))
        );

        let (second_calls, second) = mock();
        engine.add_processor(2, None, second);
        engine.sync_document(&document, false);
        assert!(!engine.advance(&document, &active, &|| false));

        let first_after_replay = first_calls.lock().unwrap().clone();
        assert_eq!(
            first_after_replay, first_initial,
            "replay must not deliver batches to already-current processors"
        );
        let second_replay = second_calls.lock().unwrap().clone();
        assert!(matches!(second_replay.first(), Some(MockCall::Start(1))));
        assert_eq!(begin_sizes(&second_replay), vec![296, 304, 296]);
        let resets: Vec<bool> = second_replay
            .iter()
            .filter_map(|call| match call {
                MockCall::Begin {
                    reset_front_end, ..
                } => Some(*reset_front_end),
                _ => None,
            })
            .collect();
        assert_eq!(resets, vec![true, false, false]);
        assert!(
            !second_replay
                .iter()
                .any(|call| matches!(call, MockCall::End(_))),
            "an active clip replay stays open for live batches"
        );

        // Going inactive emits the remainder tail to both processors and ends
        // both clips.
        assert!(!engine.advance(&document, &BTreeSet::new(), &|| false));
        let first_final = first_calls.lock().unwrap().clone();
        let second_final = second_calls.lock().unwrap().clone();
        assert_eq!(begin_sizes(&first_final), vec![296, 304, 296, 128]);
        assert_eq!(begin_sizes(&second_final), vec![296, 304, 296, 128]);
        assert!(matches!(first_final.last(), Some(MockCall::End(1))));
        assert!(matches!(second_final.last(), Some(MockCall::End(1))));
        let second_resets: Vec<bool> = second_final
            .iter()
            .filter_map(|call| match call {
                MockCall::Begin {
                    reset_front_end, ..
                } => Some(*reset_front_end),
                _ => None,
            })
            .collect();
        assert_eq!(second_resets, vec![true, false, false, false]);
    }

    struct BlockingMock {
        entered: Option<std::sync::mpsc::Sender<()>>,
        release: Option<Receiver<()>>,
    }

    impl Processor for BlockingMock {
        fn reset(&mut self) {}
        fn start_clip(&mut self, _clip_id: ClipId, _descriptor: &ClipDescriptor) {}
        fn begin_batch(&mut self, _clip_id: ClipId, _batch: &BatchInput<'_>) {}
        fn flush_clip(&mut self, _clip_id: ClipId) {
            if let (Some(entered), Some(release)) = (self.entered.take(), self.release.take()) {
                let _ = entered.send(());
                let _ = release.recv();
            }
        }
        fn end_clip(&mut self, _clip_id: ClipId) {}
    }

    #[test]
    fn spectrogram_advances_while_processor_stream_is_blocked() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping independent engine test");
            return;
        };
        let store = SpectrogramStore::new();
        let mut spectrogram_engine =
            SpectrogramEngine::new(device.clone(), queue.clone(), store.clone());
        let mut processor_engine = ProcessorPipelineEngine::new(device, queue);
        let (entered_sender, entered_receiver) = channel();
        let (release_sender, release_receiver) = channel();
        processor_engine.set_target_ms(15.0);
        processor_engine.add_processor(
            1,
            None,
            Box::new(BlockingMock {
                entered: Some(entered_sender),
                release: Some(release_receiver),
            }),
        );
        let document = document_with_samples(descriptor("Clip"), 4, 0.1);
        processor_engine.sync_document(&document, false);
        spectrogram_engine.set_target_ms(15.0);
        spectrogram_engine.sync_document(&document, false);

        let thread_document = document.clone();
        let handle = std::thread::spawn(move || {
            assert!(!processor_engine.advance(&thread_document, &BTreeSet::new(), &|| false));
        });
        entered_receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("processor flush should start");

        assert!(!spectrogram_engine.advance(&document, &BTreeSet::new(), &|| false));
        let snapshot = store.snapshot();
        let graphics = snapshot.get(&1).expect("published spectrogram view");
        let rows: u64 = graphics
            .segments
            .iter()
            .map(|segment| segment.valid_rows as u64)
            .sum();
        assert_eq!(
            rows, 8,
            "spectrogram should advance while processor is blocked"
        );

        let _ = release_sender.send(());
        drop(release_sender);
        handle.join().expect("processor thread");
    }

    fn fm_descriptor() -> ClipDescriptor {
        ClipDescriptor {
            name: "FM late join".into(),
            frequency: 100e6,
            sample_rate: 48_000.0,
            reference_time: 0.0,
            chunk_size: 256,
            fft_size: 128,
            averaging_count: 2,
        }
    }

    fn fm_document() -> Document {
        let descriptor = fm_descriptor();
        let mut chunks = ChunkedDeque::new();
        for chunk_index in 0..24 {
            let samples = (0..descriptor.chunk_size)
                .map(|index| {
                    let n = chunk_index * descriptor.chunk_size + index;
                    let phase = std::f64::consts::TAU * 1_000.0 * n as f64 / descriptor.sample_rate;
                    Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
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

    fn fm_parameters(frequency: f64) -> FmProcessorParameters {
        FmProcessorParameters {
            frequency,
            bandwidth: 20e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        }
    }

    fn collect_fm_output(receiver: &Receiver<FmMessage>) -> (Vec<Complex<f32>>, Vec<f32>) {
        let mut iq = Vec::new();
        let mut audio = Vec::new();
        for message in receiver.try_iter() {
            if let FmMessage::PushChunk {
                iq_data,
                audio_data,
                ..
            } = message
            {
                iq.extend_from_slice(&iq_data);
                audio.extend_from_slice(&audio_data);
            }
        }
        (iq, audio)
    }

    fn assert_fm_close(
        actual: &(Vec<Complex<f32>>, Vec<f32>),
        expected: &(Vec<Complex<f32>>, Vec<f32>),
    ) {
        assert_eq!(actual.0.len(), expected.0.len());
        assert_eq!(actual.1.len(), expected.1.len());
        for (a, b) in actual.0.iter().zip(&expected.0) {
            assert!((a - b).norm() < 1e-4);
        }
        for (a, b) in actual.1.iter().zip(&expected.1) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn fm_late_join_replay_matches_solo_output() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM late-join replay test");
            return;
        };
        let document = fm_document();
        let mut active = BTreeSet::new();
        active.insert(1);
        let parameters = fm_parameters(100e6);

        // Solo reference from the start.
        let (solo_sender, solo_receiver) = channel();
        let solo_processor = FmProcessor::new(
            &parameters,
            solo_sender,
            &device,
            &queue,
            crate::processor::new_processor_group(),
        );
        let mut solo_engine = ProcessorPipelineEngine::new(device.clone(), queue.clone());
        solo_engine.set_target_ms(15.0);
        solo_engine.add_processor(1, None, Box::new(solo_processor));
        solo_engine.sync_document(&document, false);
        assert!(!solo_engine.advance(&document, &active, &|| false));
        let solo_output = collect_fm_output(&solo_receiver);

        // Engine with the first processor, then a late-joining second one.
        let group = crate::processor::new_processor_group();
        let (first_sender, first_receiver) = channel();
        let first_processor = FmProcessor::new(&parameters, first_sender, &device, &queue, group);
        let mut engine = ProcessorPipelineEngine::new(device.clone(), queue.clone());
        engine.set_target_ms(15.0);
        engine.add_processor(1, None, Box::new(first_processor));
        engine.sync_document(&document, false);
        assert!(!engine.advance(&document, &active, &|| false));
        let first_output = collect_fm_output(&first_receiver);

        let (late_sender, late_receiver) = channel();
        let late_processor = FmProcessor::new(&parameters, late_sender, &device, &queue, group);
        engine.add_processor(2, None, Box::new(late_processor));
        engine.sync_document(&document, false);
        assert!(!engine.advance(&document, &active, &|| false));

        let late_output = collect_fm_output(&late_receiver);
        assert!(
            !solo_output.0.is_empty(),
            "solo FM output should be nonempty"
        );
        assert_fm_close(&late_output, &solo_output);
        assert_fm_close(&first_output, &solo_output);
    }
}
