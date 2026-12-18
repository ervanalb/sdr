//! Streaming spectrogram pipeline.
//!
//! Spectrogram computation runs on its own cadence, separate from the clip's
//! processor stream. Incoming samples are accumulated at the configured batch
//! target (15 ms by default), quantized to whole spectrogram FFT chunks, and
//! uploaded once per spectrogram batch to the spectrogram branch's own GPU
//! input buffer.
//!
//! The spectrogram branch itself is a streaming pipeline:
//!
//! 1. run the clip's power STFT on the spectrogram branch's own input buffer, producing spectra;
//! 2. concatenate any carried spectra from the previous batch and average
//!    whole display rows;
//! 3. run adaptive row quantiles and level smoothing;
//! 4. copy averaged rows into waterfall tile segment buffers.
//!
//! Variable batches mean the number of whole display rows per batch varies;
//! the partial row's spectra live in a small GPU carry buffer between batches.

use crate::{
    batch::IqFormat,
    document::{ClipDescriptor, ClipId},
    spectrogram_config::{
        ADAPTIVE_DB_CEILING, ADAPTIVE_DB_FLOOR, ADAPTIVE_HIGH_QUANTILE,
        ADAPTIVE_LEVEL_SMOOTHING_TIME_CONSTANT_SECONDS, ADAPTIVE_LOW_QUANTILE, ClipMemory,
        F32_BYTES, QUANTILE_VALUES_PER_GROUP, SEGMENT_HEIGHT, TILE_POWER_BYTES,
        steady_bytes_per_second, tile_bytes,
    },
    spectrogram_levels::{SpectrogramLevels, SpectrogramLevelsPipeline},
};
#[cfg(test)]
use std::cell::Cell;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use wgpu::{Buffer, BufferUsages, Device, Queue};
use wgpu_sdr::{
    RowQuantiles, Spectrogram, SpectrogramPipelines, SpectrumAverager, TypedBufferSlice,
};

/// Display-row index corresponding to `start_index`, so a rebuilt clip keeps
/// its original time range even after older chunks have expired.
pub(crate) fn initial_row(descriptor: &ClipDescriptor, start_index: isize) -> u64 {
    if start_index <= 0 {
        return 0;
    }
    let hop = descriptor.fft_size.max(1) as f64 / 2.0;
    let row_period = descriptor.averaging_count.max(1) as f64 * hop / descriptor.sample_rate;
    if !(row_period > 0.0) {
        return 0;
    }
    let elapsed = descriptor.time(start_index as f64) - descriptor.reference_time;
    (elapsed / row_period).floor().max(0.0) as u64
}

/// A tile segment shared with the GUI renderer.
#[derive(Clone)]
pub(crate) struct Segment {
    pub(crate) buffer: Buffer,
    pub(crate) first_row: u64,
    pub(crate) valid_rows: u32,
}

impl Segment {
    fn new(device: &Device, first_row: u64, fft_size: usize) -> Segment {
        Segment {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Segment Buffer"),
                size: tile_bytes(fft_size),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            first_row,
            valid_rows: 0,
        }
    }
}

/// GUI-side read-only view of one clip's spectrogram.
#[derive(Clone)]
pub struct ClipGraphics {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub end_index: isize,
    pub(crate) fft_size: usize,
    pub(crate) row_period: f64,
    pub(crate) segments: VecDeque<Segment>,
    pub(crate) levels_buffer: Buffer,
    pub(crate) memory: ClipMemory,
    /// `(processed, total)` source chunks while a settings rebuild is active.
    pub(crate) rebuild_progress: Option<(u64, u64)>,
    pub(crate) error: Option<String>,
}

impl ClipGraphics {
    pub(crate) fn row_time(&self, row: u64) -> f64 {
        self.descriptor.reference_time + row as f64 * self.row_period
    }

    /// Number of waterfall tile buffers currently allocated.
    pub fn allocated_segments(&self) -> u64 {
        self.segments.len() as u64
    }

    /// Unique display rows covered by the allocated tile segments.
    pub fn retained_rows(&self) -> u64 {
        let (Some(first), Some(last)) = (self.segments.front(), self.segments.back()) else {
            return 0;
        };
        (last.first_row + last.valid_rows as u64).saturating_sub(first.first_row)
    }

    /// Counted GPU memory for this clip.
    pub(crate) fn memory_usage(&self) -> ClipMemory {
        self.memory
    }

    pub(crate) fn steady_bytes_per_second(&self) -> u64 {
        steady_bytes_per_second(self.descriptor.sample_rate, self.descriptor.averaging_count)
    }
}

/// Shared store through which the processing worker publishes spectrogram
/// views and the GUI reads them.
#[derive(Clone, Default)]
pub struct SpectrogramStore {
    inner: Arc<Mutex<SpectrogramStoreInner>>,
}

#[derive(Default)]
struct SpectrogramStoreInner {
    clips: BTreeMap<ClipId, Arc<ClipGraphics>>,
}

impl SpectrogramStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SpectrogramStoreInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn publish(&self, clip_id: ClipId, view: ClipGraphics) {
        self.lock().clips.insert(clip_id, Arc::new(view));
    }

    pub fn remove(&self, clip_id: ClipId) {
        self.lock().clips.remove(&clip_id);
    }

    pub fn clear(&self) {
        self.lock().clips.clear();
    }

    pub fn snapshot(&self) -> BTreeMap<ClipId, Arc<ClipGraphics>> {
        self.lock().clips.clone()
    }
}

/// Device pipelines shared by every clip rendered with the same parameters.
#[derive(Debug, Default)]
pub(crate) struct PipelineCache {
    averagers: RefCell<HashMap<usize, SpectrumAverager>>,
    quantiles: RefCell<Option<RowQuantiles>>,
    levels: RefCell<HashMap<(u32, u32, u32), Arc<SpectrogramLevelsPipeline>>>,
    spectrograms_i8: RefCell<HashMap<usize, Arc<SpectrogramPipelines<i8>>>>,
    spectrograms_f32: RefCell<HashMap<usize, Arc<SpectrogramPipelines<f32>>>>,
    spectrograms_i16: RefCell<HashMap<(usize, u32), Arc<SpectrogramPipelines<i16>>>>,
    /// Number of pipeline objects actually built.
    #[cfg(test)]
    pub(crate) built: Cell<usize>,
}

impl PipelineCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn averager(&self, device: &Device, group_size: usize) -> SpectrumAverager {
        let mut averagers = self.averagers.borrow_mut();
        if let Some(averager) = averagers.get(&group_size) {
            return averager.clone();
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let averager =
            SpectrumAverager::new(device, group_size).expect("Could not create spectrum averager");
        averagers.insert(group_size, averager.clone());
        averager
    }

    fn quantiles(&self, device: &Device) -> RowQuantiles {
        let mut quantiles = self.quantiles.borrow_mut();
        if let Some(quantiles) = quantiles.as_ref() {
            return quantiles.clone();
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let created = RowQuantiles::new(
            device,
            ADAPTIVE_LOW_QUANTILE,
            ADAPTIVE_HIGH_QUANTILE,
            ADAPTIVE_DB_FLOOR,
            ADAPTIVE_DB_CEILING,
        )
        .expect("Could not create row quantiles processor");
        *quantiles = Some(created.clone());
        created
    }

    fn levels(
        &self,
        device: &Device,
        alpha: f32,
        db_floor: f32,
        db_ceiling: f32,
    ) -> Arc<SpectrogramLevelsPipeline> {
        let key = (alpha.to_bits(), db_floor.to_bits(), db_ceiling.to_bits());
        let mut levels = self.levels.borrow_mut();
        if let Some(pipeline) = levels.get(&key) {
            return Arc::clone(pipeline);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let pipeline = Arc::new(SpectrogramLevelsPipeline::new(
            device, alpha, db_floor, db_ceiling,
        ));
        levels.insert(key, Arc::clone(&pipeline));
        pipeline
    }

    fn spectrogram_i8(&self, device: &Device, chunk_size: usize) -> Arc<SpectrogramPipelines<i8>> {
        let mut pipelines = self.spectrograms_i8.borrow_mut();
        if let Some(shared) = pipelines.get(&chunk_size) {
            return Arc::clone(shared);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let shared = Arc::new(
            Spectrogram::<i8>::pipelines(device, chunk_size)
                .expect("Could not create i8 spectrogram pipelines"),
        );
        pipelines.insert(chunk_size, Arc::clone(&shared));
        shared
    }

    fn spectrogram_f32(
        &self,
        device: &Device,
        chunk_size: usize,
    ) -> Arc<SpectrogramPipelines<f32>> {
        let mut pipelines = self.spectrograms_f32.borrow_mut();
        if let Some(shared) = pipelines.get(&chunk_size) {
            return Arc::clone(shared);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let shared = Arc::new(
            Spectrogram::<f32>::pipelines(device, chunk_size)
                .expect("Could not create f32 spectrogram pipelines"),
        );
        pipelines.insert(chunk_size, Arc::clone(&shared));
        shared
    }

    fn spectrogram_i16(
        &self,
        device: &Device,
        chunk_size: usize,
        full_scale: f32,
    ) -> Arc<SpectrogramPipelines<i16>> {
        let mut pipelines = self.spectrograms_i16.borrow_mut();
        let key = (chunk_size, full_scale.to_bits());
        if let Some(shared) = pipelines.get(&key) {
            return Arc::clone(shared);
        }
        #[cfg(test)]
        self.built.set(self.built.get() + 1);
        let shared = Arc::new(
            Spectrogram::<i16>::pipelines(device, chunk_size, full_scale)
                .expect("Could not create i16 spectrogram pipelines"),
        );
        pipelines.insert(key, Arc::clone(&shared));
        shared
    }
}

enum SpectrogramKind {
    I8(Spectrogram<i8>),
    I16(Spectrogram<i16>),
    F32(Spectrogram<f32>),
}

impl SpectrogramKind {
    fn new(
        device: &Device,
        pipelines: &PipelineCache,
        chunk_size: usize,
        format: IqFormat,
    ) -> wgpu_sdr::Result<SpectrogramKind> {
        Ok(match format {
            IqFormat::Cs8 => SpectrogramKind::I8(Spectrogram::<i8>::with_pipelines(
                device,
                chunk_size,
                &pipelines.spectrogram_i8(device, chunk_size),
            )?),
            IqFormat::F32 => SpectrogramKind::F32(Spectrogram::<f32>::with_pipelines(
                device,
                chunk_size,
                &pipelines.spectrogram_f32(device, chunk_size),
            )?),
            IqFormat::Cs16 { .. } => SpectrogramKind::I16(Spectrogram::<i16>::with_pipelines(
                device,
                chunk_size,
                &pipelines.spectrogram_i16(device, chunk_size, format.full_scale()),
            )?),
        })
    }

    fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            SpectrogramKind::I8(processor) => processor.scratch_size(chunks),
            SpectrogramKind::I16(processor) => processor.scratch_size(chunks),
            SpectrogramKind::F32(processor) => processor.scratch_size(chunks),
        }
    }

    fn internal_buffer_bytes(&self) -> u64 {
        match self {
            SpectrogramKind::I8(processor) => processor.internal_buffer_bytes(),
            SpectrogramKind::I16(processor) => processor.internal_buffer_bytes(),
            SpectrogramKind::F32(processor) => processor.internal_buffer_bytes(),
        }
    }

    fn encode(
        &mut self,
        device: &Device,
        chunk_size: u64,
        input: &Buffer,
        chunks: u64,
        output: &Buffer,
        scratch: [wgpu::BufferSlice<'_>; 2],
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu_sdr::Result<()> {
        let frames = 2 * chunks;
        let output_bytes = frames * chunk_size * F32_BYTES;
        match self {
            SpectrogramKind::I8(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            SpectrogramKind::I16(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            SpectrogramKind::F32(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
        }
    }
}

fn storage_buffer(device: &Device, label: &str, size: u64) -> Buffer {
    buffer_with_usage(device, label, size, BufferUsages::STORAGE)
}

fn buffer_with_usage(device: &Device, label: &str, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage,
        mapped_at_creation: false,
    })
}

/// Worker-side streaming spectrogram compute for one clip.
pub(crate) struct SpectrogramPipeline {
    device: Device,
    queue: Queue,
    pipelines: Arc<PipelineCache>,
    descriptor: ClipDescriptor,
    fft_size: usize,
    frames_per_row: usize,
    row_period: f64,
    max_batch_samples: u64,
    max_spec_chunks: usize,
    max_spectra: usize,
    max_groups: usize,
    spectrogram: Option<SpectrogramKind>,
    format: Option<IqFormat>,
    spectrum_output: Buffer,
    scratch: [Buffer; 2],
    combined: Buffer,
    carry: Buffer,
    averaged: Buffer,
    quantiles_output: Buffer,
    averager: SpectrumAverager,
    quantiles: RowQuantiles,
    levels: SpectrogramLevels,
    carry_rows: u32,
    segments: VecDeque<Segment>,
    next_row: u64,
    start_index: isize,
    end_index: isize,
    rebuild_progress: Option<(u64, u64)>,
    error: Option<String>,
    /// Whether the batch working buffers are currently allocated.
    buffers_allocated: bool,
}

impl SpectrogramPipeline {
    pub(crate) fn new(
        device: &Device,
        queue: &Queue,
        pipelines: Arc<PipelineCache>,
        descriptor: ClipDescriptor,
        start_index: isize,
        max_batch_samples: u64,
    ) -> Self {
        let fft_size = descriptor.fft_size;
        assert!(
            tile_bytes(fft_size) <= device.limits().max_storage_buffer_binding_size,
            "waterfall tile ({} bytes for FFT size {}) exceeds the device's \
             max storage buffer binding size ({} bytes)",
            tile_bytes(fft_size),
            fft_size,
            device.limits().max_storage_buffer_binding_size,
        );

        let hop = fft_size as f64 / 2.0;
        let frames_per_row = descriptor.averaging_count.max(1);
        let row_period = frames_per_row as f64 * hop / descriptor.sample_rate;
        let next_row = initial_row(&descriptor, start_index);
        let min_max_alpha =
            (row_period / (ADAPTIVE_LEVEL_SMOOTHING_TIME_CONSTANT_SECONDS + row_period)) as f32;

        let averager = pipelines.averager(device, frames_per_row);
        let quantiles = pipelines.quantiles(device);
        let levels = SpectrogramLevels::with_pipeline(
            device,
            &pipelines.levels(
                device,
                min_max_alpha,
                ADAPTIVE_DB_FLOOR,
                ADAPTIVE_DB_CEILING,
            ),
        );

        let mut pipeline = SpectrogramPipeline {
            device: device.clone(),
            queue: queue.clone(),
            pipelines,
            fft_size,
            frames_per_row,
            row_period,
            max_batch_samples: max_batch_samples.max(1),
            max_spec_chunks: 1,
            max_spectra: 2,
            max_groups: 1,
            descriptor,
            spectrogram: None,
            format: None,
            spectrum_output: buffer_with_usage(
                device,
                "Waterfall Spectrum Buffer",
                4,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ),
            scratch: [
                storage_buffer(device, "Waterfall Scratch 0", 4),
                storage_buffer(device, "Waterfall Scratch 1", 4),
            ],
            combined: buffer_with_usage(
                device,
                "Waterfall Combined Spectra Buffer",
                4,
                BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            ),
            carry: buffer_with_usage(
                device,
                "Waterfall Spectra Carry Buffer",
                4,
                BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            ),
            averaged: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Averaged Buffer"),
                size: 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            quantiles_output: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Quantiles Buffer"),
                size: 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            averager,
            quantiles,
            levels,
            carry_rows: 0,
            segments: VecDeque::new(),
            next_row,
            start_index,
            end_index: start_index,
            rebuild_progress: None,
            error: None,
            buffers_allocated: false,
        };
        pipeline.resize_buffers();
        pipeline
    }

    fn resize_buffers(&mut self) {
        let max_spec_chunks = (self.max_batch_samples / self.fft_size as u64)
            .max(1)
            .min(u32::MAX as u64) as usize;
        let max_spectra = 2 * max_spec_chunks;
        let max_frames = self.frames_per_row.saturating_sub(1) + max_spectra;
        let max_groups = (max_frames / self.frames_per_row).max(1);
        let fft = self.fft_size as u64;
        let row_bytes = fft * F32_BYTES;
        let scratch_bytes = max_spectra as u64 * fft * 8;
        let spectrum_bytes = max_spectra as u64 * row_bytes;
        let combined_bytes = max_frames as u64 * row_bytes;
        let carry_bytes = self.frames_per_row.saturating_sub(1) as u64 * row_bytes;
        let averaged_bytes = max_groups as u64 * row_bytes;
        let quantiles_bytes = max_groups as u64 * QUANTILE_VALUES_PER_GROUP * F32_BYTES;

        let size_changed = !self.buffers_allocated
            || max_spec_chunks != self.max_spec_chunks
            || self.max_groups != max_groups;
        if !size_changed && self.max_batch_samples <= max_spec_chunks as u64 * fft {
            return;
        }

        let old_carry = self.carry.clone();
        let old_carry_rows = self.carry_rows;
        self.max_spec_chunks = max_spec_chunks;
        self.max_spectra = max_spectra;
        self.max_groups = max_groups;

        self.spectrum_output = buffer_with_usage(
            &self.device,
            "Waterfall Spectrum Buffer",
            spectrum_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        self.scratch = std::array::from_fn(|index| {
            storage_buffer(
                &self.device,
                &format!("Waterfall Scratch {index}"),
                scratch_bytes,
            )
        });
        self.combined = buffer_with_usage(
            &self.device,
            "Waterfall Combined Spectra Buffer",
            combined_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.carry = buffer_with_usage(
            &self.device,
            "Waterfall Spectra Carry Buffer",
            carry_bytes,
            BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.averaged = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Averaged Buffer"),
            size: averaged_bytes.max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.quantiles_output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Quantiles Buffer"),
            size: quantiles_bytes.max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        if old_carry_rows > 0 && carry_bytes > 0 {
            let bytes = old_carry_rows as u64 * row_bytes;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Waterfall carry resize"),
                });
            encoder.copy_buffer_to_buffer(&old_carry, 0, &self.carry, 0, bytes);
            self.queue.submit([encoder.finish()]);
        }

        self.buffers_allocated = true;
    }

    #[cfg(test)]
    pub(crate) fn working_buffers_allocated(&self) -> bool {
        self.buffers_allocated
    }

    /// Drop the per-batch working buffers and processor state now that no
    /// more samples will be processed for this clip.
    pub(crate) fn release_working_buffers(&mut self) {
        if !self.buffers_allocated && self.spectrogram.is_none() {
            return;
        }
        let device = self.device.clone();
        self.spectrum_output = buffer_with_usage(
            &device,
            "Waterfall Spectrum Buffer",
            4,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        self.scratch = std::array::from_fn(|index| {
            storage_buffer(&device, &format!("Waterfall Scratch {index}"), 4)
        });
        self.combined = buffer_with_usage(
            &device,
            "Waterfall Combined Spectra Buffer",
            4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.carry = buffer_with_usage(
            &device,
            "Waterfall Spectra Carry Buffer",
            4,
            BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        );
        self.averaged = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Averaged Buffer"),
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.quantiles_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Quantiles Buffer"),
            size: 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.spectrogram = None;
        self.format = None;
        self.carry_rows = 0;
        self.buffers_allocated = false;
    }

    pub(crate) fn set_max_batch_samples(&mut self, max_batch_samples: u64) {
        if max_batch_samples.max(1) == self.max_batch_samples {
            return;
        }
        self.max_batch_samples = max_batch_samples.max(1);
        if self.buffers_allocated {
            self.resize_buffers();
        }
    }

    pub(crate) fn set_span(&mut self, start_index: isize, end_index: isize) {
        self.start_index = start_index;
        self.end_index = end_index;
    }

    pub(crate) fn set_progress(&mut self, progress: Option<(u64, u64)>) {
        self.rebuild_progress = progress;
    }

    pub(crate) fn descriptor_mut(&mut self) -> &mut ClipDescriptor {
        &mut self.descriptor
    }

    pub(crate) fn expire_to(&mut self, new_start_index: isize) {
        let new_start_time = self.descriptor.time(new_start_index as f64);
        while let Some(segment) = self.segments.front() {
            let end_time = self.row_time(segment.first_row + segment.valid_rows as u64);
            if end_time <= new_start_time {
                let removed = self.segments.pop_front().unwrap();
                self.next_row = self
                    .next_row
                    .max(removed.first_row + removed.valid_rows as u64);
            } else {
                break;
            }
        }
        self.start_index = new_start_index;
        self.end_index = self.end_index.max(new_start_index);
    }

    fn row_time(&self, row: u64) -> f64 {
        self.descriptor.reference_time + row as f64 * self.row_period
    }

    fn internal_processor_bytes(&self) -> u64 {
        self.spectrogram
            .as_ref()
            .map_or(0, SpectrogramKind::internal_buffer_bytes)
    }

    pub(crate) fn view(&self) -> ClipGraphics {
        let tile = tile_bytes(self.fft_size);
        let tile_bytes_total = self.segments.len() as u64 * tile;
        ClipGraphics {
            descriptor: self.descriptor.clone(),
            start_index: self.start_index,
            end_index: self.end_index,
            fft_size: self.fft_size,
            row_period: self.row_period,
            segments: self.segments.clone(),
            levels_buffer: self.levels.buffer().clone(),
            memory: ClipMemory {
                tile_bytes: tile_bytes_total,
                processor_internal_bytes: self.internal_processor_bytes(),
            },
            rebuild_progress: self.rebuild_progress,
            error: self.error.clone(),
        }
    }

    /// Process `chunks` whole spectrogram FFT chunks from the shared uploaded
    /// input buffer. Returns the submission index when GPU work was queued.
    pub(crate) fn process_batch(
        &mut self,
        input: &Buffer,
        format: IqFormat,
        chunks: usize,
    ) -> Option<wgpu::SubmissionIndex> {
        if chunks == 0 {
            return None;
        }
        if chunks > self.max_spec_chunks {
            self.set_max_batch_samples(chunks as u64 * self.fft_size as u64);
        }
        match self.format {
            Some(existing) if existing != format => {
                let message = "waterfall clip received a different IQ sample format".to_string();
                log::error!("{message}");
                self.error.get_or_insert(message);
                return None;
            }
            None => {
                self.format = Some(format);
                match SpectrogramKind::new(&self.device, &self.pipelines, self.fft_size, format) {
                    Ok(spectrogram) => self.spectrogram = Some(spectrogram),
                    Err(error) => {
                        let message = format!("could not create waterfall spectrogram: {error}");
                        log::error!("{message}");
                        self.error.get_or_insert(message);
                        return None;
                    }
                }
            }
            _ => {}
        }
        if !self.buffers_allocated {
            self.resize_buffers();
        }

        let width = self.fft_size as u64;
        let row_bytes = width * TILE_POWER_BYTES;
        let new_rows = (2 * chunks) as u32;
        let chunks_u64 = chunks as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Waterfall GPU chain"),
            });

        let scratch_bytes = self
            .spectrogram
            .as_ref()
            .expect("format initialized spectrogram")
            .scratch_size(chunks_u64);
        if let Err(error) = self
            .spectrogram
            .as_mut()
            .expect("format initialized spectrogram")
            .encode(
                &self.device,
                width,
                input,
                chunks_u64,
                &self.spectrum_output,
                [
                    self.scratch[0].slice(0..scratch_bytes),
                    self.scratch[1].slice(0..scratch_bytes),
                ],
                &mut encoder,
            )
        {
            let message = format!("waterfall spectrogram encode failed: {error}");
            log::error!("{message}");
            self.error.get_or_insert(message);
            return None;
        }

        let frames_per_row = self.frames_per_row;
        let groups;
        let new_carry_rows;
        let mut average_input_buffer = &self.spectrum_output;
        let mut average_input_offset = 0u64;
        let average_input_rows;
        let mut combined_total_rows = 0usize;
        let mut carry_from_combined = false;

        if self.carry_rows == 0 {
            let total_rows = new_rows as usize;
            groups = total_rows / frames_per_row;
            new_carry_rows = (total_rows % frames_per_row) as u32;
            average_input_rows = (groups * frames_per_row) as u32;
            let full_rows = groups * frames_per_row;
            if full_rows < total_rows {
                encoder.copy_buffer_to_buffer(
                    &self.spectrum_output,
                    (full_rows as u64) * row_bytes,
                    &self.carry,
                    0,
                    ((total_rows - full_rows) as u64) * row_bytes,
                );
            }
        } else {
            let carry_bytes = self.carry_rows as u64 * row_bytes;
            encoder.copy_buffer_to_buffer(&self.carry, 0, &self.combined, 0, carry_bytes);
            encoder.copy_buffer_to_buffer(
                &self.spectrum_output,
                0,
                &self.combined,
                carry_bytes,
                new_rows as u64 * row_bytes,
            );
            let total_rows = self.carry_rows as usize + new_rows as usize;
            combined_total_rows = total_rows;
            groups = total_rows / frames_per_row;
            new_carry_rows = (total_rows % frames_per_row) as u32;
            average_input_buffer = &self.combined;
            average_input_offset = 0;
            average_input_rows = (groups * frames_per_row) as u32;
            carry_from_combined = true;
        }

        if groups > 0 {
            let averaged_bytes = groups as u64 * row_bytes;
            if let Err(error) = self.averager.encode(
                &self.device,
                TypedBufferSlice::new(
                    average_input_buffer.slice(
                        average_input_offset
                            ..average_input_offset + average_input_rows as u64 * row_bytes,
                    ),
                    [average_input_rows as u64, width, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.averaged.slice(0..averaged_bytes),
                    [groups as u64, width, 1],
                )
                .unwrap(),
                &mut encoder,
            ) {
                let message = format!("waterfall spectrum averaging failed: {error}");
                log::error!("{message}");
                self.error.get_or_insert(message);
                return None;
            }
            if let Err(error) = self.quantiles.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.averaged.slice(0..averaged_bytes),
                    [groups as u64, width, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.quantiles_output
                        .slice(0..groups as u64 * QUANTILE_VALUES_PER_GROUP * F32_BYTES),
                    [groups as u64, 2, 1],
                )
                .unwrap(),
                &mut encoder,
            ) {
                let message = format!("waterfall quantile reduction failed: {error}");
                log::error!("{message}");
                self.error.get_or_insert(message);
                return None;
            }

            let averaged = self.averaged.clone();
            for group in 0..groups {
                self.ensure_segment(&mut encoder);
                let (first_row, local_row) = {
                    let segment = self.segments.back_mut().unwrap();
                    let local_row = segment.valid_rows;
                    debug_assert!(local_row < SEGMENT_HEIGHT);
                    encoder.copy_buffer_to_buffer(
                        &averaged,
                        group as u64 * row_bytes,
                        &segment.buffer,
                        local_row as u64 * row_bytes,
                        row_bytes,
                    );
                    segment.valid_rows += 1;
                    (segment.first_row, local_row)
                };
                self.next_row = first_row + local_row as u64 + 1;
            }
            self.levels.encode(
                &self.device,
                &self.quantiles_output,
                groups as u32,
                &mut encoder,
            );
        }

        if new_carry_rows > 0 {
            let full_rows = groups * frames_per_row;
            if carry_from_combined {
                let leftover_start = full_rows as u64 * row_bytes;
                encoder.copy_buffer_to_buffer(
                    &self.combined,
                    leftover_start,
                    &self.carry,
                    0,
                    new_carry_rows as u64 * row_bytes,
                );
            }
        } else if combined_total_rows > 0 && carry_from_combined {
            // All combined rows were averaged, including the old carry.
        }

        self.carry_rows = new_carry_rows;
        Some(self.queue.submit([encoder.finish()]))
    }

    fn ensure_segment(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.segments.is_empty() {
            self.segments
                .push_back(Segment::new(&self.device, self.next_row, self.fft_size));
            return;
        }
        let (prev_first, prev_valid, prev_buffer) = {
            let last = self.segments.back().unwrap();
            (last.first_row, last.valid_rows as u64, last.buffer.clone())
        };
        if prev_valid < SEGMENT_HEIGHT as u64 {
            return;
        }
        let first_row = prev_first + prev_valid - 1;
        let mut segment = Segment::new(&self.device, first_row, self.fft_size);
        segment.valid_rows = 1;
        encoder.copy_buffer_to_buffer(
            &prev_buffer,
            (prev_valid - 1) * self.fft_size as u64 * TILE_POWER_BYTES,
            &segment.buffer,
            0,
            self.fft_size as u64 * TILE_POWER_BYTES,
        );
        self.segments.push_back(segment);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrogram_config::LEVEL_BUFFER_BYTES;

    fn descriptor() -> ClipDescriptor {
        ClipDescriptor {
            name: "Test".into(),
            frequency: 100e6,
            sample_rate: 48_000.0,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size: 128,
            averaging_count: 2,
        }
    }

    #[test]
    fn pipeline_buffers_fit_global_batch_capacity() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping spectrogram pipeline sizing test");
            return;
        };
        let mut descriptor = descriptor();
        descriptor.sample_rate = 2_400_000.0;
        descriptor.fft_size = 8192;
        let pipelines = Arc::new(PipelineCache::new());
        let pipeline = SpectrogramPipeline::new(
            &device,
            &queue,
            pipelines,
            descriptor.clone(),
            0,
            5 * 65_536,
        );
        assert_eq!(pipeline.max_spec_chunks, 40);
        let view = pipeline.view();
        assert_eq!(view.fft_size, 8192);
        assert_eq!(view.allocated_segments(), 0);
        assert!(pipeline.buffers_allocated);
        let mut pipeline = pipeline;
        pipeline.release_working_buffers();
        assert!(!pipeline.buffers_allocated);
        assert!(pipeline.spectrogram.is_none());
    }

    #[test]
    fn batch_variables_keep_partial_row_spectra_in_carry() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping spectrogram carry test");
            return;
        };
        let mut descriptor = descriptor();
        descriptor.averaging_count = 3;
        let pipelines = Arc::new(PipelineCache::new());
        let mut pipeline =
            SpectrogramPipeline::new(&device, &queue, pipelines, descriptor, 0, 2 * 128);
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("input"),
            size: 2 * 128 * 8,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // One FFT chunk produces two spectra; averaging count 3 carries two
        // spectra into the next batch, where one more completes a row.
        let first = pipeline.process_batch(&input, IqFormat::F32, 1).unwrap();
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(first),
                timeout: None,
            })
            .unwrap();
        assert_eq!(pipeline.carry_rows, 2);
        assert_eq!(pipeline.segments.len(), 0);
        let second = pipeline.process_batch(&input, IqFormat::F32, 1).unwrap();
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(second),
                timeout: None,
            })
            .unwrap();
        assert_eq!(pipeline.carry_rows, 1);
        assert_eq!(pipeline.segments.len(), 1);
        assert_eq!(pipeline.segments[0].valid_rows, 1);
    }

    fn test_view(device: &Device, error: Option<&str>) -> ClipGraphics {
        let levels_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test levels"),
            size: LEVEL_BUFFER_BYTES,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        ClipGraphics {
            descriptor: descriptor(),
            start_index: 0,
            end_index: 0,
            fft_size: 128,
            row_period: 0.01,
            segments: VecDeque::new(),
            levels_buffer,
            memory: ClipMemory::default(),
            rebuild_progress: None,
            error: error.map(str::to_string),
        }
    }

    #[test]
    fn store_publishes_per_clip_errors_and_recovers_poisoned_lock() {
        let Some((device, _queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping spectrogram store test");
            return;
        };
        let store = SpectrogramStore::new();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = store.inner.lock().unwrap();
            panic!("poison store");
        }));
        assert!(store.inner.is_poisoned());

        store.publish(1, test_view(&device, Some("stream failed")));
        assert_eq!(store.snapshot()[&1].error.as_deref(), Some("stream failed"));

        store.publish(1, test_view(&device, None));
        assert!(
            store.snapshot()[&1].error.is_none(),
            "a clean view clears the clip error"
        );

        store.remove(1);
        assert!(store.snapshot().is_empty());
    }

    fn gpu() -> Option<(Device, Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr spectrogram pipeline test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }
}
