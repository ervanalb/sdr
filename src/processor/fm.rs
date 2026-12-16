use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque, btree_map::Entry},
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
};

use egui::{Align, Layout};
use num_complex::Complex;
use serde::{Deserialize, Serialize};
use wgpu_sdr::{
    FmDemodulator, Istft, RealIstft, RealResampler, RealStft, RowPowerSum, Stft, TypedBufferSlice,
};

use crate::{
    audio::{self, AudioBuffer, AudioOutput, FeedResult},
    chunked_deque::ChunkedDeque,
    document::{ClipDescriptor, ClipId},
    fm_perf::{self, Counter, Field},
    hardware::RawIqSamples,
    id_factory::IdFactory,
    processor::{Processor, ProcessorHistory, ProcessorUi},
    ui::{
        PlayState, StreamTransmissionResponse, TransmissionInspectorState, Viewport,
        frequency_drag_value, stream_transmission_ui,
    },
    ui_glyphs,
};
use std::any::Any;

type TransmissionId = usize;

pub const CHANNEL_MARGIN: f64 = 0.05; // Add 5% of channel bandwidth as margin on each side
const AUDIO_CUTOFF_FREQ: f64 = 22e3;
const TARGET_BIN_SIZE: f64 = 2.5e3;
/// Length of the baseband stream rows handed to the real STFT.
///
/// This only controls how the continuous baseband stream is repacked; it does
/// not change the channel's sample rate. It must be a power of two for
/// [`RealStft`].
const DEMOD_CHUNK: usize = 1024;

/// Maximum chunks a serialized deferred replay queues before submitting a
/// batch. It matches the analysis worker's production flush cadence, so the
/// rebuilt span never materializes whole in `raw`/`pending`.
const DEFERRED_REPLAY_MAX_PENDING_CHUNKS: usize = 64;

/// System-wide maximum span of IQ grouped into one GPU submission, in
/// microseconds. Sources of truth for the default and bounds live in
/// [`crate::preferences`]; this atomic is the worker-side copy so the analysis
/// thread and the UI never share a lock for it.
static BATCH_TARGET_MICROS: AtomicU64 = AtomicU64::new(15_000);

/// The configured batch target in milliseconds.
pub fn processing_batch_target_ms() -> f64 {
    BATCH_TARGET_MICROS.load(Ordering::Relaxed) as f64 / 1_000.0
}

/// Apply a new batch target to this process and to every live clip chain.
///
/// Changing the target never resets processor state; it only changes how many
/// whole FFT frames later submissions group.
pub fn set_processing_batch_target_ms(target_ms: f64) {
    let target_ms = crate::preferences::normalize_processing_batch_target_ms(target_ms);
    BATCH_TARGET_MICROS.store((target_ms * 1_000.0).round() as u64, Ordering::Relaxed);

    let chains: Vec<Arc<Mutex<ClipChain>>> = {
        let mut registry = clip_chains().lock().unwrap();
        registry.retain(|_, chain| chain.strong_count() > 0);
        registry.values().filter_map(Weak::upgrade).collect()
    };
    for chain in chains {
        if let Ok(mut chain) = chain.lock() {
            chain.set_batch_target_ms(target_ms);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FmProcessorParameters {
    pub frequency: f64,
    pub bandwidth: f64,
    pub squelch_db: f64,
    pub squelch_hysteresis_db: f64,
}

impl Default for FmProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: 100.0e6,
            bandwidth: 200e3,
            squelch_db: -100.0,
            squelch_hysteresis_db: 3.0,
        }
    }
}

impl FmProcessorParameters {
    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        let (sender, receiver) = channel();
        let processor = FmProcessor::new(self, sender, device, queue, group);
        let history = FmHistory::new(self.frequency, self.bandwidth, receiver);
        (Box::new(processor), Box::new(history))
    }

    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        ui.label("Frequency:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.frequency,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Bandwidth:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.bandwidth,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Squelch (dB):");
        changed |= ui
            .add(egui::DragValue::new(&mut self.squelch_db).suffix(" dB"))
            .changed();

        ui.label("Squelch Hysteresis (dB):");
        changed |= ui
            .add(egui::DragValue::new(&mut self.squelch_hysteresis_db).suffix(" dB"))
            .changed();

        changed
    }

    /// Apply a channel-plan preset to these parameters.
    ///
    /// `settings` is the plan's type-specific object. Missing fields keep the
    /// FM defaults; unknown fields are rejected so a typo is reported instead
    /// of silently ignored.
    pub fn apply_channel_preset(
        &mut self,
        frequency: f64,
        bandwidth: f64,
        settings: &serde_json::Value,
    ) -> Result<(), String> {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err("frequency must be finite and non-negative".to_string());
        }
        if !bandwidth.is_finite() || bandwidth <= 0.0 {
            return Err("bandwidth must be finite and positive".to_string());
        }

        let settings: FmChannelPresetSettings = if settings.is_null() {
            FmChannelPresetSettings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|error| format!("invalid FM channel settings: {error}"))?
        };
        if !settings.squelch_db.is_finite() || !settings.squelch_hysteresis_db.is_finite() {
            return Err("FM squelch settings must be finite".to_string());
        }

        self.frequency = frequency;
        self.bandwidth = bandwidth;
        self.squelch_db = settings.squelch_db;
        self.squelch_hysteresis_db = settings.squelch_hysteresis_db;
        Ok(())
    }
}

/// Type-specific `channels.json` settings for the FM processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FmChannelPresetSettings {
    squelch_db: f64,
    squelch_hysteresis_db: f64,
}

impl Default for FmChannelPresetSettings {
    fn default() -> Self {
        let defaults = FmProcessorParameters::default();
        Self {
            squelch_db: defaults.squelch_db,
            squelch_hysteresis_db: defaults.squelch_hysteresis_db,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleFormat {
    I8,
    F32,
}

impl SampleFormat {
    fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::I8 => 2,
            SampleFormat::F32 => 8,
        }
    }
}

/// A complex STFT selected by the input sample format.
enum StftKind {
    I8(Stft<i8>),
    F32(Stft<f32>),
}

impl StftKind {
    fn new(
        device: &wgpu::Device,
        chunk_size: usize,
        format: SampleFormat,
    ) -> wgpu_sdr::Result<Self> {
        Ok(match format {
            SampleFormat::I8 => StftKind::I8(Stft::<i8>::new(device, chunk_size)?),
            SampleFormat::F32 => StftKind::F32(Stft::<f32>::new(device, chunk_size)?),
        })
    }

    fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            StftKind::I8(processor) => processor.scratch_size(chunks),
            StftKind::F32(processor) => processor.scratch_size(chunks),
        }
    }

    fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            StftKind::I8(processor) => processor.reset_state(encoder),
            StftKind::F32(processor) => processor.reset_state(encoder),
        }
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        chunk_size: u64,
        input: &wgpu::Buffer,
        input_offset: u64,
        chunks: u64,
        output: &wgpu::Buffer,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu_sdr::Result<()> {
        let frames = 2 * chunks;
        let output_bytes = frames * chunk_size * 8;
        match self {
            StftKind::I8(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(input_offset..input_offset + chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            StftKind::F32(processor) => processor.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(input_offset..input_offset + chunks * processor.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
        }
    }
}

pub struct FmProcessor {
    parameters: FmProcessorParameters,
    clips: BTreeMap<ClipId, ClipProcessor>,
    sender: Sender<FmMessage>,
    transmission_id_factory: IdFactory,
    device: wgpu::Device,
    queue: wgpu::Queue,
    group: crate::processor::ProcessorGroup,
}

impl FmProcessor {
    pub fn new(
        parameters: &FmProcessorParameters,
        sender: Sender<FmMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> FmProcessor {
        FmProcessor {
            clips: BTreeMap::new(),
            parameters: parameters.clone(),
            sender,
            transmission_id_factory: IdFactory::default(),
            device: device.clone(),
            queue: queue.clone(),
            group,
        }
    }
}

impl Processor for FmProcessor {
    fn reset(&mut self) {
        self.clips.clear();
        self.sender.send(FmMessage::Reset).ok();
    }

    fn start_clip(&mut self, clip_id: ClipId, descriptor: &ClipDescriptor) {
        match self.clips.entry(clip_id) {
            Entry::Vacant(e) => {
                let created = fm_perf::span();
                let processor = ClipProcessor::new(
                    &self.device,
                    &self.queue,
                    self.group,
                    clip_id,
                    descriptor,
                    &self.parameters,
                );
                fm_perf::add(Field::ProcessorNew, created);
                if let Some(processor) = processor {
                    e.insert(processor);
                } else {
                    log::error!(
                        "failed to create GPU state for the FM processor on clip {clip_id}"
                    );
                }
            }
            Entry::Occupied(_) => {
                panic!("start_clip() called with a clip that already exists");
            }
        }
    }

    fn process_chunk(&mut self, clip_id: ClipId, index: isize, data: &RawIqSamples) {
        if let Some(processor) = self.clips.get_mut(&clip_id) {
            processor.process_chunk(index, data);
        }
    }

    fn flush(&mut self) {
        for processor in self.clips.values_mut() {
            processor.flush(&mut self.sender, &mut self.transmission_id_factory);
        }
    }

    fn end_clip(&mut self, clip_id: ClipId) {
        if let Some(mut processor) = self.clips.remove(&clip_id) {
            processor.finish(&mut self.sender, &mut self.transmission_id_factory);
        }
    }
}

/// One processor's channel in a clip's composite GPU chain.
type ChannelId = u64;

/// A queued input chunk. Every processor attached to a clip contributes to
/// the same entry, and the clip's shared STFT runs for it exactly once.
struct PendingChainChunk {
    chunk_index: isize,
    fft_chunks: usize,
    participants: Vec<ChannelId>,
    /// A catch-up replay for a processor that joined an advanced chain.
    replay: bool,
}

/// Buffered replay work for one channel that arrived behind an already-flushed
/// span of another channel's replay.
///
/// The replay span itself is not copied here: the active session's single
/// retained copy (`ClipChain::session_raw`) is shared by every deferred joiner.
/// Only live chunks past the session's replay frontier, which the retained
/// span cannot cover, keep a copy (`ClipChain::deferred_live`).
struct DeferredReplay {
    /// First chunk index this channel still needs. Indices below it were
    /// delivered to the channel before it fell behind the active session.
    missing_from: isize,
}

/// One replay chunk below the frontier that the active session's retained
/// span did not yet contain when a deferred channel offered it.
///
/// Normally `session_raw` covers the whole replay span. If the active owner is
/// unregistered before it replays that far, these copies keep the deferred
/// channel's span complete. An index is stored in at most one of
/// `session_raw` and `deferred_span`: when the owner later retains it, the
/// deferred copy is dropped.
struct DeferredSpanChunk {
    bytes: Vec<u8>,
    participants: Vec<ChannelId>,
}

/// One live chunk past the replay frontier offered by a deferred channel.
/// Shared by every deferred channel that offered the same index.
struct DeferredLiveChunk {
    bytes: Vec<u8>,
    participants: Vec<ChannelId>,
}

/// Parsed per-channel output waiting to be delivered by that channel's
/// processor on its next flush.
struct ChannelResult {
    chunk_index: isize,
    replay: bool,
    /// ISTFT rows that produced this result; lets split batch segments merge
    /// their energy with the correct weight.
    rows: u64,
    energy: f32,
    iq: Box<[Complex<f32>]>,
    audio: Box<[f32]>,
}

impl ChannelResult {
    fn empty(chunk_index: isize, replay: bool) -> Self {
        Self {
            chunk_index,
            replay,
            rows: 0,
            energy: 0.0,
            iq: Box::new([]),
            audio: Box::new([]),
        }
    }

    /// Merge `next` into `self` when both describe adjacent parts of the same
    /// document chunk (a chunk split across submissions to respect the batch
    /// target). The concatenation is identical to the unsplit chunk.
    fn merge(&mut self, next: ChannelResult) {
        let rows = self.rows + next.rows;
        self.energy = if rows == 0 {
            0.0
        } else {
            (self.energy * self.rows as f32 + next.energy * next.rows as f32) / rows as f32
        };
        self.rows = rows;
        if !next.iq.is_empty() {
            let mut iq = std::mem::take(&mut self.iq).into_vec();
            iq.extend_from_slice(&next.iq);
            self.iq = iq.into_boxed_slice();
        }
        if !next.audio.is_empty() {
            let mut audio = std::mem::take(&mut self.audio).into_vec();
            audio.extend_from_slice(&next.audio);
            self.audio = audio.into_boxed_slice();
        }
    }
}

/// Per-channel byte offsets at which a batch segment's outputs are staged.
#[derive(Clone, Copy, Default)]
struct StagingOffsets {
    iq: u64,
    audio: u64,
    power: u64,
}

/// Sizes and counts of one channel's contribution to a submitted chunk.
#[derive(Clone, Copy)]
struct ChannelEncoded {
    istft_rows: u64,
    iq_bytes: u64,
    power_bytes: u64,
    resampled_bytes: u64,
}

/// The GPU state for one processor channel. A clip owns one front-end STFT,
/// while every channel owns its own ISTFT and follow-on chain.
struct ChannelState {
    output_sample_rate: f64,
    demod_chunk: usize,
    audio_chunk: usize,
    /// Complex synthesis length of the channel's ISTFT.
    synthesis_len: usize,
    /// Batch capacity this channel's size-dependent buffers were allocated for.
    allocated_fft_chunks: usize,

    istft: Istft,
    istft_scratch: [wgpu::Buffer; 2],
    fm_demod: FmDemodulator,
    real_stft: RealStft,
    real_stft_scratch: wgpu::Buffer,
    real_istft: RealIstft,
    real_istft_scratch: [wgpu::Buffer; 2],
    resampler: RealResampler,
    row_power: RowPowerSum,

    istft_output: wgpu::Buffer,
    demod_output: wgpu::Buffer,
    real_stft_output: wgpu::Buffer,
    real_istft_output: wgpu::Buffer,
    resampler_output: wgpu::Buffer,
    power_output: wgpu::Buffer,

    iq_staging: wgpu::Buffer,
    audio_staging: wgpu::Buffer,
    power_staging: wgpu::Buffer,

    results: Vec<ChannelResult>,
}

impl ChannelState {
    fn new(
        device: &wgpu::Device,
        descriptor: &ClipDescriptor,
        parameters: &FmProcessorParameters,
        fft_size: usize,
        batch_fft_chunks: usize,
    ) -> Option<ChannelState> {
        // Compute channel width, in bins. The target band is always this wide,
        // even when only part (or none) of it overlaps the clip's bins.
        let signal_bin_count = fft_size as f64 * parameters.bandwidth / descriptor.sample_rate;
        let signal_bin_count = ((signal_bin_count / 2.).max(1.).ceil() as usize).checked_mul(2)?;
        let margin_bin_count =
            fft_size as f64 * parameters.bandwidth * CHANNEL_MARGIN / descriptor.sample_rate;
        if !margin_bin_count.is_finite() {
            return None;
        }
        let margin_bin_count = margin_bin_count.max(1.).ceil() as usize;
        let synthesis_len = margin_bin_count
            .checked_mul(2)
            .and_then(|margins| margins.checked_add(signal_bin_count))?;

        // Locate the target band in the clip's DC-centered bin space. Both
        // edges may lie outside `[0, fft_size)`; the intersection with the
        // clip's bins selects what the ISTFT reads, and the rest is zero
        // padding.
        let center_bin = fft_freq2bin(
            fft_size,
            (parameters.frequency - descriptor.frequency) / descriptor.sample_rate,
        );
        let signal_bin_count_i128 = signal_bin_count as i128;
        let target_left = center_bin as i128 - signal_bin_count_i128 / 2;
        let target_right = target_left + signal_bin_count_i128;
        let available_left = target_left.max(0);
        let available_right = target_right.min(fft_size as i128);
        let available_bins = (available_right - available_left).max(0);

        let (start_bin, n_bins, missing_low, missing_high) = if available_bins > 0 {
            (
                available_left as usize,
                available_bins as usize,
                (available_left - target_left) as usize,
                (target_right - available_right) as usize,
            )
        } else if target_right <= 0 {
            // Entirely below the clip band. Select no input bins; the whole
            // target band is zero padding.
            (0, 0, signal_bin_count, 0)
        } else {
            // Entirely above the clip band.
            (0, 0, 0, signal_bin_count)
        };
        let left_pad = margin_bin_count.checked_add(missing_low)?;
        let right_pad = margin_bin_count.checked_add(missing_high)?;

        // Tuning follows the nearest bin center of the full target band, not
        // the available subset, so zero-filled sides do not detune the
        // channel.
        let tuning_error = fft_bin2freq(fft_size, center_bin) * descriptor.sample_rate
            + descriptor.frequency
            - parameters.frequency;
        let output_sample_rate = descriptor.sample_rate * synthesis_len as f64 / fft_size as f64;
        let omega_e = (-tuning_error / output_sample_rate * std::f64::consts::TAU) as f32;

        // Audio chain. The baseband stream is repacked into DEMOD_CHUNK rows so
        // the real STFT sees a power-of-two frame. The real ISTFT then selects
        // the audio band and decimates it to roughly 48 kHz; the cubic
        // resampler removes the remaining rate error.
        let demod_chunk = DEMOD_CHUNK;
        // Round the synthesis lattice up so neither the output rate nor the
        // selected audio band can fall short at low channel rates.
        let audio_s_minus_one = (24000.0 * demod_chunk as f64 / output_sample_rate).ceil() as usize;
        let audio_s_minus_one = audio_s_minus_one.max(2);
        let audio_synthesis_len = audio_s_minus_one + 1;
        let max_audio_input_bins = demod_chunk / 2 + 1;
        let audio_bins = ((AUDIO_CUTOFF_FREQ * demod_chunk as f64 / output_sample_rate).ceil()
            as usize)
            .clamp(1, audio_synthesis_len.min(max_audio_input_bins));
        let audio_chunk = 2 * audio_s_minus_one;
        let audio_output_rate = audio_chunk as f64 * output_sample_rate / demod_chunk as f64;
        let resample_rate = audio_output_rate / audio::SAMPLE_RATE;

        // `n_bins == 0` is the fully-out-of-range case: the ISTFT reads no
        // input bins and synthesizes an all-zero target band, so it needs no
        // dedicated zero-spectrum buffer or CPU readback.
        let istft = Istft::new(
            device,
            start_bin,
            n_bins,
            left_pad,
            right_pad,
            demod_chunk,
            0.0,
        )
        .ok()?;
        let fm_demod = FmDemodulator::new(device, omega_e, std::f32::consts::PI).ok()?;
        let real_stft = RealStft::new(device, demod_chunk).ok()?;
        let real_istft = RealIstft::new(
            device,
            0,
            audio_bins,
            0,
            audio_synthesis_len - audio_bins,
            audio_chunk,
        )
        .ok()?;
        let resampler = RealResampler::new(device, resample_rate).ok()?;
        let row_power = RowPowerSum::new(device).ok()?;

        // Size every GPU buffer for one batch, never for the pending backlog
        // or capture duration. A larger backlog produces more submissions,
        // not larger buffers.
        let max_fft_chunks = batch_fft_chunks.max(1);
        let max_istft_rows = (max_fft_chunks as u64 * synthesis_len as u64)
            .div_ceil(demod_chunk as u64) as usize
            + 4;
        let max_real_stft_rows = 2 * max_istft_rows;
        let max_audio_rows = real_istft.output_chunks(max_real_stft_rows as u64) as usize + 2;
        let max_audio_samples = max_audio_rows * audio_chunk;
        let max_resampled = resampler.output_len(max_audio_samples as u64) as usize + 16;

        let istft_scratch_size = istft.scratch_size(2 * max_fft_chunks as u64);
        let real_stft_scratch_size = real_stft.scratch_size(max_istft_rows as u64);
        let real_istft_scratch_size = real_istft.scratch_size(max_real_stft_rows as u64);

        let istft_output_size = max_istft_rows as u64 * demod_chunk as u64 * 8;
        let demod_output_size = max_istft_rows as u64 * demod_chunk as u64 * 4;
        let real_stft_output_size = max_real_stft_rows as u64 * (demod_chunk as u64 / 2 + 1) * 8;
        let real_istft_output_size = (max_audio_rows * audio_chunk) as u64 * 4;
        let resampler_output_size = max_resampled as u64 * 4;
        let power_output_size = max_istft_rows as u64 * 4;

        let istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM ISTFT output"),
            size: istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let demod_output = storage_buffer(device, "FM demodulated", demod_output_size);
        let real_stft_output = storage_buffer(device, "FM audio STFT", real_stft_output_size);
        let real_istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM audio ISTFT"),
            size: real_istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let resampler_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM audio"),
            size: resampler_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let power_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM channel power"),
            size: power_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("FM ISTFT scratch {index}")),
                size: istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let real_stft_scratch = storage_buffer(
            device,
            "FM audio STFT scratch",
            real_stft_scratch_size.max(4),
        );
        let real_istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("FM audio ISTFT scratch {index}")),
                size: real_istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });

        let staging = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let iq_staging = staging("FM IQ readback", istft_output_size);
        let audio_staging = staging("FM audio readback", resampler_output_size);
        let power_staging = staging("FM power readback", power_output_size);

        Some(ChannelState {
            output_sample_rate,
            demod_chunk,
            audio_chunk,
            synthesis_len,
            allocated_fft_chunks: max_fft_chunks,
            istft,
            istft_scratch,
            fm_demod,
            real_stft,
            real_stft_scratch,
            real_istft,
            real_istft_scratch,
            resampler,
            row_power,
            istft_output,
            demod_output,
            real_stft_output,
            real_istft_output,
            resampler_output,
            power_output,
            iq_staging,
            audio_staging,
            power_staging,
            results: Vec::new(),
        })
    }

    /// Grow the size-dependent GPU buffers to hold one batch of
    /// `batch_fft_chunks` whole frames.
    ///
    /// Only the processor-owned state buffers carry DSP state; every buffer
    /// recreated here is scratch, output, or staging, so growing never resets
    /// the chain.
    /// Store one channel result, merging adjacent segments of the same
    /// document chunk as they arrive. Segments were split only to respect the
    /// batch target, so the merged result matches an unsplit chunk.
    fn push_result(&mut self, result: ChannelResult) {
        if let Some(last) = self.results.last_mut()
            && last.chunk_index == result.chunk_index
            && last.replay == result.replay
        {
            last.merge(result);
        } else {
            self.results.push(result);
        }
    }

    fn reserve(&mut self, device: &wgpu::Device, batch_fft_chunks: usize) {
        let max_fft_chunks = batch_fft_chunks.max(1);
        if max_fft_chunks <= self.allocated_fft_chunks {
            return;
        }
        self.allocated_fft_chunks = max_fft_chunks;

        let max_istft_rows = (max_fft_chunks as u64 * self.synthesis_len as u64)
            .div_ceil(self.demod_chunk as u64) as usize
            + 4;
        let max_real_stft_rows = 2 * max_istft_rows;
        let max_audio_rows = self.real_istft.output_chunks(max_real_stft_rows as u64) as usize + 2;
        let max_audio_samples = max_audio_rows * self.audio_chunk;
        let max_resampled = self.resampler.output_len(max_audio_samples as u64) as usize + 16;

        let istft_scratch_size = self.istft.scratch_size(2 * max_fft_chunks as u64);
        let real_stft_scratch_size = self.real_stft.scratch_size(max_istft_rows as u64);
        let real_istft_scratch_size = self.real_istft.scratch_size(max_real_stft_rows as u64);

        let istft_output_size = max_istft_rows as u64 * self.demod_chunk as u64 * 8;
        let demod_output_size = max_istft_rows as u64 * self.demod_chunk as u64 * 4;
        let real_stft_output_size =
            max_real_stft_rows as u64 * (self.demod_chunk as u64 / 2 + 1) * 8;
        let real_istft_output_size = (max_audio_rows * self.audio_chunk) as u64 * 4;
        let resampler_output_size = max_resampled as u64 * 4;
        let power_output_size = max_istft_rows as u64 * 4;

        self.istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM ISTFT output"),
            size: istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.demod_output = storage_buffer(device, "FM demodulated", demod_output_size);
        self.real_stft_output = storage_buffer(device, "FM audio STFT", real_stft_output_size);
        self.real_istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM audio ISTFT"),
            size: real_istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.resampler_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM audio"),
            size: resampler_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.power_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM channel power"),
            size: power_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("FM ISTFT scratch {index}")),
                size: istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        self.real_stft_scratch = storage_buffer(
            device,
            "FM audio STFT scratch",
            real_stft_scratch_size.max(4),
        );
        self.real_istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("FM audio ISTFT scratch {index}")),
                size: real_istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });

        let staging = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        self.iq_staging = staging("FM IQ readback", istft_output_size);
        self.audio_staging = staging("FM audio readback", resampler_output_size);
        self.power_staging = staging("FM power readback", power_output_size);
    }

    /// Record this channel's ISTFT and follow-on stages into `encoder`, and
    /// copy its readback outputs to staging. Returns `None` when the inverse
    /// transform produced no rows yet (it still advanced its state).
    fn encode(
        &mut self,
        device: &wgpu::Device,
        stft_output: &wgpu::Buffer,
        fft_size: u64,
        frames: u64,
        staging_offsets: StagingOffsets,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu_sdr::Result<Option<ChannelEncoded>> {
        let istft_rows = self.istft.output_chunks(frames);
        let istft_output_bytes = istft_rows * self.demod_chunk as u64 * 8;
        let encode_start = fm_perf::span();
        let istft_result = self.istft.encode(
            device,
            TypedBufferSlice::new(
                stft_output.slice(0..frames * fft_size * 8),
                [frames, fft_size, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.istft_output.slice(0..istft_output_bytes),
                [istft_rows, self.demod_chunk as u64, 1],
            )
            .unwrap(),
            [
                self.istft_scratch[0].slice(..),
                self.istft_scratch[1].slice(..),
            ],
            encoder,
        );
        fm_perf::add(Field::EncodeIstft, encode_start);
        istft_result?;

        if istft_rows == 0 {
            // The inverse transform is still warming up. Its state and the
            // matching GPU work advance, but there is nothing to read back or
            // demodulate for this chunk.
            return Ok(None);
        }

        let rows_u64 = istft_rows;
        let row_samples = self.demod_chunk as u64;
        let iq_bytes = rows_u64 * row_samples * 8;
        let power_bytes = rows_u64 * 4;
        let iq_binding = TypedBufferSlice::new(
            self.istft_output.slice(0..iq_bytes),
            [rows_u64, row_samples, 1],
        )
        .unwrap();

        let encode_start = fm_perf::span();
        let power_result = self.row_power.encode(
            device,
            iq_binding,
            TypedBufferSlice::new(self.power_output.slice(0..power_bytes), [rows_u64, 1, 1])
                .unwrap(),
            encoder,
        );
        fm_perf::add(Field::EncodeRowPower, encode_start);
        if let Err(error) = power_result {
            log::error!("FM row power encode failed: {error}");
        }

        let demod_bytes = rows_u64 * row_samples * 4;
        let encode_start = fm_perf::span();
        let demod_result = self.fm_demod.encode(
            device,
            TypedBufferSlice::new(
                self.istft_output.slice(0..iq_bytes),
                [rows_u64, row_samples, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.demod_output.slice(0..demod_bytes),
                [rows_u64, row_samples, 1],
            )
            .unwrap(),
            encoder,
        );
        fm_perf::add(Field::EncodeDemod, encode_start);
        demod_result?;

        let real_frames = 2 * rows_u64;
        let real_bins = self.demod_chunk as u64 / 2 + 1;
        let real_stft_bytes = real_frames * real_bins * 8;
        let real_scratch_bytes = self.real_stft.scratch_size(rows_u64);
        let encode_start = fm_perf::span();
        let real_stft_result = self.real_stft.encode(
            device,
            TypedBufferSlice::new(
                self.demod_output.slice(0..demod_bytes),
                [rows_u64, row_samples, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.real_stft_output.slice(0..real_stft_bytes),
                [real_frames, real_bins, 1],
            )
            .unwrap(),
            self.real_stft_scratch.slice(0..real_scratch_bytes),
            encoder,
        );
        fm_perf::add(Field::EncodeRealStft, encode_start);
        real_stft_result?;

        let audio_rows = self.real_istft.output_chunks(real_frames);
        let audio_samples = audio_rows * self.audio_chunk as u64;
        let audio_bytes = audio_samples * 4;
        let encode_start = fm_perf::span();
        let real_istft_result = self.real_istft.encode(
            device,
            TypedBufferSlice::new(
                self.real_stft_output.slice(0..real_stft_bytes),
                [real_frames, real_bins, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.real_istft_output.slice(0..audio_bytes),
                [audio_rows, self.audio_chunk as u64, 1],
            )
            .unwrap(),
            [
                self.real_istft_scratch[0].slice(..),
                self.real_istft_scratch[1].slice(..),
            ],
            encoder,
        );
        fm_perf::add(Field::EncodeRealIstft, encode_start);
        real_istft_result?;

        let resampled_len = if audio_rows == 0 {
            0
        } else {
            self.resampler.output_len(audio_samples)
        };
        let resampled_bytes = resampled_len * 4;
        if audio_rows > 0 {
            let encode_start = fm_perf::span();
            let resampler_result = self.resampler.encode(
                device,
                TypedBufferSlice::new(
                    self.real_istft_output.slice(0..audio_bytes),
                    [audio_rows, self.audio_chunk as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.resampler_output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap(),
                encoder,
            );
            fm_perf::add(Field::EncodeResampler, encode_start);
            if let Err(error) = resampler_result {
                log::error!("FM resampler encode failed: {error}");
            }
        }

        let copy_start = fm_perf::span();
        if iq_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.istft_output,
                0,
                &self.iq_staging,
                staging_offsets.iq,
                iq_bytes,
            );
        }
        if power_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.power_output,
                0,
                &self.power_staging,
                staging_offsets.power,
                power_bytes,
            );
        }
        if resampled_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.resampler_output,
                0,
                &self.audio_staging,
                staging_offsets.audio,
                resampled_bytes,
            );
        }
        fm_perf::add(Field::CopyToStaging, copy_start);

        Ok(Some(ChannelEncoded {
            istft_rows,
            iq_bytes,
            power_bytes,
            resampled_bytes,
        }))
    }
}

/// Round `value` up to a multiple of `alignment`.
fn align_up(value: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    value.div_ceil(alignment) * alignment
}

/// Whole FFT frames that fit in `target_ms`.
///
/// One frame consumes `fft_size` input samples (the STFT emits two hop frames
/// per input frame), so the frame count is
/// `floor(target_seconds * sample_rate / fft_size)`. Rounding is downward so a
/// batch never exceeds the target. When even one frame is longer than the
/// target, that single frame is still one batch.
fn batch_fft_chunks_for(fft_size: usize, sample_rate: f64, target_ms: f64) -> usize {
    if fft_size == 0 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 1;
    }
    let target_ms = crate::preferences::normalize_processing_batch_target_ms(target_ms);
    let frames = (target_ms / 1_000.0 * sample_rate / fft_size as f64).floor();
    (frames as usize).max(1)
}

/// Worst-case bytes a batch's segments need in the shared input buffer.
///
/// Each segment's start is aligned for a storage-buffer binding. At most one
/// segment per whole frame means `chunks * align_up(frame_bytes)` covers every
/// segmentation of a `chunks`-frame batch.
fn input_capacity_bytes(
    fft_size: usize,
    sample_bytes: usize,
    alignment: u64,
    chunks: usize,
) -> u64 {
    let frame_bytes = fft_size as u64 * sample_bytes as u64;
    align_up(frame_bytes, alignment) * chunks.max(1) as u64
}

/// A contiguous run of whole FFT frames from one queued chunk in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchSegment {
    /// Index into the drained pending-chunk list.
    pending: usize,
    fft_chunks: usize,
    /// Whether this segment completes its queued chunk.
    last: bool,
}

/// Split `backlog` whole frames into batches of at most `target` frames.
///
/// Rounding is downward: the target is a maximum. When one frame is longer
/// than the target it still forms a one-frame batch.
fn split_fft_chunks(backlog: usize, target: usize) -> Vec<usize> {
    let target = target.max(1);
    let mut segments = Vec::new();
    let mut remaining = backlog;
    while remaining > 0 {
        let take = remaining.min(target);
        segments.push(take);
        remaining -= take;
    }
    segments
}

/// Pack consecutive pending chunks into batches of at most `target` whole
/// frames, splitting a single large chunk only when it alone exceeds the
/// target.
fn plan_batches(pending: &[PendingChainChunk], target: usize) -> Vec<Vec<BatchSegment>> {
    let target = target.max(1);
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut used = 0usize;
    for (index, item) in pending.iter().enumerate() {
        let segments = split_fft_chunks(item.fft_chunks, target);
        let segment_count = segments.len();
        for (segment_index, fft_chunks) in segments.into_iter().enumerate() {
            let mut fft_chunks = fft_chunks;
            loop {
                let capacity = target - used;
                let take = fft_chunks.min(capacity);
                fft_chunks -= take;
                used += take;
                current.push(BatchSegment {
                    pending: index,
                    fft_chunks: take,
                    last: fft_chunks == 0 && segment_index + 1 == segment_count,
                });
                if used == target {
                    batches.push(std::mem::take(&mut current));
                    used = 0;
                }
                if fft_chunks == 0 {
                    break;
                }
            }
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// A clip's shared GPU chain: one front-end STFT and its overlap state,
/// shared by every processor channel attached to the clip, plus the channels'
/// own ISTFT state.
struct ClipChain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fft_size: usize,
    sample_rate: f64,
    /// Maximum whole FFT frames one submission may cover.
    batch_fft_chunks: usize,
    /// Batch capacity the shared buffers were allocated for.
    allocated_fft_chunks: usize,
    /// Alignment required for a storage-buffer binding offset.
    input_alignment: u64,

    format: Option<SampleFormat>,
    stft: Option<StftKind>,
    input_buffer: wgpu::Buffer,
    stft_output: wgpu::Buffer,
    stft_scratch: wgpu::Buffer,

    raw: Vec<u8>,
    raw_consumed: usize,
    assigned_fft_chunks: usize,

    /// Index of the clip's first chunk and the index expected next in live
    /// processing.
    first_chunk_index: Option<isize>,
    next_chunk_index: Option<isize>,
    chunks_processed: u64,

    pending: VecDeque<PendingChainChunk>,
    channels: BTreeMap<ChannelId, ChannelState>,
    next_channel_id: ChannelId,

    /// A channel that joined after the chain advanced must replay the clip
    /// from its first chunk. The replay resets the shared STFT state and
    /// rebuilds it to the current frontier.
    replaying: BTreeSet<ChannelId>,
    replay_target: Option<u64>,
    replay_pending_reset: bool,
    /// Highest replay chunk index already processed by a flush in the current
    /// session. A channel whose replay is behind this point cannot merge into
    /// the pending queue (those entries are gone), so it must start a fresh
    /// serialized replay instead of appending duplicate frames.
    replay_processed: Option<isize>,
    /// The one retained copy of the active session's replay span, keyed by
    /// chunk index. A late joiner that arrives after part of the session was
    /// flushed rebuilds the front end from this shared span without duplicating
    /// frames; deferred joiners never copy it again. It is cleared as soon as
    /// the session (including any serialized deferred replay) completes.
    session_raw: BTreeMap<isize, Vec<u8>>,
    /// Replay chunks below the frontier that a deferred channel offered before
    /// the active owner had retained them. They guard against the owner being
    /// removed mid-replay, which would otherwise truncate the shared span.
    /// Each index lives here or in `session_raw`, never both.
    deferred_span: BTreeMap<isize, DeferredSpanChunk>,
    /// Live chunks past the active session's replay frontier offered by a
    /// deferred channel. The retained span above does not cover them, so they
    /// keep one shared copy per index until the deferred session replays them.
    deferred_live: BTreeMap<isize, DeferredLiveChunk>,
    /// Chunk spans buffered from late joiners while another channel's replay
    /// had already flushed past them. They are replayed in a serialized
    /// session once the active session reaches the frontier.
    deferred_replays: BTreeMap<ChannelId, DeferredReplay>,
    /// Per-channel highest replay index already delivered by a deferred
    /// serialized session. Chunks below it may be re-fed by the processor and
    /// must be ignored rather than delivered twice.
    replay_prewarmed_until: BTreeMap<ChannelId, isize>,
    reset_stft_state: bool,

    /// Diagnostics: submissions and shared STFT passes since construction.
    /// Invariant for a chunk with complete frames: one submission and one
    /// shared pass regardless of channel count.
    submissions: u64,
    stft_passes: u64,
    /// Diagnostics: chunks a channel offered after the live frontier had
    /// already passed them. A replay joins the frontier, so a coherent replay
    /// session never increments this.
    chunks_received_after_flush: u64,
    /// Test-only diagnostics: peak bytes retained for replay input
    /// (`session_raw`, `deferred_span`, and `deferred_live`) together with
    /// queued but unsubmitted input in `raw`. A late join must stay within one
    /// retained span plus one batch of queued input; it must not reach a whole
    /// extra span.
    ///
    /// Updating it scans the retention maps, so it is compiled out of
    /// production: otherwise every replay enqueue costs O(retained span) and a
    /// late join becomes quadratic in the clip length (ticket 0131).
    #[cfg(test)]
    session_retained_peak: usize,
    /// Test-only: retained-span misses encountered while rebuilding a deferred
    /// session. A correct session never skips an index.
    #[cfg(test)]
    missing_retained_chunks: u64,
}

impl ClipChain {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        fft_size: usize,
        sample_rate: f64,
        batch_target_ms: f64,
    ) -> ClipChain {
        let batch_fft_chunks = batch_fft_chunks_for(fft_size, sample_rate, batch_target_ms);
        let input_alignment = device.limits().min_storage_buffer_offset_alignment.max(4) as u64;
        let input_size = input_capacity_bytes(fft_size, 8, input_alignment, batch_fft_chunks);
        let stft_scratch_size = 2 * batch_fft_chunks as u64 * fft_size as u64 * 8;
        let stft_output_size = 2 * batch_fft_chunks as u64 * fft_size as u64 * 8;

        let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM shared input"),
            size: input_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stft_output = storage_buffer(device, "FM shared STFT output", stft_output_size);
        let stft_scratch = storage_buffer(device, "FM shared STFT scratch", stft_scratch_size);
        ClipChain {
            device: device.clone(),
            queue: queue.clone(),
            fft_size,
            sample_rate,
            batch_fft_chunks,
            allocated_fft_chunks: batch_fft_chunks,
            input_alignment,
            format: None,
            stft: None,
            input_buffer,
            stft_output,
            stft_scratch,
            raw: Vec::new(),
            raw_consumed: 0,
            assigned_fft_chunks: 0,
            first_chunk_index: None,
            next_chunk_index: None,
            chunks_processed: 0,
            pending: VecDeque::new(),
            channels: BTreeMap::new(),
            next_channel_id: 0,
            replaying: BTreeSet::new(),
            replay_target: None,
            replay_pending_reset: false,
            replay_processed: None,
            session_raw: BTreeMap::new(),
            deferred_span: BTreeMap::new(),
            deferred_live: BTreeMap::new(),
            deferred_replays: BTreeMap::new(),
            replay_prewarmed_until: BTreeMap::new(),
            reset_stft_state: false,
            submissions: 0,
            stft_passes: 0,
            chunks_received_after_flush: 0,
            #[cfg(test)]
            session_retained_peak: 0,
            #[cfg(test)]
            missing_retained_chunks: 0,
        }
    }

    fn register(&mut self, mut channel: ChannelState) -> ChannelId {
        channel.reserve(&self.device, self.batch_fft_chunks);
        let id = self.next_channel_id;
        self.next_channel_id += 1;
        if self.chunks_processed > 0 {
            // The chain is already advanced past the clip start. The new
            // channel replays from the first chunk; the shared front end is
            // reset and rebuilt to the live frontier so its state stays valid
            // for the channels that were already following it. Any live work
            // already queued by those channels is flushed before the reset
            // (see `enqueue_chunk`), so no queued peer chunk is discarded.
            self.replaying.insert(id);
            // Only the first channel of a replay session resets the shared
            // front end; a channel joining the same session shares its reset
            // and merges its frames into the session's pending entries as a
            // participant (see `enqueue_chunk`). Its replay accounting is
            // therefore never admitted without a reset of its own.
            if self.replaying.len() == 1 {
                self.replay_pending_reset = true;
            }
        }
        self.channels.insert(id, channel);
        id
    }

    fn unregister(&mut self, id: ChannelId) {
        self.channels.remove(&id);
        self.replaying.remove(&id);
        self.deferred_replays.remove(&id);
        self.replay_prewarmed_until.remove(&id);
        for chunk in self.deferred_span.values_mut() {
            chunk.participants.retain(|participant| *participant != id);
        }
        self.deferred_span
            .retain(|_, chunk| !chunk.participants.is_empty());
        for chunk in self.deferred_live.values_mut() {
            chunk.participants.retain(|participant| *participant != id);
        }
        self.deferred_live
            .retain(|_, chunk| !chunk.participants.is_empty());
        // Removing the active replayer may leave only deferred joiners. Their
        // serialized session starts at the next flush, which is a safe point:
        // every processor has already queued the chunk the worker delivered.
        // If the owner had not retained the whole span, `deferred_span` holds
        // the rest for the deferred channels (ticket 0130).
        if self.replaying.is_empty() && self.deferred_replays.is_empty() {
            self.release_replay_session();
        }
    }

    fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// The first live chunk index the current replay session must reach. The
    /// replay span is `first..frontier`; the channel is caught up once it has
    /// processed the last replay chunk.
    fn replay_frontier(&self) -> Option<isize> {
        Some(self.first_chunk_index? + self.replay_target? as isize)
    }

    /// Close the active replay session once every chunk of its span has been
    /// processed, even if no live chunk ever arrives at the frontier.
    ///
    /// A replay normally ends when its owner enqueues the chunk at the live
    /// frontier. On an idle active clip (paused source, fully retained span)
    /// that chunk never exists, so the owner would stay in `replaying` for as
    /// long as the recording remains active. A flush has delivered all queued
    /// replay work; if the high-water mark covers `frontier - 1`, the owner has
    /// caught up and is functionally identical to having seen the frontier.
    /// Deferred joiners are kept: they still owe their serialized session.
    fn complete_replay_if_caught_up(&mut self) {
        let Some(frontier) = self.replay_frontier() else {
            return;
        };
        let Some(processed) = self.replay_processed else {
            return;
        };
        if processed + 1 < frontier {
            return;
        }
        self.replaying
            .retain(|channel_id| self.deferred_replays.contains_key(channel_id));
    }

    /// Release every buffer that only exists for an in-flight replay session.
    /// Called as soon as the last replay work (active or serialized) is done.
    fn release_replay_session(&mut self) {
        self.replay_target = None;
        self.replay_processed = None;
        self.session_raw.clear();
        self.deferred_span.clear();
        self.deferred_live.clear();
    }

    /// Bytes currently retained for replay input, plus input queued but not yet
    /// submitted. Test-only oracle for the memory regression; production does
    /// not scan the retention maps (ticket 0131).
    #[cfg(test)]
    fn retained_replay_bytes(&self) -> usize {
        self.session_raw.values().map(Vec::len).sum::<usize>()
            + self
                .deferred_span
                .values()
                .map(|chunk| chunk.bytes.len())
                .sum::<usize>()
            + self
                .deferred_live
                .values()
                .map(|chunk| chunk.bytes.len())
                .sum::<usize>()
            + self.raw.len()
    }

    #[cfg(test)]
    fn note_retained_peak(&mut self) {
        let retained = self.retained_replay_bytes();
        self.session_retained_peak = self.session_retained_peak.max(retained);
    }

    /// Change the maximum span of one submission without resetting any DSP
    /// state. Buffers grow lazily on the next flush if the new target needs
    /// more room; a smaller target keeps the existing allocation.
    fn set_batch_target_ms(&mut self, target_ms: f64) {
        self.batch_fft_chunks = batch_fft_chunks_for(self.fft_size, self.sample_rate, target_ms);
    }

    /// Grow the shared STFT/input buffers to the current batch capacity.
    ///
    /// Only the front-end state buffer belongs to `Stft`; the buffers here are
    /// input, output, and scratch, so recreating them preserves stream state.
    fn ensure_shared_capacity(&mut self) {
        let chunks = self.batch_fft_chunks.max(1);
        if chunks <= self.allocated_fft_chunks {
            return;
        }
        self.allocated_fft_chunks = chunks;
        let sample_bytes = 8;
        let input_size =
            input_capacity_bytes(self.fft_size, sample_bytes, self.input_alignment, chunks);
        self.input_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FM shared input"),
            size: input_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stft_output_size = 2 * chunks as u64 * self.fft_size as u64 * 8;
        self.stft_output = storage_buffer(&self.device, "FM shared STFT output", stft_output_size);
        let stft_scratch_size = self
            .stft
            .as_ref()
            .map_or(2 * chunks as u64 * self.fft_size as u64 * 8, |stft| {
                stft.scratch_size(chunks as u64)
            });
        self.stft_scratch =
            storage_buffer(&self.device, "FM shared STFT scratch", stft_scratch_size);
        for channel in self.channels.values_mut() {
            channel.reserve(&self.device, chunks);
        }
    }

    /// Queue `bytes` for `channel` at `index`. The first processor to arrive
    /// for a chunk appends the samples and advances the shared frame count;
    /// the rest only join the chunk's participant list.
    fn enqueue_chunk(
        &mut self,
        channel_id: ChannelId,
        index: isize,
        bytes: &[u8],
        format: SampleFormat,
    ) {
        if !self.channels.contains_key(&channel_id) {
            return;
        }
        if let Some(prewarmed_until) = self.replay_prewarmed_until.get(&channel_id).copied() {
            if index < prewarmed_until {
                // A serialized deferred replay already delivered this span to
                // the channel. The processor is now re-feeding it while it
                // catches up; the frames must not be delivered twice.
                return;
            }
            self.replay_prewarmed_until.remove(&channel_id);
        }
        match self.format {
            Some(existing) if existing != format => {
                log::error!("FM chain received a different IQ sample format");
                return;
            }
            None => self.format = Some(format),
            _ => {}
        }
        if self.first_chunk_index.is_none() {
            self.first_chunk_index = Some(index);
            self.next_chunk_index = Some(index);
        }

        if self.replaying.contains(&channel_id) {
            if self.deferred_replays.contains_key(&channel_id) {
                // The active session already flushed past this channel's
                // replay. The span itself lives in the session's single
                // retained copy and is not copied per channel; only live
                // chunks past the replay frontier, which that span cannot
                // cover, keep one shared copy here. The whole buffered work
                // runs as a serialized session once the active session is
                // quiescent.
                let past_frontier = self
                    .replay_frontier()
                    .is_none_or(|frontier| index >= frontier);
                let missing_from = self
                    .deferred_replays
                    .get(&channel_id)
                    .map_or(index, |replay| replay.missing_from);
                if past_frontier {
                    let chunk =
                        self.deferred_live
                            .entry(index)
                            .or_insert_with(|| DeferredLiveChunk {
                                bytes: bytes.to_vec(),
                                participants: Vec::new(),
                            });
                    if !chunk.participants.contains(&channel_id) {
                        chunk.participants.push(channel_id);
                    }
                } else if index >= missing_from && !self.session_raw.contains_key(&index) {
                    // The active owner has not retained this chunk yet. Keep a
                    // copy so removing the owner mid-span cannot leave the
                    // deferred session with a hole.
                    let chunk =
                        self.deferred_span
                            .entry(index)
                            .or_insert_with(|| DeferredSpanChunk {
                                bytes: bytes.to_vec(),
                                participants: Vec::new(),
                            });
                    if !chunk.participants.contains(&channel_id) {
                        chunk.participants.push(channel_id);
                    }
                }
                return;
            }
            if self.replay_pending_reset {
                // This is the first enqueue of a replay session. Existing
                // channels may have live chunks queued but not yet flushed
                // (an epoch change abandons a pass without flushing it). Run
                // that work before resetting the shared front end: dropping
                // it would remove samples those channels have already
                // advanced past, so nothing would ever re-enqueue them.
                self.flush();
                // `flush` drains `pending` and consumes `raw`; clear any
                // residue so the replay is the only content in the shared
                // stream, then rebuild the front end from the clip start.
                self.pending.clear();
                self.raw.clear();
                self.raw_consumed = 0;
                self.assigned_fft_chunks = 0;
                self.reset_stft_state = true;
                self.replay_pending_reset = false;
                // A fresh session rebuilds the span from the clip start; any
                // retained bytes or flushed mark from a previous session no
                // longer apply.
                self.replay_processed = None;
                self.session_raw.clear();
                // The replay must cover every chunk the shared front end has
                // processed, including the work just flushed.
                // `next_chunk_index` already points at that live frontier.
                self.replay_target = Some(self.chunks_processed);
            }
            let target = self.replay_target.unwrap_or(self.chunks_processed);
            let frontier = self.first_chunk_index.unwrap() + target as isize;
            if index >= frontier {
                // The replay caught up with live processing.
                self.replaying.remove(&channel_id);
                if self.replaying.is_empty() {
                    self.replay_target = None;
                    self.replay_processed = None;
                }
            } else {
                // A channel may join a replay session another channel already
                // owns. Once a chunk of the session is queued it must be joined
                // as a participant, never appended again: the shared `raw`
                // stream holds exactly one copy of each frame.
                let already_processed = self
                    .replay_processed
                    .is_some_and(|processed| index <= processed);
                if already_processed {
                    // This part of the session is no longer in `pending`, so
                    // it cannot be merged. Defer the channel and run a fresh
                    // serialized replay once every active replayer has reached
                    // the frontier; the session's one retained span rebuilds
                    // the shared front end from the clip start for it.
                    self.deferred_replays.insert(
                        channel_id,
                        DeferredReplay {
                            missing_from: index,
                        },
                    );
                    return;
                }
                if let Some(queued) = self
                    .pending
                    .iter_mut()
                    .find(|queued| queued.chunk_index == index && queued.replay)
                {
                    if !queued.participants.contains(&channel_id) {
                        queued.participants.push(channel_id);
                    }
                    return;
                }
                self.enqueue_raw(index, bytes, format, channel_id, true);
                return;
            }
        }

        match self.next_chunk_index {
            Some(expected) if index == expected => {
                self.enqueue_raw(index, bytes, format, channel_id, false);
                self.next_chunk_index = Some(index + 1);
            }
            _ => {
                // Another processor joined a chunk that is still queued. A
                // processor may enqueue several chunks before a slower peer
                // reaches the first one, so search the whole pending queue.
                if let Some(queued) = self
                    .pending
                    .iter_mut()
                    .rev()
                    .find(|queued| queued.chunk_index == index && !queued.replay)
                {
                    if !queued.participants.contains(&channel_id) {
                        queued.participants.push(channel_id);
                    }
                } else if self.next_chunk_index.is_some_and(|next| index < next) {
                    self.chunks_received_after_flush += 1;
                    log::error!("FM chain received chunk {index} after it was flushed");
                } else {
                    log::error!(
                        "FM chain expected chunk {:?} but received {index}",
                        self.next_chunk_index
                    );
                }
            }
        }
        if self.replaying.is_empty() && self.deferred_replays.is_empty() {
            self.release_replay_session();
        }
    }

    fn enqueue_raw(
        &mut self,
        index: isize,
        bytes: &[u8],
        format: SampleFormat,
        channel_id: ChannelId,
        replay: bool,
    ) {
        // Only replay input is retained for a future serialized joiner. Live
        // chunks are rebuilt by whichever session needs them, so retaining
        // them would let an idle session's footprint grow with new data.
        self.enqueue_raw_with(index, bytes, format, vec![channel_id], replay, replay);
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_raw_with(
        &mut self,
        index: isize,
        bytes: &[u8],
        format: SampleFormat,
        participants: Vec<ChannelId>,
        replay: bool,
        retain: bool,
    ) {
        if let Some(last) = self.pending.back_mut()
            && last.chunk_index == index
            && last.replay == replay
        {
            for channel_id in participants {
                if !last.participants.contains(&channel_id) {
                    last.participants.push(channel_id);
                }
            }
            return;
        }
        if retain {
            // Retain one shared copy of the session's replay span. Every late
            // joiner, deferred or not, rebuilds the front end from this copy.
            // A deferred channel may already have kept a copy because the
            // owner had not reached this index; drop it now so an index is
            // retained at most once.
            self.session_raw
                .entry(index)
                .or_insert_with(|| bytes.to_vec());
            self.deferred_span.remove(&index);
        }
        let write = fm_perf::span();
        self.raw.extend_from_slice(bytes);
        fm_perf::add(Field::WriteBuffer, write);
        let frame_bytes = self.fft_size * format.bytes_per_sample();
        let available = self.raw.len() / frame_bytes;
        let new_chunks = available.saturating_sub(self.assigned_fft_chunks);
        self.assigned_fft_chunks += new_chunks;
        self.pending.push_back(PendingChainChunk {
            chunk_index: index,
            fft_chunks: new_chunks,
            participants,
            replay,
        });
        #[cfg(test)]
        self.note_retained_peak();
    }

    /// Whether every chunk a deferred channel still needs is retained.
    ///
    /// The active owner's span (`session_raw`) can be truncated if the owner
    /// is unregistered mid-replay; `deferred_span` then holds the chunks the
    /// deferred channel offered before the owner reached them.
    fn deferred_span_ready(&self, frontier: isize) -> bool {
        self.deferred_replays.values().all(|replay| {
            (replay.missing_from..frontier).all(|index| {
                self.session_raw.contains_key(&index)
                    || self.deferred_span.contains_key(&index)
                    || self.deferred_live.contains_key(&index)
            })
        })
    }

    /// Replay the buffered spans of late joiners in one serialized session.
    ///
    /// Only called from `flush` once the active replay has reached the
    /// frontier and its queued work has been delivered. The shared front end
    /// is reset and rebuilt from the clip start using the session's single
    /// retained span, and each deferred channel is added as a participant from
    /// the first chunk it still needs. Frames already delivered to a channel
    /// are not delivered again.
    fn start_deferred_replay(&mut self) {
        let Some(format) = self.format else {
            self.deferred_replays.clear();
            self.deferred_span.clear();
            self.deferred_live.clear();
            return;
        };
        let first = self.first_chunk_index.unwrap_or(0);
        let frontier = first + self.chunks_processed as isize;
        // Never begin a rebuild from a span with holes: skipping input would
        // advance the shared STFT with a discontiguous stream and corrupt the
        // state for every channel. A needed index may be absent only because
        // its deferred channel has not offered it yet; a later flush retries.
        if !self.deferred_span_ready(frontier) {
            log::debug!("FM deferred replay waits for its remaining span");
            return;
        }

        self.pending.clear();
        self.raw.clear();
        self.raw_consumed = 0;
        self.assigned_fft_chunks = 0;
        self.reset_stft_state = true;
        self.replay_pending_reset = false;
        self.replay_processed = None;
        self.replay_target = None;

        let deferred = std::mem::take(&mut self.deferred_replays);
        let mut participants_at: BTreeMap<isize, Vec<ChannelId>> = BTreeMap::new();
        let mut channels = Vec::new();
        for (channel_id, replay) in &deferred {
            for index in replay.missing_from..frontier {
                let participants = participants_at.entry(index).or_default();
                if !participants.contains(channel_id) {
                    participants.push(*channel_id);
                }
            }
            channels.push(*channel_id);
        }

        // Rebuild the shared front end from the clip start, streaming the
        // retained span in bounded batches. The whole span must never be
        // materialized in `raw`/`pending` before it is submitted. Indices
        // below a channel's `missing_from` still run through the STFT (so the
        // state is continuous) but deliver no results to that channel.
        for index in first..frontier {
            // Take the retained bytes instead of cloning them; a deferred
            // replay is the last consumer of the session's span.
            let retained = self
                .session_raw
                .remove(&index)
                .or_else(|| {
                    // The owner was removed before it retained this chunk, so
                    // the deferred channel's copy keeps the span complete.
                    self.deferred_span.remove(&index).map(|chunk| chunk.bytes)
                })
                .or_else(|| {
                    // A fresh session may have started after this index was
                    // buffered as live work; it now falls inside the rebuilt
                    // span.
                    self.deferred_live.remove(&index).map(|chunk| chunk.bytes)
                });
            let Some(bytes) = retained else {
                // `deferred_span_ready` guarantees coverage; keep this as a
                // defensive diagnostic rather than silently shortening the
                // shared stream.
                #[cfg(test)]
                {
                    self.missing_retained_chunks += 1;
                }
                log::error!("FM chain lost the retained replay span at chunk {index}");
                continue;
            };
            let participants = participants_at.remove(&index).unwrap_or_default();
            self.enqueue_raw_with(index, &bytes, format, participants, true, false);
            if self.assigned_fft_chunks >= self.batch_fft_chunks
                || self.pending.len() >= DEFERRED_REPLAY_MAX_PENDING_CHUNKS
            {
                // Submit and drain this batch before assembling the next one,
                // so the queued input stays bounded.
                self.flush_pending();
            }
        }
        self.session_raw.clear();
        self.deferred_span.clear();

        // A chunk buffered past the live frontier is live work, not replay.
        let live: Vec<isize> = self.deferred_live.keys().copied().collect();
        for index in live {
            let Some(chunk) = self.deferred_live.remove(&index) else {
                continue;
            };
            if self.next_chunk_index == Some(index) {
                self.enqueue_raw_with(
                    index,
                    &chunk.bytes,
                    format,
                    chunk.participants,
                    false,
                    false,
                );
                self.next_chunk_index = Some(index + 1);
            } else if let Some(queued) = self
                .pending
                .iter_mut()
                .rev()
                .find(|queued| queued.chunk_index == index && !queued.replay)
            {
                for channel_id in chunk.participants {
                    if !queued.participants.contains(&channel_id) {
                        queued.participants.push(channel_id);
                    }
                }
            } else {
                self.chunks_received_after_flush += 1;
                log::error!("FM chain could not place deferred chunk {index}");
            }
        }
        self.deferred_live.clear();

        // Every deferred channel now has results through the frontier; its own
        // re-feeds of that span must be ignored rather than delivered twice.
        for channel_id in channels {
            self.replaying.remove(&channel_id);
            self.replay_prewarmed_until.insert(channel_id, frontier);
        }
    }

    /// Process every queued chunk in batches of at most the configured target.
    ///
    /// Each batch records the shared STFT and every participating channel's
    /// ISTFT/follow-on stages into one command encoder, submits once, and
    /// performs one readback wait. A backlog larger than the target produces
    /// more submissions, never a larger batch.
    fn flush(&mut self) {
        // Every processor attached to the chain flushes it in turn, and idle
        // passes flush after producing no new chunks. Once the queue, raw
        // buffer, and replay state are empty there is nothing to submit.
        if self.pending.is_empty()
            && self.raw_consumed == 0
            && self.replaying.is_empty()
            && self.deferred_replays.is_empty()
        {
            return;
        }
        self.flush_pending();
        // An idle active clip never delivers the chunk at the replay frontier,
        // so close the session here as soon as all of its span is processed.
        self.complete_replay_if_caught_up();
        // A deferred serialized replay needs the active session's queued work
        // delivered first, and a flush is a safe point to reset the front end:
        // every processor has already queued the chunk the worker delivered.
        if !self.deferred_replays.is_empty()
            && !self
                .replaying
                .iter()
                .any(|id| !self.deferred_replays.contains_key(id))
        {
            self.start_deferred_replay();
            self.flush_pending();
        }
        if self.replaying.is_empty() && self.deferred_replays.is_empty() {
            // The session, including any serialized replay, is complete; the
            // retained span is no longer reachable by any channel.
            self.release_replay_session();
        }
    }

    fn flush_pending(&mut self) {
        let _prof = fm_perf::Guard::new(Field::Flush);
        fm_perf::bump(Counter::Flushes);
        self.ensure_shared_capacity();
        let pending: Vec<PendingChainChunk> = self.pending.drain(..).collect();
        for item in &pending {
            fm_perf::bump(Counter::PendingChunks);
            if item.fft_chunks == 0 {
                // The sub-frame bytes have not completed an FFT frame yet, so
                // no energy measurement was made. Leaving the squelch state
                // unchanged keeps an active transmission open across sub-frame
                // chunks.
                if item.replay {
                    // `plan_batches` emits no segment for a zero-frame item,
                    // so `process_batch` never advances the replay mark for
                    // it. Advance it here: a replay span whose tail does not
                    // complete a frame must still count as delivered, or idle
                    // completion never fires and a deferred joiner starves
                    // (ticket 0129).
                    self.replay_processed =
                        Some(self.replay_processed.map_or(item.chunk_index, |processed| {
                            processed.max(item.chunk_index)
                        }));
                } else {
                    self.chunks_processed += 1;
                }
            }
        }
        for batch in plan_batches(&pending, self.batch_fft_chunks) {
            self.process_batch(&pending, &batch);
        }
        if self.raw_consumed > 0 {
            let drain = fm_perf::span();
            self.raw.drain(..self.raw_consumed);
            fm_perf::add(Field::DrainRaw, drain);
            self.raw_consumed = 0;
        }
        self.assigned_fft_chunks = 0;
    }

    /// Record and submit one batch of whole FFT frames.
    fn process_batch(&mut self, pending: &[PendingChainChunk], batch: &[BatchSegment]) {
        let total_chunks: usize = batch.iter().map(|segment| segment.fft_chunks).sum();
        if total_chunks == 0 {
            return;
        }
        fm_perf::bump(Counter::Batches);
        for channel in self.channels.values_mut() {
            channel.reserve(&self.device, self.batch_fft_chunks);
        }

        let format = self.format.expect("format set before a framed chunk");
        let frame_bytes = self.fft_size * format.bytes_per_sample();
        let total_bytes = total_chunks * frame_bytes;
        let raw_start = self.raw_consumed;
        debug_assert!(total_bytes <= self.raw.len() - raw_start);

        if self.stft.is_none() {
            let created = fm_perf::span();
            match StftKind::new(&self.device, self.fft_size, format) {
                Ok(stft) => self.stft = Some(stft),
                Err(error) => {
                    log::error!("Could not create shared STFT for FM clip: {error}");
                    fm_perf::add(Field::StftCreate, created);
                    self.raw_consumed += total_bytes;
                    self.finish_batch_errors(pending, batch);
                    return;
                }
            }
            fm_perf::add(Field::StftCreate, created);
        }

        // All input for the batch is written before any command is submitted,
        // so every segment reads stable contents. Segment starts are aligned
        // for storage-buffer bindings.
        let mut raw_cursor = raw_start;
        let mut input_offset = 0u64;
        let mut input_offsets = Vec::with_capacity(batch.len());
        for segment in batch {
            let bytes = segment.fft_chunks * frame_bytes;
            input_offsets.push(input_offset);
            let write = fm_perf::span();
            self.queue.write_buffer(
                &self.input_buffer,
                input_offset,
                &self.raw[raw_cursor..raw_cursor + bytes],
            );
            fm_perf::add(Field::WriteBuffer, write);
            raw_cursor += bytes;
            input_offset = align_up(input_offset + bytes as u64, self.input_alignment);
        }
        self.raw_consumed += total_bytes;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("FM composite GPU chain"),
            });

        let encode_start = fm_perf::span();
        if self.reset_stft_state {
            if let Some(stft) = self.stft.as_mut() {
                stft.reset_state(&mut encoder);
            }
            self.reset_stft_state = false;
        }
        fm_perf::add(Field::EncodeStft, encode_start);

        // `Some` per channel means the encode produced a readback; `None`
        // means the channel's inverse transform had no rows yet.
        let mut outcomes: Vec<Option<Vec<(ChannelId, Option<ChannelEncoded>)>>> =
            Vec::with_capacity(batch.len());
        let mut channel_offsets: BTreeMap<ChannelId, StagingOffsets> = BTreeMap::new();
        let mut recorded = false;

        for (segment, input_offset) in batch.iter().zip(input_offsets) {
            let item = &pending[segment.pending];
            let chunks = segment.fft_chunks as u64;
            let frames = 2 * chunks;
            let scratch_bytes = self.stft.as_ref().unwrap().scratch_size(chunks);
            let encode_start = fm_perf::span();
            let stft_result = self.stft.as_mut().unwrap().encode(
                &self.device,
                self.fft_size as u64,
                &self.input_buffer,
                input_offset,
                chunks,
                &self.stft_output,
                self.stft_scratch.slice(0..scratch_bytes),
                &mut encoder,
            );
            fm_perf::add(Field::EncodeStft, encode_start);
            self.stft_passes += 1;
            fm_perf::bump(Counter::SharedStftPasses);
            if let Err(error) = stft_result {
                log::error!("FM shared STFT encode failed: {error}");
                outcomes.push(None);
                continue;
            }
            recorded = true;

            let mut staged = Vec::new();
            for channel_id in &item.participants {
                let Some(channel) = self.channels.get_mut(channel_id) else {
                    continue;
                };
                let offsets = channel_offsets.entry(*channel_id).or_default();
                match channel.encode(
                    &self.device,
                    &self.stft_output,
                    self.fft_size as u64,
                    frames,
                    *offsets,
                    &mut encoder,
                ) {
                    Ok(Some(encoded)) => {
                        offsets.iq += encoded.iq_bytes;
                        offsets.audio += encoded.resampled_bytes;
                        offsets.power += encoded.power_bytes;
                        staged.push((*channel_id, Some(encoded)));
                    }
                    Ok(None) => {}
                    Err(error) => {
                        log::error!("FM channel encode failed: {error}");
                        staged.push((*channel_id, None));
                    }
                }
            }
            outcomes.push(Some(staged));
        }

        if !recorded {
            // Nothing valid was recorded; report empty results rather than
            // submitting an empty submission.
            self.finish_batch_errors(pending, batch);
            return;
        }

        // One submission for the shared STFT and every channel's stages.
        let chunks_u64 = total_chunks as u64;
        let submit_start = fm_perf::span();
        self.queue.submit([encoder.finish()]);
        fm_perf::add(Field::Submit, submit_start);
        self.submissions += 1;
        fm_perf::bump(Counter::Submissions);
        fm_perf::add_to(Counter::FftChunks, chunks_u64);
        fm_perf::add_to(Counter::InputBytes, total_bytes as u64);
        fm_perf::max_of(Counter::MaxFftChunksPerSubmission, chunks_u64);

        // Map every channel's staging buffers once, wait once, then copy.
        // Each buffer is copied straight into a typed vector, so the readback
        // never round-trips through an untyped `Vec<u8>`.
        let mut read_order = Vec::with_capacity(channel_offsets.len());
        let mut buffers: Vec<(&wgpu::Buffer, u64, ReadbackKind)> = Vec::new();
        for (channel_id, offsets) in &channel_offsets {
            let Some(channel) = self.channels.get(channel_id) else {
                continue;
            };
            read_order.push(*channel_id);
            if offsets.iq > 0 {
                buffers.push((&channel.iq_staging, offsets.iq, ReadbackKind::Iq));
            }
            if offsets.audio > 0 {
                buffers.push((&channel.audio_staging, offsets.audio, ReadbackKind::F32));
            }
            if offsets.power > 0 {
                buffers.push((&channel.power_staging, offsets.power, ReadbackKind::F32));
            }
        }
        let mut data = read_back_many(&self.device, &buffers);
        drop(buffers);

        #[derive(Default)]
        struct ReadCursors {
            iq: usize,
            audio: usize,
            power: usize,
        }
        let mut reads: BTreeMap<
            ChannelId,
            (ReadbackData, ReadbackData, ReadbackData, ReadCursors),
        > = BTreeMap::new();
        let mut data_index = 0usize;
        for channel_id in read_order {
            let offsets = channel_offsets[&channel_id];
            let mut take = |bytes: u64, empty: fn() -> ReadbackData| {
                if bytes == 0 {
                    empty()
                } else {
                    let value = std::mem::replace(&mut data[data_index], empty());
                    data_index += 1;
                    value
                }
            };
            let iq = take(offsets.iq, ReadbackData::empty_iq);
            let audio = take(offsets.audio, ReadbackData::empty_f32);
            let power = take(offsets.power, ReadbackData::empty_f32);
            reads.insert(channel_id, (iq, audio, power, ReadCursors::default()));
        }

        for (segment, outcome) in batch.iter().zip(outcomes) {
            let item = &pending[segment.pending];
            match outcome {
                None => {
                    for channel_id in &item.participants {
                        if let Some(channel) = self.channels.get_mut(channel_id) {
                            channel
                                .push_result(ChannelResult::empty(item.chunk_index, item.replay));
                        }
                    }
                }
                Some(staged) => {
                    for (channel_id, encoded) in staged {
                        let Some(channel) = self.channels.get_mut(&channel_id) else {
                            continue;
                        };
                        let Some(encoded) = encoded else {
                            channel
                                .push_result(ChannelResult::empty(item.chunk_index, item.replay));
                            continue;
                        };
                        let (iq_data, audio_data, power_data, cursors) =
                            reads.get_mut(&channel_id).unwrap();

                        let parse_start = fm_perf::span();
                        // Power is only summed, so borrow it in place. IQ and
                        // audio are retained for playback/export and are
                        // copied once each into their own box.
                        let power = take_readback_slice(
                            power_data.f32(),
                            &mut cursors.power,
                            encoded.power_bytes,
                        );
                        let energy = if power.is_empty() {
                            0.0
                        } else {
                            power.iter().sum::<f32>()
                                / (encoded.istft_rows as f32 * channel.demod_chunk as f32)
                        };
                        let iq = take_readback(iq_data.iq(), &mut cursors.iq, encoded.iq_bytes);
                        let audio = take_readback(
                            audio_data.f32(),
                            &mut cursors.audio,
                            encoded.resampled_bytes,
                        );
                        fm_perf::add(Field::Parse, parse_start);
                        channel.push_result(ChannelResult {
                            chunk_index: item.chunk_index,
                            replay: item.replay,
                            rows: encoded.istft_rows,
                            energy,
                            iq,
                            audio,
                        });
                    }
                }
            }
            if item.replay {
                self.replay_processed =
                    Some(self.replay_processed.map_or(item.chunk_index, |processed| {
                        processed.max(item.chunk_index)
                    }));
            }
            if segment.last && !item.replay {
                self.chunks_processed += 1;
            }
        }
    }

    /// Report empty results for every segment after a shared encode failure.
    fn finish_batch_errors(&mut self, pending: &[PendingChainChunk], batch: &[BatchSegment]) {
        for segment in batch {
            let item = &pending[segment.pending];
            for channel_id in &item.participants {
                if let Some(channel) = self.channels.get_mut(channel_id) {
                    channel.push_result(ChannelResult::empty(item.chunk_index, item.replay));
                }
            }
            if item.replay {
                self.replay_processed =
                    Some(self.replay_processed.map_or(item.chunk_index, |processed| {
                        processed.max(item.chunk_index)
                    }));
            }
            if segment.last && !item.replay {
                self.chunks_processed += 1;
            }
        }
    }

    fn take_results(&mut self, channel_id: ChannelId) -> Vec<ChannelResult> {
        self.channels
            .get_mut(&channel_id)
            .map(|channel| std::mem::take(&mut channel.results))
            .unwrap_or_default()
    }
}

type ChainKey = (crate::processor::ProcessorGroup, ClipId);

/// Clip chains are shared by every processor instance attached to the same
/// clip and device. The analysis worker creates one processor instance per
/// user processor, so the registry is what composes them into a single chain.
fn clip_chains() -> &'static Mutex<HashMap<ChainKey, Weak<Mutex<ClipChain>>>> {
    static CHAINS: OnceLock<Mutex<HashMap<ChainKey, Weak<Mutex<ClipChain>>>>> = OnceLock::new();
    CHAINS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn clip_chain(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    group: crate::processor::ProcessorGroup,
    clip_id: ClipId,
    fft_size: usize,
    sample_rate: f64,
) -> Option<Arc<Mutex<ClipChain>>> {
    let key = (group, clip_id);
    let mut chains = clip_chains().lock().unwrap();
    if let Some(chain) = chains.get(&key).and_then(Weak::upgrade) {
        if chain.lock().unwrap().fft_size != fft_size {
            log::error!("FM processors for clip {clip_id} require different shared STFT sizes");
            return None;
        }
        return Some(chain);
    }
    chains.remove(&key);
    let chain = Arc::new(Mutex::new(ClipChain::new(
        device,
        queue,
        fft_size,
        sample_rate,
        processing_batch_target_ms(),
    )));
    chains.insert(key, Arc::downgrade(&chain));
    Some(chain)
}

fn unregister_channel(
    group: crate::processor::ProcessorGroup,
    clip_id: ClipId,
    channel_id: ChannelId,
) {
    let key = (group, clip_id);
    let mut chains = clip_chains().lock().unwrap();
    let Some(chain) = chains.get(&key).and_then(Weak::upgrade) else {
        chains.remove(&key);
        return;
    };
    let empty = {
        // A drop must not panic even if an earlier panic poisoned the lock.
        let mut chain = match chain.lock() {
            Ok(chain) => chain,
            Err(poisoned) => poisoned.into_inner(),
        };
        chain.unregister(channel_id);
        chain.is_empty()
    };
    if empty {
        chains.remove(&key);
    }
}

pub struct ClipProcessor {
    clip_id: ClipId,
    clip_name: String,
    group: crate::processor::ProcessorGroup,

    output_sample_rate: f64,
    channel_id: ChannelId,
    chain: Arc<Mutex<ClipChain>>,

    squelch_low: f32,
    squelch_high: f32,
    active_transmission: Option<TransmissionId>,
    clip_reference_time: f64,
    clip_chunk_size: usize,
    clip_sample_rate: f64,
}

/// Frequency of a DC-centered bin, which may lie outside the clip's range.
fn fft_bin2freq(fft_size: usize, bin: i64) -> f64 {
    (bin as f64 - (fft_size / 2) as f64) / fft_size as f64
}

/// Nearest DC-centered bin for a frequency, which may lie outside the clip's
/// range. Casting saturates, so absurd frequencies stay finite bin indices.
fn fft_freq2bin(fft_size: usize, freq: f64) -> i64 {
    ((freq * fft_size as f64) + (fft_size / 2) as f64).round() as i64
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl ClipProcessor {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
        clip_id: ClipId,
        descriptor: &ClipDescriptor,
        parameters: &FmProcessorParameters,
    ) -> Option<ClipProcessor> {
        let min_fft_size = (descriptor.sample_rate / TARGET_BIN_SIZE).ceil() as usize;
        let fft_size = min_fft_size.next_power_of_two().max(4);
        let batch_fft_chunks = batch_fft_chunks_for(
            fft_size,
            descriptor.sample_rate,
            processing_batch_target_ms(),
        );

        let channel =
            ChannelState::new(device, descriptor, parameters, fft_size, batch_fft_chunks)?;
        let output_sample_rate = channel.output_sample_rate;
        let chain = clip_chain(
            device,
            queue,
            group,
            clip_id,
            fft_size,
            descriptor.sample_rate,
        )?;
        let channel_id = {
            let mut chain = chain.lock().unwrap();
            if !chain.channels.is_empty() && chain.fft_size != fft_size {
                return None;
            }
            chain.register(channel)
        };

        Some(ClipProcessor {
            clip_id,
            clip_name: descriptor.name.clone(),
            group,
            output_sample_rate,
            channel_id,
            chain,
            squelch_low: 10_f64
                .powf(0.1 * (parameters.squelch_db - parameters.squelch_hysteresis_db))
                as f32,
            squelch_high: 10_f64.powf(0.1 * parameters.squelch_db) as f32,
            active_transmission: None,
            clip_reference_time: descriptor.reference_time,
            clip_chunk_size: descriptor.chunk_size,
            clip_sample_rate: descriptor.sample_rate,
        })
    }

    fn process_chunk(&mut self, index: isize, data: &RawIqSamples) {
        let _prof = fm_perf::Guard::new(Field::ProcessChunk);
        let (bytes, format) = match data {
            RawIqSamples::CS8(samples) => (bytemuck::cast_slice(samples), SampleFormat::I8),
            RawIqSamples::CF32(samples) => (bytemuck::cast_slice(samples), SampleFormat::F32),
        };
        self.chain
            .lock()
            .unwrap()
            .enqueue_chunk(self.channel_id, index, bytes, format);
    }

    fn flush(&mut self, sender: &mut Sender<FmMessage>, transmission_id_factory: &mut IdFactory) {
        let results = {
            let mut chain = self.chain.lock().unwrap();
            chain.flush();
            chain.take_results(self.channel_id)
        };
        for result in results {
            self.update_transmission(
                result.energy,
                result.chunk_index,
                result.iq,
                result.audio.into(),
                sender,
                transmission_id_factory,
            );
        }
    }

    fn finish(&mut self, sender: &mut Sender<FmMessage>, transmission_id_factory: &mut IdFactory) {
        self.flush(sender, transmission_id_factory);
        if let Some(transmission) = self.active_transmission.take() {
            sender.send(FmMessage::EndTransmission(transmission)).ok();
        }
    }

    fn update_transmission(
        &mut self,
        energy: f32,
        chunk_index: isize,
        iq_data: Box<[Complex<f32>]>,
        audio_data: Arc<[f32]>,
        sender: &mut Sender<FmMessage>,
        transmission_id_factory: &mut IdFactory,
    ) {
        let active_transmission_id = match &mut self.active_transmission {
            Some(transmission) => {
                if energy < self.squelch_low {
                    sender.send(FmMessage::EndTransmission(*transmission)).ok();
                    self.active_transmission = None;
                    return;
                }
                Some(*transmission)
            }
            None => {
                if energy > self.squelch_high {
                    let transmission_id = transmission_id_factory.create();
                    self.active_transmission = Some(transmission_id);
                    let period = self.clip_chunk_size as f64 / self.clip_sample_rate;
                    sender
                        .send(FmMessage::StartTransmission {
                            transmission_id,
                            clip_id: self.clip_id,
                            clip_name: self.clip_name.clone(),
                            reference_time: self.clip_reference_time,
                            start_index: chunk_index,
                            period,
                            iq_sample_rate: self.output_sample_rate,
                        })
                        .ok();
                    fm_perf::bump(Counter::StartTransmissions);
                    Some(transmission_id)
                } else {
                    None
                }
            }
        };

        if let Some(transmission_id) = active_transmission_id {
            sender
                .send(FmMessage::PushChunk {
                    transmission_id,
                    iq_data,
                    audio_data,
                })
                .ok();
            fm_perf::bump(Counter::PushChunks);
        }
    }
}

impl Drop for ClipProcessor {
    fn drop(&mut self) {
        unregister_channel(self.group, self.clip_id, self.channel_id);
    }
}

/// Element type of one staging readback.
#[derive(Clone, Copy)]
enum ReadbackKind {
    Iq,
    F32,
}

/// A mapped staging buffer copied into its native element type.
enum ReadbackData {
    Iq(Vec<Complex<f32>>),
    F32(Vec<f32>),
}

impl ReadbackData {
    fn empty_iq() -> Self {
        Self::Iq(Vec::new())
    }

    fn empty_f32() -> Self {
        Self::F32(Vec::new())
    }

    fn empty(kind: ReadbackKind) -> Self {
        match kind {
            ReadbackKind::Iq => Self::empty_iq(),
            ReadbackKind::F32 => Self::empty_f32(),
        }
    }

    fn iq(&self) -> &[Complex<f32>] {
        match self {
            Self::Iq(data) => data,
            Self::F32(_) => panic!("expected IQ readback data"),
        }
    }

    fn f32(&self) -> &[f32] {
        match self {
            Self::F32(data) => data,
            Self::Iq(_) => panic!("expected f32 readback data"),
        }
    }
}

/// Borrow `bytes` worth of elements starting at `cursor`.
///
/// Staging buffers are shared by every segment in a batch, so each segment
/// takes its own slice rather than the whole mapped buffer.
fn take_readback_slice<'a, T>(data: &'a [T], cursor: &mut usize, bytes: u64) -> &'a [T] {
    if bytes == 0 {
        return &[];
    }
    let count = bytes as usize / std::mem::size_of::<T>();
    let end = (*cursor + count).min(data.len());
    let value = &data[*cursor..end];
    *cursor = end;
    value
}

/// Copy `bytes` worth of elements starting at `cursor` into an owned box.
fn take_readback<T: Copy>(data: &[T], cursor: &mut usize, bytes: u64) -> Box<[T]> {
    take_readback_slice(data, cursor, bytes).into()
}

/// Map every buffer, wait once for the submission that produced them, then
/// copy each result into its typed element view.
fn read_back_many(
    device: &wgpu::Device,
    buffers: &[(&wgpu::Buffer, u64, ReadbackKind)],
) -> Vec<ReadbackData> {
    if buffers.is_empty() {
        return Vec::new();
    }
    // One channel per batch rather than per buffer: a 5-channel batch maps 15
    // staging buffers, and per-buffer channels meant 15 allocations per batch.
    let (sender, receiver) = std::sync::mpsc::channel();
    for (index, &(buffer, bytes, _)) in buffers.iter().enumerate() {
        let sender = sender.clone();
        let map_start = fm_perf::span();
        buffer
            .slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send((index, result)).ok();
            });
        fm_perf::add(Field::ReadbackMapAsync, map_start);
    }
    drop(sender);

    let poll_start = fm_perf::span();
    let poll_result = device.poll(wgpu::PollType::wait_indefinitely());
    fm_perf::add(Field::ReadbackPollFirst, poll_start);
    if let Err(ref error) = poll_result {
        log::error!("FM readback poll failed: {error}");
        return buffers
            .iter()
            .map(|&(_, _, kind)| ReadbackData::empty(kind))
            .collect();
    }

    let mut mapped: Vec<Option<Result<(), wgpu::BufferAsyncError>>> = vec![None; buffers.len()];
    for _ in 0..buffers.len() {
        match receiver.recv() {
            Ok((index, result)) => mapped[index] = Some(result),
            Err(error) => {
                log::error!("FM readback callback dropped: {error}");
                break;
            }
        }
    }

    let mut results = Vec::with_capacity(buffers.len());
    for (index, &(buffer, bytes, kind)) in buffers.iter().enumerate() {
        let copy_start = fm_perf::span();
        let data = match mapped[index].take() {
            Some(Ok(())) => {
                let slice = buffer.slice(0..bytes);
                let view = slice
                    .get_mapped_range()
                    .expect("FM readback mapped range unavailable");
                // wgpu maps staging ranges at `COPY_BUFFER_ALIGNMENT`, and
                // every staged element is written whole, so the byte range
                // is a valid typed view of the element type.
                let data = match kind {
                    ReadbackKind::Iq => {
                        ReadbackData::Iq(bytemuck::cast_slice::<u8, Complex<f32>>(&view).to_vec())
                    }
                    ReadbackKind::F32 => {
                        ReadbackData::F32(bytemuck::cast_slice::<u8, f32>(&view).to_vec())
                    }
                };
                drop(view);
                buffer.unmap();
                fm_perf::bump(Counter::Readbacks);
                fm_perf::add_to(Counter::ReadbackBytes, bytes);
                data
            }
            Some(Err(error)) => {
                log::error!("FM readback map failed: {error}");
                ReadbackData::empty(kind)
            }
            None => ReadbackData::empty(kind),
        };
        fm_perf::add(Field::ReadbackCopy, copy_start);
        results.push(data);
    }
    results
}

pub enum FmMessage {
    Reset,
    StartTransmission {
        transmission_id: TransmissionId,
        clip_id: ClipId,
        clip_name: String,
        reference_time: f64,
        start_index: isize,
        period: f64,
        iq_sample_rate: f64,
    },
    EndTransmission(TransmissionId),
    PushChunk {
        transmission_id: TransmissionId,
        iq_data: Box<[Complex<f32>]>,
        audio_data: Arc<[f32]>,
    },
}

impl std::fmt::Debug for FmMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reset => write!(f, "Reset"),
            Self::StartTransmission {
                transmission_id,
                clip_id,
                clip_name,
                reference_time,
                start_index,
                period,
                iq_sample_rate,
            } => f
                .debug_struct("StartTransmission")
                .field("transmission_id", transmission_id)
                .field("clip_id", clip_id)
                .field("clip_name", clip_name)
                .field("reference_time", reference_time)
                .field("start_index", start_index)
                .field("period", period)
                .field("iq_sample_rate", iq_sample_rate)
                .finish(),
            Self::EndTransmission(arg0) => f.debug_tuple("EndTransmission").field(arg0).finish(),
            Self::PushChunk {
                transmission_id,
                iq_data,
                audio_data,
            } => f
                .debug_struct("PushChunk")
                .field("transmission_id", transmission_id)
                .field("iq_data.len()", &iq_data.len())
                .field("audio_data.len()", &audio_data.len())
                .finish(),
        }
    }
}

///////////////////////////////////////////////////////////////////////////////

pub struct FmUi {
    inspector_state: Option<TransmissionInspectorState>,
    player: Option<Player>,
    /// Cached `iq_plot_half_extent` for the inspected `(transmission, chunk)`.
    /// The IQ payload is immutable once pushed, so the peak is scanned once
    /// per inspected chunk rather than once per frame.
    iq_extent_cache: Option<(TransmissionId, isize, f32)>,
}

impl FmUi {
    pub fn new() -> Self {
        FmUi {
            inspector_state: None,
            player: None,
            iq_extent_cache: None,
        }
    }

    fn inspect_and_play(
        inspector_state: &mut Option<TransmissionInspectorState>,
        player: &mut Option<Player>,
        transmission_id: TransmissionId,
        time: f64,
    ) {
        let inspector = inspector_state.get_or_insert_with(|| TransmissionInspectorState {
            transmission_id,
            time,
            play_state: PlayState::Paused,
        });

        inspector.time = time;
        inspector.transmission_id = transmission_id;

        // Play this transmission
        if inspector.play_state != PlayState::Play {
            inspector.play_state = PlayState::PlayTemp {
                seek_on_release: time,
            };
        }
        *player = None; // Invalidate the player due to seek
    }

    fn stop_temp_play(
        inspector_state: &mut TransmissionInspectorState,
        player: &mut Option<Player>,
        seek_time: f64,
    ) {
        if inspector_state.play_state != PlayState::Play {
            inspector_state.time = seek_time;
            *player = None; // Invalidate the player due to seek
        }

        // Clear temp_play
        inspector_state.play_state = PlayState::Paused;
    }
}

impl ProcessorUi for FmUi {
    fn draw_clip(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        _dt: f64,
        clip_id: ClipId,
        clip_response: &mut egui::Response,
    ) {
        let fm_history = history
            .as_any_mut()
            .downcast_mut::<FmHistory>()
            .expect("FmUi should only be used with FmHistory");

        let freq_min = fm_history.frequency - 0.5 * fm_history.bandwidth;
        let freq_max = fm_history.frequency + 0.5 * fm_history.bandwidth;
        for (transmission_id, transmission) in fm_history.transmissions.iter() {
            if transmission.chunks.is_empty() || transmission.clip_id != clip_id {
                continue;
            }

            ui.push_id(
                ui.scope_id().with(("transmission", transmission_id)),
                |ui| {
                    let start_time = transmission.start_time();
                    let end_time = transmission.end_time();

                    // Determine playhead position if this transmission is being inspected
                    let playhead = self
                        .inspector_state
                        .as_ref()
                        .filter(|s| s.transmission_id == *transmission_id)
                        .map(|s| s.time);

                    let StreamTransmissionResponse {
                        response,
                        pressed_at,
                    } = stream_transmission_ui(
                        start_time,
                        end_time,
                        freq_min,
                        freq_max,
                        playhead,
                        ui,
                        figure_painter,
                        figure_rect,
                        viewport,
                    );

                    // Handle inspector state updates based on user interaction
                    if let Some(time) = pressed_at {
                        // Handle click and drag behavior similar to canvas
                        if response.hovered() && ui.ctx().input(|i| i.pointer.primary_pressed()) {
                            Self::inspect_and_play(
                                &mut self.inspector_state,
                                &mut self.player,
                                *transmission_id,
                                time,
                            )
                        }
                    }

                    // Pass hover/click down to parent
                    *clip_response = clip_response.union(response.clone());

                    egui::Popup::context_menu(&response)
                        .id(ui.scope_id().with("context_menu"))
                        .show(|ui| {
                            if ui.button("Export audio...").clicked() {
                                ui.close();

                                // Sanitize the channel name for use as a filename
                                let default_name =
                                    format!("fm.wav").replace(" ", "_").replace("/", "_");

                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name(&default_name)
                                    .add_filter("WAV Audio", &["wav"])
                                    .save_file()
                                {
                                    if let Err(e) = transmission.export_audio_data(&path) {
                                        eprintln!("Failed to export audio data: {}", e);
                                    }
                                }
                            }
                            if ui.button("Export IQ data...").clicked() {
                                ui.close();

                                // Sanitize the channel name for use as a filename
                                let default_name =
                                    format!("fm_{}sps.raw", transmission.iq_sample_rate.round())
                                        .replace(" ", "_")
                                        .replace("/", "_");

                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name(&default_name)
                                    .add_filter("Raw (complex f32 samples)", &["raw"])
                                    .save_file()
                                {
                                    if let Err(e) = transmission.export_iq_data(&path) {
                                        eprintln!("Failed to export IQ data: {}", e);
                                    }
                                }
                            }
                        });
                    //response.on_hover_text(descriptor.name.clone());
                },
            );
        }
    }

    fn draw(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        id: egui::Id,
        dt: f64,
    ) {
        let fm_history = history
            .as_any_mut()
            .downcast_mut::<FmHistory>()
            .expect("FmUi should only be used with FmHistory");

        let mut close_inspector = false;

        // Show list of available transmissions
        egui::ScrollArea::vertical()
            .max_height(400.0)
            .show(ui, |ui| {
                for (transmission_id, transmission) in fm_history.transmissions.iter() {
                    if transmission.chunks.is_empty() {
                        continue;
                    }
                    let start_time = transmission.start_time();
                    let end_time = transmission.end_time();
                    let duration = end_time - start_time;

                    let is_current = self
                        .inspector_state
                        .as_ref()
                        .map_or(false, |s| s.transmission_id == *transmission_id);

                    let label = format!(
                        "{} | {:.2}s - {:.2}s ({:.2}s)",
                        transmission.clip_name, start_time, end_time, duration
                    );

                    let response = ui.add(
                        egui::Button::new(label)
                            .selected(is_current)
                            .sense(egui::Sense::click_and_drag()),
                    );

                    // Handle click and drag behavior similar to canvas
                    if response.hovered() && ui.ctx().input(|i| i.pointer.primary_pressed()) {
                        Self::inspect_and_play(
                            &mut self.inspector_state,
                            &mut self.player,
                            *transmission_id,
                            start_time,
                        );
                    }
                }
            });

        // This variable is slightly different from inspector.play_state
        // because it may be set to false if the end of a transmission has been reached
        let mut playing = false;

        if let Some(inspector) = &mut self.inspector_state
            && let Some(transmission) = fm_history.transmissions.get(&inspector.transmission_id)
        {
            // Handle mouse release--stop temp play
            if let PlayState::PlayTemp { seek_on_release } = inspector.play_state
                && !ui.ctx().input(|i| i.pointer.primary_down())
            {
                Self::stop_temp_play(inspector, &mut self.player, seek_on_release);
            }

            // Advance the inspector playhead
            if !matches!(inspector.play_state, PlayState::Paused) {
                inspector.time += dt;
                playing = true;
            }

            // Clamp inspector time to the bounds of the transmission being inspected
            let start_time = transmission.start_time();
            let end_time = transmission.end_time();
            if inspector.time > end_time {
                if inspector.play_state == PlayState::Play {
                    // Advance to next clip if there is one.
                    // Otherwise, stop playing.
                    let next_transmission_id = inspector.transmission_id + 1;
                    if let Some(next_transmission) =
                        fm_history.transmissions.get(&next_transmission_id)
                    {
                        let next_start_time = next_transmission.start_time();
                        inspector.transmission_id = next_transmission_id;
                        inspector.time = next_start_time;
                        self.player = None; // Invalidate the player due to seek
                    } else {
                        inspector.time = end_time;
                        playing = false;
                    }
                } else {
                    // Clamp to the end of the transmission
                    inspector.time = end_time;
                }
            } else {
                // Clamp inspector playhead to start of clip
                if inspector.time < start_time {
                    inspector.time = start_time;
                }
            }
        } else {
            self.inspector_state = None;
            self.player = None;
        }

        if let Some(inspector) = &mut self.inspector_state {
            ui.add_space(10.0);
            ui.separator();

            // Playback controls
            ui.horizontal(|ui| {
                let (enabled, play_text) = match inspector.play_state {
                    PlayState::PlayTemp { .. } => (false, ui_glyphs::PAUSE),
                    PlayState::Play => (true, ui_glyphs::PAUSE),
                    PlayState::Paused => (true, ui_glyphs::PLAY),
                };

                // Seek backwards button
                let prev_button = ui
                    .add_enabled(enabled, egui::Button::new(ui_glyphs::PREVIOUS))
                    .on_hover_text("Previous");
                if prev_button.double_clicked() {
                    // Double-click: go to previous transmission if it exists
                    if inspector.transmission_id > 0 {
                        let prev_transmission_id = inspector.transmission_id - 1;
                        if let Some(prev_transmission) =
                            fm_history.transmissions.get(&prev_transmission_id)
                        {
                            let prev_start_time = prev_transmission.start_time();
                            inspector.transmission_id = prev_transmission_id;
                            inspector.time = prev_start_time;
                            self.player = None; // Invalidate the player due to seek
                        }
                    }
                } else if prev_button.clicked() {
                    // Single click: go to start of current transmission
                    if let Some(transmission) =
                        fm_history.transmissions.get(&inspector.transmission_id)
                    {
                        let start_time = transmission.start_time();
                        inspector.time = start_time;
                        self.player = None; // Invalidate the player due to seek
                    }
                }

                // Play button
                let play_label = if play_text == ui_glyphs::PAUSE {
                    "Pause"
                } else {
                    "Play"
                };
                let play_button = ui
                    .add_enabled(enabled, egui::Button::new(play_text))
                    .on_hover_text(play_label);
                if play_button.clicked() {
                    inspector.play_state = match inspector.play_state {
                        PlayState::Play => PlayState::Paused,
                        PlayState::Paused | PlayState::PlayTemp { .. } => PlayState::Play,
                    };
                }

                // Seek forward button
                let next_button = ui
                    .add_enabled(enabled, egui::Button::new(ui_glyphs::NEXT))
                    .on_hover_text("Next");
                if next_button.clicked() {
                    if let Some(transmission) =
                        fm_history.transmissions.get(&inspector.transmission_id)
                    {
                        let end_time = transmission.end_time();

                        // Try to advance to next transmission
                        let next_transmission_id = inspector.transmission_id + 1;
                        if let Some(next_transmission) =
                            fm_history.transmissions.get(&next_transmission_id)
                        {
                            let next_start_time = next_transmission.start_time();
                            inspector.transmission_id = next_transmission_id;
                            inspector.time = next_start_time;
                            self.player = None; // Invalidate the player due to seek
                        } else {
                            // No next transmission, go to end of current
                            inspector.time = end_time;
                            self.player = None; // Invalidate the player due to seek
                        }
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                    if ui.button(ui_glyphs::CLOSE).on_hover_text("Close").clicked() {
                        close_inspector = true;
                    }
                });
            });

            ui.separator();
            ui.label(format!("Inspecting: {:.3}s", inspector.time));
            ui.separator();
        }

        if let Some(inspector) = &mut self.inspector_state
            && let Some(transmission) = fm_history.transmissions.get(&inspector.transmission_id)
        {
            let mut pressed_at = None;

            // Find the chunk closest to the inspected time
            let chunk_index = transmission.chunk_at_time(inspector.time);
            let chunk = &transmission.chunks[chunk_index];
            ui.label(format!("Chunk index: {}", chunk_index));
            ui.label(format!("Audio samples: {}", chunk.audio_data.len()));
            ui.label(format!("IQ samples: {}", chunk.iq_data.len()));

            ui.separator();

            // IQ Scatter Plot
            let num_iq_samples = chunk.iq_data.len();
            let stride = if num_iq_samples <= 100 {
                1
            } else {
                num_iq_samples / 100
            };

            // Target max value for scaling; cached per inspected chunk so the
            // whole IQ payload is not rescanned every frame.
            let target_max_val = match self.iq_extent_cache {
                Some((cached_transmission, cached_chunk, extent))
                    if cached_transmission == inspector.transmission_id
                        && cached_chunk == chunk_index =>
                {
                    extent
                }
                _ => {
                    let extent = iq_plot_half_extent(&chunk.iq_data);
                    self.iq_extent_cache = Some((inspector.transmission_id, chunk_index, extent));
                    extent
                }
            };

            // Store target in memory and animate toward it
            let iq_plot_id = egui::Id::unique((id, inspector.transmission_id, "iq_max"));
            ui.ctx()
                .data_mut(|d| d.insert_temp(iq_plot_id, target_max_val));
            let animated_max_val = ui.ctx().animate_value_with_time(
                iq_plot_id.with("animated"),
                target_max_val,
                1., // animation time in seconds
            );

            // Create IQ points for plotting
            let iq_points: Vec<[f64; 2]> = chunk
                .iq_data
                .iter()
                .step_by(stride)
                .map(|c| [c.re as f64, c.im as f64])
                .collect();

            use egui_plot::{Line, Plot, Points};
            if iq_points.is_empty() {
                ui.label("(no IQ samples in this chunk)");
            } else {
                let plot_max = animated_max_val.max(1e-6) as f64;
                Plot::new("iq_scatter")
                    .allow_axis_zoom_drag(false)
                    .allow_boxed_zoom(false)
                    .allow_double_click_reset(false)
                    .allow_drag(false)
                    .allow_scroll(false)
                    .allow_zoom(false)
                    .show_axes(false)
                    .width(200.0)
                    .height(200.0)
                    .auto_bounds(false)
                    .show(ui, |plot_ui| {
                        // `default_*_bounds` only seeds the stored range, so set
                        // the runtime bounds every frame to track the data.
                        plot_ui.set_plot_bounds(egui_plot::PlotBounds::from_min_max(
                            [-plot_max, -plot_max],
                            [plot_max, plot_max],
                        ));
                        plot_ui.points(Points::new("iq", iq_points).radius(2.0));
                    });
            }

            ui.separator();

            // Audio Waveform Plot
            let plot_width = 300.0;
            let plot_height = 200.0;
            let num_audio_samples = chunk.audio_data.len();
            let audio_stride = (num_audio_samples as f32 / plot_width).ceil().max(1.0) as usize;

            // Create audio points for plotting
            let audio_points: Vec<[f64; 2]> = chunk
                .audio_data
                .iter()
                .enumerate()
                .step_by(audio_stride)
                .map(|(i, &sample)| [i as f64, sample as f64])
                .collect();

            if audio_points.is_empty() {
                ui.label("(no audio samples in this chunk)");
            } else {
                Plot::new("audio_waveform")
                    .allow_axis_zoom_drag(false)
                    .allow_boxed_zoom(false)
                    .allow_double_click_reset(false)
                    .allow_drag(false)
                    .allow_scroll(false)
                    .allow_zoom(false)
                    .show_axes(false)
                    .width(plot_width)
                    .height(plot_height)
                    .auto_bounds(false)
                    .show_grid(false)
                    .show(ui, |plot_ui| {
                        // The x range depends on the current chunk length, so set
                        // the runtime bounds each frame rather than relying on
                        // the initial default bounds.
                        plot_ui.set_plot_bounds(egui_plot::PlotBounds::from_min_max(
                            [0.0, -1.0],
                            [audio_plot_x_max(num_audio_samples), 1.0],
                        ));
                        plot_ui.line(Line::new("audio", audio_points));
                    });
            }

            // Handle audio playback
            let time = inspector.time;

            if playing {
                if self.player.is_none() {
                    match AudioOutput::new() {
                        Ok(audio_output) => {
                            self.player = Some(Player {
                                audio_output,
                                next_seq_num: chunk_index,
                                time_adj: 0.,
                            });
                        }
                        Err(error) => {
                            // No output device (or the stream failed to
                            // start). Stop playback instead of panicking the
                            // UI thread; the user can press play again after
                            // fixing the device.
                            log::error!("Audio playback unavailable: {error}");
                            inspector.play_state = PlayState::Paused;
                        }
                    }
                }

                let mut audio_failed = false;
                if let Some(player) = &mut self.player {
                    // Feed new audio data to the audio player
                    let start = player.next_seq_num;
                    let end = transmission
                        .chunk_boundary_at_time(time + AUDIO_LOOKAHEAD_DURATION)
                        .min(transmission.chunks.end_index());
                    if end > start {
                        let bufs =
                            transmission
                                .chunks
                                .range(start..end)
                                .enumerate()
                                .map(|(i, chunk)| {
                                    let seq_num = start + i as isize;
                                    AudioBuffer {
                                        seq_num,
                                        data: chunk.audio_data.clone(),
                                    }
                                });

                        match player.audio_output.feed(bufs) {
                            Ok(FeedResult {
                                last_played_seq_num,
                                underrun,
                            }) => {
                                if underrun {
                                    eprintln!("Audio underrun!");
                                }
                                player.next_seq_num = end;

                                // Look up last_played_seq_num and set_time
                                // based on it, to keep the inspector time
                                // (playhead) synchronized to the actual audio
                                // rate.
                                if let Some(last_played_seq_num) = last_played_seq_num {
                                    let player_time = transmission
                                        .chunk_start_time(last_played_seq_num as f64 as isize);
                                    let chunk_time = transmission.chunk_start_time(chunk_index);
                                    // Apply strong LPF since we have relatively poor
                                    // introspection into audio
                                    let new_adj = (player_time - chunk_time) as f32;
                                    let alpha = 0.0001;
                                    player.time_adj += alpha * (new_adj - player.time_adj);
                                    inspector.time += player.time_adj as f64;
                                }
                            }
                            Err(error) => {
                                // Device loss or a dropped output. Treat it as
                                // "stop playing" rather than panicking on the
                                // next feed.
                                log::error!("Audio playback stopped: {error}");
                                audio_failed = true;
                            }
                        }
                    }
                }

                if audio_failed {
                    self.player = None;
                    inspector.play_state = PlayState::Paused;
                }
            } else {
                // Not playing - clear the player
                self.player = None;
            }

            // Handle mouse down on the inspector.
            if let Some(time) = pressed_at.take() {
                let transmission_id = inspector.transmission_id;
                Self::inspect_and_play(
                    &mut self.inspector_state,
                    &mut self.player,
                    transmission_id,
                    time,
                )
            }
        } else {
            self.inspector_state = None;
            self.player = None;
        }

        if close_inspector {
            self.inspector_state = None;
            self.player = None;
        }
    }
}

pub struct FmHistory {
    frequency: f64,
    bandwidth: f64,
    receiver: Receiver<FmMessage>,
    pub transmissions: BTreeMap<TransmissionId, FmTransmission>,
}

impl FmHistory {
    pub fn new(frequency: f64, bandwidth: f64, receiver: Receiver<FmMessage>) -> Self {
        FmHistory {
            frequency,
            bandwidth,
            receiver,
            transmissions: BTreeMap::new(),
        }
    }
}

impl ProcessorHistory for FmHistory {
    fn update(&mut self) {
        let _prof = fm_perf::Guard::new(Field::HistoryUpdate);
        for msg in self.receiver.try_iter() {
            match msg {
                FmMessage::Reset => {
                    self.transmissions.clear();
                }
                FmMessage::StartTransmission {
                    transmission_id,
                    clip_id,
                    clip_name,
                    reference_time,
                    start_index,
                    period,
                    iq_sample_rate,
                } => match self.transmissions.entry(transmission_id) {
                    Entry::Vacant(e) => {
                        e.insert(FmTransmission::new(
                            clip_id,
                            clip_name,
                            reference_time,
                            start_index,
                            period,
                            iq_sample_rate,
                        ));
                    }
                    Entry::Occupied(_) => {
                        panic!("Tried to add a new transmission that already exists");
                    }
                },
                FmMessage::EndTransmission(transmission_id) => {
                    if let Some(transmission) = self.transmissions.get_mut(&transmission_id) {
                        transmission.active = false;
                    }
                    // Transmission may be missing if it was expired
                }
                FmMessage::PushChunk {
                    transmission_id,
                    iq_data,
                    audio_data,
                } => {
                    if let Some(transmission) = self.transmissions.get_mut(&transmission_id) {
                        transmission.push(iq_data, audio_data);
                    }
                    // Transmission may be missing if it was expired
                }
            }
        }
    }

    fn expire(&mut self, retain_time: f64) {
        self.transmissions
            .retain(|_, transmission| transmission.prune_old_data(retain_time));
    }

    fn new_ui(&self) -> Box<dyn ProcessorUi> {
        Box::new(FmUi::new())
    }

    fn name(&self) -> &str {
        "FM Demodulator"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub struct FmTransmission {
    active: bool,
    clip_id: ClipId,
    clip_name: String,
    /// Document chunk period, used for the first chunk's nominal start time
    /// and as a duration fallback for an empty pushed chunk.
    period: f64,
    iq_sample_rate: f64,
    /// Start time before the first chunk arrives.
    initial_time: f64,
    chunks: ChunkedDeque<FmTransmissionChunk>,
}

impl FmTransmission {
    fn new(
        clip_id: ClipId,
        clip_name: String,
        reference_time: f64,
        start_index: isize,
        period: f64,
        iq_sample_rate: f64,
    ) -> FmTransmission {
        FmTransmission {
            active: true,
            clip_id,
            clip_name,
            period,
            iq_sample_rate,
            initial_time: reference_time + start_index as f64 * period,
            chunks: ChunkedDeque::starting_at(start_index),
        }
    }

    fn push(&mut self, iq_data: Box<[Complex<f32>]>, audio_data: Arc<[f32]>) {
        // A result chunk contains the output samples completed by the document
        // chunks processed since the previous result. Its duration comes from
        // its sample count, which at narrow bandwidths spans many document
        // chunks rather than one.
        let duration = if !iq_data.is_empty()
            && self.iq_sample_rate.is_finite()
            && self.iq_sample_rate > 0.0
        {
            iq_data.len() as f64 / self.iq_sample_rate
        } else if !audio_data.is_empty() {
            audio_data.len() as f64 / audio::SAMPLE_RATE
        } else {
            self.period
        };
        let start_time = self.end_time();
        let end_time = start_time + duration;
        self.chunks.push_back(FmTransmissionChunk {
            iq_data,
            audio_data,
            start_time,
            end_time,
        });
    }

    fn start_time(&self) -> f64 {
        self.chunks
            .front()
            .map_or(self.initial_time, |chunk| chunk.start_time)
    }

    fn end_time(&self) -> f64 {
        self.chunks
            .back()
            .map_or(self.initial_time, |chunk| chunk.end_time)
    }

    /// Logical chunk index containing `time`, clamped to the stored range.
    fn chunk_at_time(&self, time: f64) -> isize {
        let start = self.chunks.start_index();
        let end = self.chunks.end_index();
        if start >= end {
            return start;
        }
        let mut low = start;
        let mut high = end;
        while low < high {
            let mid = low + (high - low) / 2;
            if self.chunks[mid].start_time <= time {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        (low - 1).clamp(start, end - 1)
    }

    /// First logical chunk index whose start time is at or after `time`.
    fn chunk_boundary_at_time(&self, time: f64) -> isize {
        let start = self.chunks.start_index();
        let end = self.chunks.end_index();
        let mut low = start;
        let mut high = end;
        while low < high {
            let mid = low + (high - low) / 2;
            if self.chunks[mid].start_time < time {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        low
    }

    fn chunk_start_time(&self, index: isize) -> f64 {
        if self.chunks.is_empty() {
            return self.initial_time;
        }
        let clamped = index.clamp(self.chunks.start_index(), self.chunks.end_index() - 1);
        self.chunks[clamped].start_time
    }

    fn prune_old_data(&mut self, retain_time: f64) -> bool {
        let cutoff = if retain_time >= self.end_time() {
            self.chunks.end_index()
        } else if retain_time <= self.start_time() {
            self.chunks.start_index()
        } else {
            self.chunk_at_time(retain_time)
        };
        self.chunks.remove_front(cutoff);
        !self.chunks.is_empty()
    }

    fn export_iq_data(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        use std::io::Write;

        let mut file = std::fs::File::create(path)?;

        for chunk in self.chunks.iter() {
            for sample in &chunk.iq_data {
                file.write_all(&sample.re.to_le_bytes())?;
                file.write_all(&sample.im.to_le_bytes())?;
            }
        }

        file.flush()?;
        Ok(())
    }

    fn export_audio_data(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: audio::SAMPLE_RATE as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        let mut writer = hound::WavWriter::create(path, spec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

        for chunk in self.chunks.iter() {
            for sample in chunk.audio_data.iter() {
                // Convert f32 [-1.0, 1.0] to i16 [-32768, 32767]
                let sample_i16 = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                writer
                    .write_sample(sample_i16)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            }
        }

        writer
            .finalize()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(())
    }
}

#[derive(Clone)]
pub struct FmTransmissionChunk {
    pub iq_data: Box<[Complex<f32>]>,
    /// Shared with playback so feeding the audio queue does not copy the
    /// chunk payload. The transmission history keeps the sole owned copy.
    pub audio_data: Arc<[f32]>,
    start_time: f64,
    end_time: f64,
}

///////////////////////////////////////////////////////////////////////////////

const IQ_PLOT_MARGIN: f32 = 1.5;
const AUDIO_LOOKAHEAD_DURATION: f64 = 0.2;

/// Symmetric half-extent (including [`IQ_PLOT_MARGIN`]) that contains every IQ
/// point. Non-finite samples are ignored; empty and all-zero input yields a
/// small positive value so the plot bounds stay finite and non-degenerate.
fn iq_plot_half_extent(iq_data: &[Complex<f32>]) -> f32 {
    let peak = iq_data
        .iter()
        .map(|c| c.re.abs().max(c.im.abs()))
        .filter(|value| value.is_finite())
        .fold(0.0f32, f32::max);
    let extent = peak * IQ_PLOT_MARGIN;
    if extent.is_finite() {
        extent.max(1e-6)
    } else {
        f32::MAX
    }
}

/// Maximum x for the audio waveform plot. Plotted x values are original sample
/// indices even when the display stride skips points, so the bound comes from
/// the sample count rather than the decimated point count. Empty input still
/// yields a positive, non-degenerate range.
fn audio_plot_x_max(num_audio_samples: usize) -> f64 {
    (num_audio_samples as f64).max(1.0)
}

struct Player {
    audio_output: AudioOutput,
    next_seq_num: isize,
    time_adj: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_slices_are_typed_and_advance_the_cursor() {
        let iq = [
            Complex::new(1.0f32, 2.0),
            Complex::new(3.0, 4.0),
            Complex::new(5.0, 6.0),
        ];
        let mut cursor = 0;
        let first: Box<[Complex<f32>]> = take_readback(&iq, &mut cursor, 16);
        assert_eq!(first.len(), 2);
        assert_eq!(first[1], Complex::new(3.0, 4.0));
        assert_eq!(
            take_readback_slice(&iq, &mut cursor, 8),
            &[Complex::new(5.0, 6.0)]
        );
        assert_eq!(cursor, 3);

        let power = [0.5f32, 1.5, 2.0];
        let mut cursor = 0;
        assert_eq!(
            take_readback_slice(&power, &mut cursor, 8)
                .iter()
                .sum::<f32>(),
            2.0
        );
        assert!(take_readback_slice(&power, &mut cursor, 0).is_empty());
        assert_eq!(cursor, 2);
    }

    fn pending_with_frames(fft_chunks: usize) -> PendingChainChunk {
        PendingChainChunk {
            chunk_index: 0,
            fft_chunks,
            participants: Vec::new(),
            replay: false,
        }
    }

    /// Ticket 0004: 5, 14, 15, 16, and 45 ms of backlog against a 15 ms
    /// target. At the test's synthetic rate one FFT frame spans one
    /// millisecond, so backlog frames equal milliseconds.
    #[test]
    fn batch_splitter_handles_5_14_15_16_45_ms_against_15_ms() {
        let target = 15;
        let cases = [
            (5, vec![5]),
            (14, vec![14]),
            (15, vec![15]),
            (16, vec![15, 1]),
            (45, vec![15, 15, 15]),
        ];
        for (backlog, expected) in cases {
            assert_eq!(
                split_fft_chunks(backlog, target),
                expected,
                "backlog {backlog}ms"
            );

            // The same backlog split as one queued chunk never exceeds the
            // target and covers every frame exactly once.
            let batches = plan_batches(&[pending_with_frames(backlog)], target);
            let sizes: Vec<usize> = batches
                .iter()
                .map(|batch| batch.iter().map(|segment| segment.fft_chunks).sum())
                .collect();
            assert_eq!(sizes, expected, "batches for backlog {backlog}ms");
            assert_eq!(sizes.iter().sum::<usize>(), backlog);
            assert!(sizes.iter().all(|&size| size <= target));
        }
    }

    #[test]
    fn batch_planner_packs_chunks_and_splits_only_when_needed() {
        // Three 5 ms chunks fill one 15 ms batch without splitting.
        let pending: Vec<_> = (0..3).map(|_| pending_with_frames(5)).collect();
        let batches = plan_batches(&pending, 15);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 3);
        assert!(batches[0].iter().all(|segment| segment.fft_chunks == 5));
        assert!(batches[0].last().unwrap().last);

        // A 20-frame chunk splits 15 + 5; the 5 joins the next chunk when it
        // fits, and only the final piece is marked complete.
        let pending = [pending_with_frames(20), pending_with_frames(10)];
        let batches = plan_batches(&pending, 15);
        let sizes: Vec<Vec<usize>> = batches
            .iter()
            .map(|batch| batch.iter().map(|segment| segment.fft_chunks).collect())
            .collect();
        assert_eq!(sizes, vec![vec![15], vec![5, 10]]);
        assert!(
            !batches[0][0].last,
            "first 15 frames do not finish the chunk"
        );
        assert!(batches[1][0].last);
        assert!(batches[1][1].last);
    }

    #[test]
    fn batch_target_rounds_down_to_whole_frames() {
        // One frame is longer than the target: it still forms a batch.
        assert_eq!(batch_fft_chunks_for(8192, 2.4e6, 5.0), 1);
        // 15 ms at 20 MSPS with 8192-point frames is 36.6 frames, rounded down.
        assert_eq!(batch_fft_chunks_for(8192, 20e6, 15.0), 36);
        assert!(batch_fft_chunks_for(8192, 20e6, 15.0) as f64 * 8192.0 / 20e6 <= 0.015);
        assert_eq!(batch_fft_chunks_for(8192, 20e6, 30.0), 73);
    }

    #[test]
    fn iq_plot_half_extent_tracks_changing_magnitudes() {
        let small = [Complex::new(0.25, -0.5), Complex::new(0.1, 0.2)];
        let large = [Complex::new(0.25, -0.5), Complex::new(2.0, 0.2)];

        let small_extent = iq_plot_half_extent(&small);
        let large_extent = iq_plot_half_extent(&large);

        assert!(large_extent > small_extent);
        // The margin covers the peak component of every sample.
        assert!(small_extent >= 0.5 * IQ_PLOT_MARGIN);
        assert!(large_extent >= 2.0 * IQ_PLOT_MARGIN);
        for sample in small.iter().chain(large.iter()) {
            let peak = sample.re.abs().max(sample.im.abs());
            assert!(peak <= large_extent);
        }
    }

    #[test]
    fn iq_plot_half_extent_is_safe_for_empty_zero_and_non_finite() {
        assert_eq!(iq_plot_half_extent(&[]), 1e-6);
        assert_eq!(iq_plot_half_extent(&[Complex::new(0.0, 0.0)]), 1e-6);

        // Non-finite samples are ignored rather than poisoning the bound.
        let non_finite = iq_plot_half_extent(&[
            Complex::new(f32::NAN, f32::INFINITY),
            Complex::new(0.5, 0.0),
        ]);
        assert!(non_finite.is_finite());
        assert!(non_finite >= 0.5 * IQ_PLOT_MARGIN);

        let all_non_finite = iq_plot_half_extent(&[Complex::new(f32::NEG_INFINITY, f32::NAN)]);
        assert!(all_non_finite.is_finite());
        assert!(all_non_finite > 0.0);
    }

    #[test]
    fn audio_plot_x_bound_covers_decimated_sample_indices() {
        // A chunk longer than the plot width decimates the drawn points but
        // keeps their original sample indices.
        let num_audio_samples = 960;
        let plot_width = 300.0;
        let audio_stride = (num_audio_samples as f32 / plot_width).ceil().max(1.0) as usize;
        assert!(audio_stride > 1);

        let audio_points: Vec<[f64; 2]> = (0..num_audio_samples)
            .step_by(audio_stride)
            .map(|i| [i as f64, 0.0])
            .collect();

        let x_max = audio_plot_x_max(num_audio_samples);
        assert!(
            audio_points.iter().all(|point| point[0] < x_max),
            "every plotted sample index must be inside the x range"
        );
        // The decimated point count would clip the tail of the waveform.
        assert!((audio_points.len() as f64) < audio_points.last().unwrap()[0]);

        // Empty audio still yields a non-degenerate range.
        assert_eq!(audio_plot_x_max(0), 1.0);
    }

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr fm chain test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    #[test]
    fn fm_chain_produces_finite_audio_and_iq() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM chain test");
            return;
        };

        let descriptor = ClipDescriptor {
            name: "Test".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        };
        let parameters = FmProcessorParameters {
            frequency: 100e6,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        };
        let group = crate::processor::new_processor_group();
        let mut clip = ClipProcessor::new(&device, &queue, group, 1, &descriptor, &parameters)
            .expect("clip processor");
        let (mut sender, receiver) = channel();
        let mut factory = IdFactory::default();

        let samples: Box<[Complex<f32>]> = (0..descriptor.chunk_size)
            .map(|index| {
                let phase =
                    std::f32::consts::TAU * 1_000.0 * index as f32 / descriptor.sample_rate as f32;
                Complex::new(0.5 * phase.cos(), 0.5 * phase.sin())
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let data = RawIqSamples::CF32(samples);

        for index in 0..3 {
            clip.process_chunk(index, &data);
        }
        clip.flush(&mut sender, &mut factory);

        let messages: Vec<_> = receiver.try_iter().collect();
        let mut pushed = 0;
        for message in &messages {
            assert!(
                !matches!(message, FmMessage::StartTransmission { .. })
                    || messages
                        .iter()
                        .any(|m| matches!(m, FmMessage::StartTransmission { .. })),
            );
            if let FmMessage::PushChunk {
                audio_data,
                iq_data,
                ..
            } = message
            {
                pushed += 1;
                assert!(!audio_data.is_empty(), "audio chunk should not be empty");
                assert!(!iq_data.is_empty(), "IQ chunk should not be empty");
                assert!(audio_data.iter().all(|sample| sample.is_finite()));
                assert!(
                    iq_data
                        .iter()
                        .all(|sample| sample.re.is_finite() && sample.im.is_finite())
                );
            }
        }
        assert!(pushed > 0, "the FM chain should push at least one chunk");
        assert!(
            messages
                .iter()
                .any(|message| matches!(message, FmMessage::StartTransmission { .. })),
            "squelch should open for the tone"
        );
    }

    /// Deterministic IQ with enough structure to exercise every stage.
    fn test_chunk(chunk_size: usize, seed: u32) -> RawIqSamples {
        let samples = (0..chunk_size)
            .map(|index| {
                let n = (index as u32).wrapping_mul(1_664_525).wrapping_add(seed);
                let noise = (n.rotate_left(9) as f32 / u32::MAX as f32 - 0.5) * 0.05;
                let phase = std::f32::consts::TAU * 2_000.0 * index as f32 / 2.4e6;
                Complex::new(0.4 * phase.cos() + noise, 0.4 * phase.sin() - noise)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        RawIqSamples::CF32(samples)
    }

    /// Flush the same input at 5, 15, and 30 ms cadences; the outputs must be
    /// identical because the cadence only groups queued submissions.
    fn run_with_cadence(
        chunks: &[RawIqSamples],
        cadence: usize,
    ) -> Vec<(Vec<Complex<f32>>, Vec<f32>)> {
        let Some((device, queue)) = gpu() else {
            return Vec::new();
        };
        let descriptor = ClipDescriptor {
            name: "Cadence".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        };
        let parameters = FmProcessorParameters {
            frequency: 100e6,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        };
        let group = crate::processor::new_processor_group();
        let mut clip = ClipProcessor::new(&device, &queue, group, 1, &descriptor, &parameters)
            .expect("clip processor");
        let (mut sender, receiver) = channel();
        let mut factory = IdFactory::default();

        for (index, chunk) in chunks.iter().enumerate() {
            clip.process_chunk(index as isize, chunk);
            if (index + 1) % cadence == 0 || index + 1 == chunks.len() {
                clip.flush(&mut sender, &mut factory);
            }
        }

        let mut output = Vec::new();
        for message in receiver.try_iter() {
            if let FmMessage::PushChunk {
                iq_data,
                audio_data,
                ..
            } = message
            {
                output.push((iq_data.to_vec(), audio_data.to_vec()));
            }
        }
        output
    }

    /// Drive one chain directly with an explicit batch target, enqueueing the
    /// whole input before a single flush so batching actually groups chunks.
    /// Returns the per-chunk results and the submission count.
    fn run_with_batch_target(
        chunks: &[RawIqSamples],
        target_ms: f64,
    ) -> Option<(Vec<(f32, Vec<Complex<f32>>, Vec<f32>)>, u64)> {
        let (device, queue) = gpu()?;
        let descriptor = ClipDescriptor {
            name: "Batch".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        };
        let parameters = FmProcessorParameters {
            frequency: 100e6,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        };
        let fft_size = ((descriptor.sample_rate / TARGET_BIN_SIZE).ceil() as usize)
            .next_power_of_two()
            .max(4);
        let batch_fft_chunks = batch_fft_chunks_for(fft_size, descriptor.sample_rate, target_ms);
        let mut chain =
            ClipChain::new(&device, &queue, fft_size, descriptor.sample_rate, target_ms);
        let channel = ChannelState::new(
            &device,
            &descriptor,
            &parameters,
            fft_size,
            batch_fft_chunks,
        )
        .expect("channel");
        let channel_id = chain.register(channel);
        for (index, chunk) in chunks.iter().enumerate() {
            let (bytes, format) = match chunk {
                RawIqSamples::CS8(samples) => (bytemuck::cast_slice(samples), SampleFormat::I8),
                RawIqSamples::CF32(samples) => (bytemuck::cast_slice(samples), SampleFormat::F32),
            };
            chain.enqueue_chunk(channel_id, index as isize, bytes, format);
        }
        chain.flush();
        let submissions = chain.submissions;
        let output = chain
            .take_results(channel_id)
            .into_iter()
            .map(|result| (result.energy, result.iq.into_vec(), result.audio.into_vec()))
            .collect();
        Some((output, submissions))
    }

    /// The batch target groups more frames per submission but must not change
    /// any DSP output. This exercises real grouping (one flush of six chunks),
    /// unlike the cadence test, which always submits queued chunks one at a
    /// time.
    #[test]
    fn fm_chain_output_is_invariant_to_batch_target() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping FM batch-target invariance test");
            return;
        }
        let chunks: Vec<_> = (0..6)
            .map(|index| test_chunk(12_000, 0x9e37_79b9u32.wrapping_mul(index as u32 + 1)))
            .collect();
        let (five_ms, five_submissions) = run_with_batch_target(&chunks, 5.0).unwrap();
        let (fifteen_ms, fifteen_submissions) = run_with_batch_target(&chunks, 15.0).unwrap();
        let (thirty_ms, thirty_submissions) = run_with_batch_target(&chunks, 30.0).unwrap();

        assert!(!five_ms.is_empty(), "expected output chunks");
        assert_eq!(five_ms.len(), fifteen_ms.len());
        assert_eq!(five_ms.len(), thirty_ms.len());
        for ((five, fifteen), thirty) in five_ms.iter().zip(&fifteen_ms).zip(&thirty_ms) {
            assert_eq!(five.0, fifteen.0, "energy differs at 15ms target");
            assert_eq!(five.0, thirty.0, "energy differs at 30ms target");
            assert_eq!(five.1, fifteen.1, "IQ differs at 15ms target");
            assert_eq!(five.1, thirty.1, "IQ differs at 30ms target");
            assert_eq!(five.2, fifteen.2, "audio differs at 15ms target");
            assert_eq!(five.2, thirty.2, "audio differs at 30ms target");
        }

        // 30 ms of 5 ms chunks fits one target-sized batch; smaller targets
        // need proportionally more submissions.
        assert_eq!(
            thirty_submissions, 1,
            "30ms target should coalesce six chunks"
        );
        assert!(
            five_submissions > fifteen_submissions,
            "5ms target ({five_submissions}) should submit more often than 15ms ({fifteen_submissions})"
        );
        assert!(
            fifteen_submissions > thirty_submissions,
            "15ms target ({fifteen_submissions}) should submit more often than 30ms ({thirty_submissions})"
        );
    }

    /// Narrow FM channel used by the sub-frame regression tests.
    const NARROW_BANDWIDTH: f64 = 150e3;
    /// The headless synthetic source's default chunk size.
    const SUB_FRAME_CHUNK: usize = 256;

    fn narrow_descriptor(name: &str, chunk_size: usize) -> ClipDescriptor {
        ClipDescriptor {
            name: name.into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn narrow_parameters() -> FmProcessorParameters {
        FmProcessorParameters {
            frequency: 100e6,
            bandwidth: NARROW_BANDWIDTH,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        }
    }

    fn continuous_tone(len: usize) -> Vec<Complex<f32>> {
        (0..len)
            .map(|index| {
                let phase = std::f32::consts::TAU * 2_000.0 * index as f32 / 2.4e6;
                Complex::new(0.4 * phase.cos(), 0.4 * phase.sin())
            })
            .collect()
    }

    fn collect_push_chunks(messages: &[FmMessage]) -> (Vec<Complex<f32>>, Vec<f32>) {
        let mut iq = Vec::new();
        let mut audio = Vec::new();
        for message in messages {
            if let FmMessage::PushChunk {
                iq_data,
                audio_data,
                ..
            } = message
            {
                iq.extend_from_slice(iq_data);
                audio.extend_from_slice(audio_data);
            }
        }
        (iq, audio)
    }

    /// A 150 kHz channel at 2.4 MSPS synthesizes 72 samples per FFT chunk, so
    /// sub-frame document chunks produce no ISTFT output row for many calls.
    /// The concatenated IQ and audio must match processing the same stream in
    /// one submission; dropping the zero-row encoders corrupts that state.
    #[test]
    fn fm_chain_matches_single_submission_across_zero_row_istft() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM zero-row ISTFT test");
            return;
        };
        let document_chunks = 128;
        let total = document_chunks * SUB_FRAME_CHUNK;
        let stream = continuous_tone(total);

        let descriptor = narrow_descriptor("Sub-frame", SUB_FRAME_CHUNK);
        let group = crate::processor::new_processor_group();
        let mut clip =
            ClipProcessor::new(&device, &queue, group, 1, &descriptor, &narrow_parameters())
                .expect("clip processor");
        let (mut sender, receiver) = channel();
        let mut factory = IdFactory::default();
        let submissions_before = fm_perf::snapshot().counter(Counter::Submissions);
        for (index, samples) in stream.chunks(SUB_FRAME_CHUNK).enumerate() {
            let data = RawIqSamples::CF32(samples.to_vec().into_boxed_slice());
            clip.process_chunk(index as isize, &data);
            clip.flush(&mut sender, &mut factory);
        }
        let submissions = fm_perf::snapshot().counter(Counter::Submissions) - submissions_before;
        let expected_frames = (total / 1024) as u64;
        assert!(
            submissions >= expected_frames,
            "every completed FFT frame must be submitted, saw {submissions} < {expected_frames}"
        );
        let messages: Vec<_> = receiver.try_iter().collect();
        let (sub_frame_iq, sub_frame_audio) = collect_push_chunks(&messages);

        let reference_descriptor = narrow_descriptor("Reference", total);
        let mut reference = ClipProcessor::new(
            &device,
            &queue,
            group,
            2,
            &reference_descriptor,
            &narrow_parameters(),
        )
        .expect("reference clip processor");
        let (mut ref_sender, ref_receiver) = channel();
        let mut ref_factory = IdFactory::default();
        reference.process_chunk(0, &RawIqSamples::CF32(stream.into_boxed_slice()));
        reference.flush(&mut ref_sender, &mut ref_factory);
        let reference_messages: Vec<_> = ref_receiver.try_iter().collect();
        let (reference_iq, reference_audio) = collect_push_chunks(&reference_messages);

        assert!(!reference_iq.is_empty(), "reference should emit IQ");
        assert_eq!(
            sub_frame_iq.len(),
            reference_iq.len(),
            "IQ sample count differs"
        );
        assert_eq!(
            sub_frame_audio.len(),
            reference_audio.len(),
            "audio sample count differs"
        );
        assert_eq!(
            sub_frame_iq, reference_iq,
            "IQ differs after zero-row ISTFT submissions"
        );
        assert_eq!(
            sub_frame_audio, reference_audio,
            "audio differs after zero-row ISTFT submissions"
        );
    }

    /// Sub-frame chunks must not end an open transmission just because they
    /// carry no complete FFT frame.
    #[test]
    fn fm_chain_keeps_transmission_open_across_sub_frame_chunks() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM sub-frame squelch test");
            return;
        };
        let document_chunks = 128;
        let total = document_chunks * SUB_FRAME_CHUNK;
        let stream = continuous_tone(total);

        let descriptor = narrow_descriptor("Sub-frame squelch", SUB_FRAME_CHUNK);
        let group = crate::processor::new_processor_group();
        let mut clip =
            ClipProcessor::new(&device, &queue, group, 1, &descriptor, &narrow_parameters())
                .expect("clip processor");
        let (mut sender, receiver) = channel();
        let mut factory = IdFactory::default();
        for (index, samples) in stream.chunks(SUB_FRAME_CHUNK).enumerate() {
            let data = RawIqSamples::CF32(samples.to_vec().into_boxed_slice());
            clip.process_chunk(index as isize, &data);
            clip.flush(&mut sender, &mut factory);
        }

        let messages: Vec<_> = receiver.try_iter().collect();
        let starts = messages
            .iter()
            .filter(|message| matches!(message, FmMessage::StartTransmission { .. }))
            .count();
        let ends = messages
            .iter()
            .filter(|message| matches!(message, FmMessage::EndTransmission(_)))
            .count();
        let pushes = messages
            .iter()
            .filter(|message| matches!(message, FmMessage::PushChunk { .. }))
            .count();
        assert_eq!(starts, 1, "the tone should open exactly one transmission");
        assert_eq!(
            ends, 0,
            "sub-frame chunks must not close the active transmission"
        );
        assert!(
            pushes > 0,
            "the transmission should accumulate pushed chunks"
        );
    }

    #[test]
    fn fm_chain_output_is_invariant_to_flush_cadence() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping FM cadence invariance test");
            return;
        }
        let chunks: Vec<_> = (0..6)
            .map(|index| test_chunk(12_000, 0x9e37_79b9u32.wrapping_mul(index as u32 + 1)))
            .collect();
        let every_5ms = run_with_cadence(&chunks, 1);
        let every_15ms = run_with_cadence(&chunks, 3);
        let every_30ms = run_with_cadence(&chunks, 6);

        assert!(!every_5ms.is_empty(), "expected output chunks");
        assert_eq!(every_5ms.len(), every_15ms.len());
        assert_eq!(every_5ms.len(), every_30ms.len());
        for (five_ms, fifteen_ms, thirty_ms) in every_5ms
            .iter()
            .zip(every_15ms.iter())
            .zip(every_30ms.iter())
            .map(|((five, fifteen), thirty)| (five, fifteen, thirty))
        {
            let (iq_5, audio_5) = five_ms;
            let (iq_15, audio_15) = fifteen_ms;
            let (iq_30, audio_30) = thirty_ms;
            assert_eq!(iq_5.len(), iq_15.len());
            assert_eq!(iq_5.len(), iq_30.len());
            assert_eq!(audio_5.len(), audio_15.len());
            assert_eq!(audio_5.len(), audio_30.len());
            assert_eq!(iq_5, iq_15, "IQ differs at 15ms cadence");
            assert_eq!(iq_5, iq_30, "IQ differs at 30ms cadence");
            assert_eq!(audio_5, audio_15, "audio differs at 15ms cadence");
            assert_eq!(audio_5, audio_30, "audio differs at 30ms cadence");
        }
    }

    /// Complex tone at `frequency` Hz in a 2.4 MSPS baseband stream.
    fn tone_at(len: usize, frequency: f64) -> Vec<Complex<f32>> {
        (0..len)
            .map(|index| {
                let phase = std::f64::consts::TAU * frequency * index as f64 / 2.4e6;
                Complex::new(0.4 * phase.cos() as f32, 0.4 * phase.sin() as f32)
            })
            .collect()
    }

    /// `skip` drops the stream's startup transient: the STFT begins with an
    /// implicit silence prefix, so its first frame is only partly filled and
    /// spreads energy into bins that the reference edge would normally leave
    /// empty. Steady state is what the zero-padding contract governs.
    fn assert_iq_close(
        actual: &[Complex<f32>],
        expected: &[Complex<f32>],
        skip: usize,
        label: &str,
    ) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: sample count differs"
        );
        assert!(expected.len() > skip, "{label}: reference is too short");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate().skip(skip) {
            let tolerance = 1e-2 * expected.norm().max(1.0);
            assert!(
                (actual - expected).norm() <= tolerance,
                "{label}: sample {index} differs ({actual} vs {expected})"
            );
        }
    }

    fn assert_audio_close(actual: &[f32], expected: &[f32], skip: usize, label: &str) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: sample count differs"
        );
        assert!(expected.len() > skip, "{label}: reference is too short");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate().skip(skip) {
            let tolerance = 1e-2 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "{label}: sample {index} differs ({actual} vs {expected})"
            );
        }
    }

    /// A target entirely outside the clip band constructs, runs, and emits
    /// nothing. Its output rate follows the full target band, not the (empty)
    /// available subset.
    #[test]
    fn clip_processor_zero_pads_fully_out_of_range_targets() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM out-of-range test");
            return;
        };
        let descriptor = multi_descriptor();
        // 200 kHz at 2.4 MSPS: 86 signal bins plus 5-bin margins each side.
        let synthesis_len = 86 + 2 * 5;
        let expected_rate = descriptor.sample_rate * synthesis_len as f64 / 1024.0;

        for target in [80e6, 120e6] {
            let parameters = fm_parameters(target);
            let group = crate::processor::new_processor_group();
            let (sender, receiver) = channel();
            let mut processor = FmProcessor::new(&parameters, sender, &device, &queue, group);
            processor.start_clip(1, &descriptor);
            let clip = processor
                .clips
                .get(&1)
                .unwrap_or_else(|| panic!("out-of-range target {target} must create a processor"));
            assert!(
                (clip.output_sample_rate - expected_rate).abs() < 1e-9,
                "target {target} must keep the full target-band output rate"
            );

            let chunks = [
                test_chunk(descriptor.chunk_size, 1),
                test_chunk(descriptor.chunk_size, 2),
            ];
            for (index, chunk) in chunks.iter().enumerate() {
                processor.process_chunk(1, index as isize, chunk);
            }
            processor.flush();
            let messages: Vec<_> = receiver.try_iter().collect();
            assert!(
                !messages.iter().any(|message| matches!(
                    message,
                    FmMessage::StartTransmission { .. } | FmMessage::PushChunk { .. }
                )),
                "fully out-of-range target {target} must stay silent"
            );
        }
    }

    /// A partially overlapping target must match a reference clip in which the
    /// same absolute signal and target band are fully inside the clip, so the
    /// missing bins are real zeros. The reference clip is shifted by whole FFT
    /// bins; an integer-bin tone shifts with it, making the two spectra equal.
    #[test]
    fn partial_out_of_range_target_matches_shifted_reference() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM partial-overlap test");
            return;
        };
        let sample_rate = 2.4e6;
        let bin = sample_rate / 1024.0;
        let shift_bins = 100.0;
        // High side: target center +500 bins, right edge +543 > Nyquist.
        // Low side: target center -490 bins, left edge -533 < -Nyquist.
        for (target_bins, tone_bins) in [(500.0, 480.0), (-490.0, -480.0)] {
            let descriptor = multi_descriptor();
            let parameters = FmProcessorParameters {
                frequency: descriptor.frequency + target_bins * bin,
                bandwidth: 200e3,
                squelch_db: -200.0,
                squelch_hysteresis_db: 0.0,
            };
            let shift = if target_bins > 0.0 {
                shift_bins
            } else {
                -shift_bins
            };
            let mut reference_descriptor = descriptor.clone();
            reference_descriptor.frequency = descriptor.frequency + shift * bin;

            let total = 4 * descriptor.chunk_size;
            let chunks = |baseband: f64| {
                tone_at(total, baseband)
                    .chunks(descriptor.chunk_size)
                    .map(|samples| RawIqSamples::CF32(samples.to_vec().into_boxed_slice()))
                    .collect::<Vec<_>>()
            };
            let out_of_range_chunks = chunks(tone_bins * bin);
            let reference_chunks = chunks((tone_bins - shift) * bin);

            let (_, mut out_of_range) = run_composite(
                &device,
                &queue,
                crate::processor::new_processor_group(),
                &descriptor,
                std::slice::from_ref(&parameters),
                &out_of_range_chunks,
            );
            let (_, mut reference) = run_composite(
                &device,
                &queue,
                crate::processor::new_processor_group(),
                &reference_descriptor,
                std::slice::from_ref(&parameters),
                &reference_chunks,
            );
            let (out_iq, out_audio) = out_of_range.remove(0);
            let (reference_iq, reference_audio) = reference.remove(0);
            assert!(
                !reference_iq.is_empty(),
                "target {target_bins} bins: reference produced no IQ"
            );
            assert_iq_close(&out_iq, &reference_iq, 512, "partial-overlap IQ");
            assert_audio_close(&out_audio, &reference_audio, 512, "partial-overlap audio");
        }
    }

    /// A target wider than the clip zero-fills both sides while an in-band tone
    /// still reaches the demodulator.
    #[test]
    fn target_wider_than_clip_zero_fills_both_sides() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM wide-target test");
            return;
        };
        let descriptor = multi_descriptor();
        let parameters = FmProcessorParameters {
            frequency: descriptor.frequency,
            bandwidth: 3e6,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        };
        let group = crate::processor::new_processor_group();
        let (sender, receiver) = channel();
        let mut processor = FmProcessor::new(&parameters, sender, &device, &queue, group);
        processor.start_clip(1, &descriptor);
        assert!(
            processor.clips.contains_key(&1),
            "a target wider than the clip must create a processor"
        );
        let stream = tone_at(2 * descriptor.chunk_size, 2_000.0);
        for (index, samples) in stream.chunks(descriptor.chunk_size).enumerate() {
            let data = RawIqSamples::CF32(samples.to_vec().into_boxed_slice());
            processor.process_chunk(1, index as isize, &data);
        }
        processor.flush();
        let (iq, audio) = collect_output(&receiver);
        assert!(
            !iq.is_empty(),
            "an in-band tone must survive both-side zero padding"
        );
        assert!(
            iq.iter()
                .all(|sample| sample.re.is_finite() && sample.im.is_finite())
        );
        assert!(audio.iter().all(|sample| sample.is_finite()));
    }

    /// Band edges, one available bin, and a small FFT must all construct and
    /// run without panicking.
    #[test]
    fn out_of_range_edge_cases_construct_and_run() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM out-of-range edge-case test");
            return;
        };
        let descriptor = multi_descriptor();
        let bin = descriptor.sample_rate / 1024.0;
        // 200 kHz is 86 bins wide (43 each side of center).
        let targets = [
            descriptor.frequency - 43.0 * bin, // right edge exactly at -Nyquist
            descriptor.frequency + 555.0 * bin, // left edge exactly at +Nyquist
            descriptor.frequency - 42.0 * bin, // one available bin, low edge
            descriptor.frequency + 554.0 * bin, // one available bin, high edge
        ];
        for frequency in targets {
            let parameters = FmProcessorParameters {
                frequency,
                bandwidth: 200e3,
                squelch_db: -200.0,
                squelch_hysteresis_db: 0.0,
            };
            let group = crate::processor::new_processor_group();
            let (sender, receiver) = channel();
            let mut processor = FmProcessor::new(&parameters, sender, &device, &queue, group);
            processor.start_clip(1, &descriptor);
            assert!(
                processor.clips.contains_key(&1),
                "edge target at {frequency} Hz must create a processor"
            );
            processor.process_chunk(1, 0, &test_chunk(descriptor.chunk_size, 3));
            processor.flush();
            let _ = receiver.try_iter().count();
        }

        // 2 kSPS gives a 4-bin FFT. A target entirely above it still works.
        let small = ClipDescriptor {
            name: "Small FFT".into(),
            frequency: 100e6,
            sample_rate: 2_000.0,
            reference_time: 0.0,
            chunk_size: 256,
            fft_size: 4,
            averaging_count: 1,
        };
        let parameters = FmProcessorParameters {
            frequency: 100e6 + 1_500.0,
            bandwidth: 400.0,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        };
        let group = crate::processor::new_processor_group();
        let (sender, _receiver) = channel();
        let mut processor = FmProcessor::new(&parameters, sender, &device, &queue, group);
        processor.start_clip(1, &small);
        assert!(
            processor.clips.contains_key(&1),
            "a target above a small-FFT clip must create a processor"
        );
        let silence = RawIqSamples::CF32(vec![Complex::new(0.0, 0.0); 256].into_boxed_slice());
        processor.process_chunk(1, 0, &silence);
        processor.flush();
    }
    // -----------------------------------------------------------------
    // Shared clip STFT and composite submission (tickets 0023, 0033)
    // -----------------------------------------------------------------

    fn fm_parameters(frequency: f64) -> FmProcessorParameters {
        FmProcessorParameters {
            frequency,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
        }
    }

    fn multi_descriptor() -> ClipDescriptor {
        ClipDescriptor {
            name: "Composite".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn collect_output(receiver: &Receiver<FmMessage>) -> (Vec<Complex<f32>>, Vec<f32>) {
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

    /// Run `parameters` as independent processors sharing one clip chain,
    /// feeding every chunk to every processor and flushing once at the end,
    /// exactly as the analysis worker does on a caught-up pass.
    fn run_composite(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
        descriptor: &ClipDescriptor,
        parameters: &[FmProcessorParameters],
        chunks: &[RawIqSamples],
    ) -> (Vec<Box<FmProcessor>>, Vec<(Vec<Complex<f32>>, Vec<f32>)>) {
        let mut processors = Vec::new();
        let mut receivers = Vec::new();
        for parameters in parameters {
            let (sender, receiver) = channel();
            let mut processor = FmProcessor::new(parameters, sender, device, queue, group);
            processor.start_clip(1, descriptor);
            receivers.push(receiver);
            processors.push(Box::new(processor));
        }
        for (index, chunk) in chunks.iter().enumerate() {
            for processor in &mut processors {
                processor.process_chunk(1, index as isize, chunk);
            }
        }
        for processor in &mut processors {
            processor.flush();
        }
        let outputs = receivers.iter().map(collect_output).collect();
        (processors, outputs)
    }

    /// The shared front end must run once per chunk and every channel must be
    /// submitted together, independent of the number of processors.
    #[test]
    fn fm_composite_chain_uses_one_stft_pass_and_one_submit_per_chunk() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM composite submit test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..3).map(|index| test_chunk(12_000, index + 1)).collect();
        let frequencies = [
            98.9e6, 99.3e6, 99.7e6, 100.1e6, 100.5e6, 100.9e6, 101.1e6, 98.85e6,
        ];

        // Three 12k-sample chunks at 2.4 MSPS span at most four 8192-point
        // frames, so even the smallest target cannot produce more than four
        // submissions. More would mean a submit per processor.
        let max_submissions = 4;
        for count in 1..=8 {
            let parameters: Vec<_> = frequencies[..count]
                .iter()
                .map(|frequency| fm_parameters(*frequency))
                .collect();
            let group = crate::processor::new_processor_group();
            let (processors, _) =
                run_composite(&device, &queue, group, &descriptor, &parameters, &chunks);

            // Every registered channel lives in the same chain. A processor
            // whose target does not fit the clip band registers no channel.
            let mut registered = processors
                .iter()
                .filter_map(|processor| processor.clips.get(&1));
            let chain = registered
                .next()
                .expect("at least one processor should register a channel")
                .chain
                .clone();
            assert!(
                registered.all(|processor| Arc::ptr_eq(&processor.chain, &chain)),
                "processors on one clip must share one chain"
            );
            let (submissions, stft_passes) = {
                let chain = chain.lock().unwrap();
                (chain.submissions, chain.stft_passes)
            };
            // One 12k-sample chunk at 2.4 MSPS completes 1-2 8192-point
            // frames, so the shared front end runs at most four passes total.
            // A pass per processor would be far more.
            assert!(
                stft_passes >= chunks.len() as u64 && stft_passes <= max_submissions,
                "shared STFT must not run per processor: {stft_passes} passes for {count} \
                 processors"
            );
            // Batching may group the queued chunks into fewer submissions, but
            // the count must not scale with the processor count.
            assert!(
                submissions >= 1 && submissions <= max_submissions,
                "expected one submission per batch (not per processor), got {submissions} \
                 for {count} processors"
            );
        }
    }

    /// A composite chain must produce the same IQ and audio as processing each
    /// processor alone.
    #[test]
    fn fm_composite_output_matches_independent_processors() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM composite output test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..4)
            .map(|index| test_chunk(12_000, index * 7 + 3))
            .collect();
        let parameters: Vec<_> = [99.1e6, 99.5e6, 100.0e6, 100.5e6, 100.9e6]
            .iter()
            .map(|frequency| fm_parameters(*frequency))
            .collect();

        let group = crate::processor::new_processor_group();
        let (_, composite) =
            run_composite(&device, &queue, group, &descriptor, &parameters, &chunks);

        for (index, parameters) in parameters.iter().enumerate() {
            let solo_group = crate::processor::new_processor_group();
            let (_, solo) = run_composite(
                &device,
                &queue,
                solo_group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            let (composite_iq, composite_audio) = &composite[index];
            let (solo_iq, solo_audio) = &solo[0];
            assert!(!solo_iq.is_empty(), "solo processor {index} produced no IQ");
            assert_eq!(
                composite_iq, solo_iq,
                "processor {index} IQ differs in the composite chain"
            );
            assert_eq!(
                composite_audio, solo_audio,
                "processor {index} audio differs in the composite chain"
            );
        }
    }

    /// Adding a processor after the clip has advanced starts a catch-up
    /// replay from the first chunk. The replay rebuilds the shared STFT state
    /// to the live frontier, and the late processor's output must match
    /// processing the whole stream alone.
    #[test]
    fn fm_late_processor_replays_shared_chain_and_matches_solo() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM late-join replay test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..4)
            .map(|index| test_chunk(12_000, index * 11 + 5))
            .collect();
        let late_parameters = fm_parameters(100.0e6);

        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&fm_parameters(99.4e6), a_sender, &device, &queue, group);
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&fm_parameters(100.6e6), b_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(3).enumerate() {
            a.process_chunk(1, index as isize, chunk);
            b.process_chunk(1, index as isize, chunk);
        }
        a.flush();
        b.flush();

        // The late processor joins and replays chunks 0..2 before live chunk 3.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&late_parameters, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(3).enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }
        c.flush();
        for processor in [&mut a, &mut b, &mut c] {
            processor.process_chunk(1, 3, &chunks[3]);
        }
        a.flush();
        b.flush();
        c.flush();

        let late = collect_output(&c_receiver);
        let existing_a = collect_output(&a_receiver);
        let existing_b = collect_output(&b_receiver);
        assert!(!late.0.is_empty(), "late processor produced no IQ");

        // Process the same stream alone for the late processor's parameters.
        let solo_group = crate::processor::new_processor_group();
        let (solo_sender, solo_receiver) = channel();
        let mut solo = FmProcessor::new(&late_parameters, solo_sender, &device, &queue, solo_group);
        solo.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            solo.process_chunk(1, index as isize, chunk);
        }
        solo.flush();
        let solo_output = collect_output(&solo_receiver);

        assert_eq!(late.0, solo_output.0, "late-join replay changed IQ");
        assert_eq!(late.1, solo_output.1, "late-join replay changed audio");
        assert!(!existing_a.0.is_empty() && !existing_b.0.is_empty());
    }

    /// Ticket 0099: a processor joining while peers still have live chunks
    /// queued but unflushed must not discard them. The replay flushes that
    /// live work before it resets the shared front end, so every channel
    /// covers the whole clip exactly as a solo run does and the joining
    /// channel's post-frontier chunks stay live.
    #[test]
    fn fm_late_join_with_queued_peer_chunks_keeps_every_chunk() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM late-join queued-chunk test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..9)
            .map(|index| test_chunk(12_000, index * 17 + 3))
            .collect();
        let early_parameters = fm_parameters(99.4e6);
        let late_parameters = fm_parameters(100.6e6);
        let last = chunks.len() - 1;

        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&early_parameters, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        // Flush one chunk so the chain has advanced and the late join starts
        // a replay.
        a.process_chunk(1, 0, &chunks[0]);
        a.flush();
        // Queue the rest but the final chunk without flushing: abandoning a
        // pass on an epoch change leaves its chunks live but unflushed.
        for (index, chunk) in chunks.iter().enumerate().skip(1).take(last - 1) {
            a.process_chunk(1, index as isize, chunk);
        }

        // The late processor joins and replays the queued chunks.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&late_parameters, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(last) {
            b.process_chunk(1, index as isize, chunk);
        }
        // The final chunk is past the replay frontier: both channels must
        // join it as live participants.
        a.process_chunk(1, last as isize, &chunks[last]);
        b.process_chunk(1, last as isize, &chunks[last]);
        a.flush();
        b.flush();

        let a_output = collect_output(&a_receiver);
        let b_output = collect_output(&b_receiver);
        assert!(!a_output.0.is_empty(), "early processor produced no IQ");
        assert!(!b_output.0.is_empty(), "late processor produced no IQ");

        // Reference runs cover the whole clip with one processor each.
        let solo_group = crate::processor::new_processor_group();
        let (_, solo_a) = run_composite(
            &device,
            &queue,
            solo_group,
            &descriptor,
            std::slice::from_ref(&early_parameters),
            &chunks,
        );
        let solo_group = crate::processor::new_processor_group();
        let (_, solo_b) = run_composite(
            &device,
            &queue,
            solo_group,
            &descriptor,
            std::slice::from_ref(&late_parameters),
            &chunks,
        );

        assert_eq!(a_output.0, solo_a[0].0, "late join dropped early IQ");
        assert_eq!(a_output.1, solo_a[0].1, "late join dropped early audio");
        assert_eq!(b_output.0, solo_b[0].0, "replay IQ differs from solo");
        assert_eq!(b_output.1, solo_b[0].1, "replay audio differs from solo");

        let chain = a.clips[&1].chain.lock().unwrap();
        assert_eq!(
            chain.chunks_received_after_flush, 0,
            "late join offered chunks after the live frontier had passed them"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some(chunks.len() as isize),
            "replay left the chunk index behind the live frontier"
        );
    }

    /// Ticket 0103: a second processor that joins while another channel's
    /// replay is still in progress must be serialized into the same session.
    /// Its frames must join the pending replay entries as a participant rather
    /// than being appended again after them, so every channel matches its solo
    /// run with no duplicated or dropped frame.
    #[test]
    fn fm_concurrent_late_joins_serialize_replay_and_match_solo() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM concurrent late-join test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..4)
            .map(|index| test_chunk(12_000, index * 23 + 7))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        // A advances the chain through the first three chunks.
        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(3).enumerate() {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();

        // B joins and starts replaying 0..1 but has not finished the replay
        // (the live frontier is chunk 3) when C joins.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        b.process_chunk(1, 0, &chunks[0]);
        b.process_chunk(1, 1, &chunks[1]);

        // C is admitted into B's in-progress replay session and replays the
        // whole advanced span. Its frames must join B's queued entries.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(3).enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }
        // B finishes its replay after C has queued the same frames.
        b.process_chunk(1, 2, &chunks[2]);

        // The live chunk past the frontier is joined by all three channels.
        for processor in [&mut a, &mut b, &mut c] {
            processor.process_chunk(1, 3, &chunks[3]);
        }
        for processor in [&mut a, &mut b, &mut c] {
            processor.flush();
        }

        let a_output = collect_output(&a_receiver);
        let b_output = collect_output(&b_receiver);
        let c_output = collect_output(&c_receiver);
        assert!(!a_output.0.is_empty(), "early processor produced no IQ");
        assert!(
            !b_output.0.is_empty(),
            "first late processor produced no IQ"
        );
        assert!(
            !c_output.0.is_empty(),
            "second late processor produced no IQ"
        );

        // Reference runs cover the whole clip with one processor each.
        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        let solo_a = solo(&parameters_a);
        let solo_b = solo(&parameters_b);
        let solo_c = solo(&parameters_c);

        assert_eq!(a_output.0, solo_a.0, "concurrent join changed A IQ");
        assert_eq!(a_output.1, solo_a.1, "concurrent join changed A audio");
        assert_eq!(b_output.0, solo_b.0, "concurrent join changed B IQ");
        assert_eq!(b_output.1, solo_b.1, "concurrent join changed B audio");
        assert_eq!(c_output.0, solo_c.0, "concurrent join changed C IQ");
        assert_eq!(c_output.1, solo_c.1, "concurrent join changed C audio");

        let chain = a.clips[&1].chain.lock().unwrap();
        assert_eq!(
            chain.chunks_received_after_flush, 0,
            "a concurrent joiner offered a chunk after the frontier passed it"
        );
        assert!(chain.replaying.is_empty(), "replay sessions did not finish");
        assert!(
            chain.replay_target.is_none(),
            "replay target leaked after the sessions finished"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some(chunks.len() as isize),
            "concurrent joins left the chunk index behind the live frontier"
        );
    }

    /// Ticket 0124: a channel that joins after another channel's replay has
    /// already been flushed mid-session must still replay the whole clip. The
    /// clip spans more than the production flush interval (64 chunk events),
    /// so the active replay is flushed part way through before the second
    /// joiner arrives. Its span must be buffered and serialized once the
    /// active session is quiescent, not dropped.
    #[test]
    fn fm_late_join_after_mid_replay_flush_matches_solo() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM late-join-after-flush test");
            return;
        };
        let descriptor = multi_descriptor();
        // One more chunk than the production flush cadence, plus a chunk past
        // the replay frontier so the active session can complete.
        const CHUNKS: usize = 66;
        let chunks: Vec<_> = (0..CHUNKS)
            .map(|index| test_chunk(12_000, index as u32 * 31 + 5))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        // A advances through one full flush interval, then queues chunk 64.
        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(64) {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();
        a.process_chunk(1, 64, &chunks[64]);

        // B joins and replays from the clip start. Its first enqueue flushes
        // A's queued chunk 64, making the replay target chunk 65.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(41) {
            b.process_chunk(1, index as isize, chunk);
        }
        // Production-cadence mid-replay flush: replay_processed now covers
        // chunks 0..40.
        b.flush();

        // C joins after that flushed span and re-feeds the clip from the
        // start. Every chunk is behind replay_processed, so it must be
        // buffered rather than dropped.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }

        // B finishes its replay and both live channels reach chunk 65, which
        // lets the buffered serialized session for C run.
        for (index, chunk) in chunks.iter().enumerate().skip(41).take(24) {
            b.process_chunk(1, index as isize, chunk);
        }
        a.process_chunk(1, 65, &chunks[65]);
        b.process_chunk(1, 65, &chunks[65]);
        a.flush();
        b.flush();
        c.flush();

        let a_output = collect_output(&a_receiver);
        let b_output = collect_output(&b_receiver);
        let c_output = collect_output(&c_receiver);
        assert!(!a_output.0.is_empty(), "early processor produced no IQ");
        assert!(
            !b_output.0.is_empty(),
            "first late processor produced no IQ"
        );
        assert!(
            !c_output.0.is_empty(),
            "joiner after the flushed span produced no IQ"
        );

        // Reference runs cover the whole clip with one processor each.
        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        let solo_a = solo(&parameters_a);
        let solo_b = solo(&parameters_b);
        let solo_c = solo(&parameters_c);

        assert_eq!(a_output.0, solo_a.0, "mid-replay flush changed A IQ");
        assert_eq!(a_output.1, solo_a.1, "mid-replay flush changed A audio");
        assert_eq!(b_output.0, solo_b.0, "mid-replay flush changed B IQ");
        assert_eq!(b_output.1, solo_b.1, "mid-replay flush changed B audio");
        assert_eq!(c_output.0, solo_c.0, "late join after flush dropped C IQ");
        assert_eq!(
            c_output.1, solo_c.1,
            "late join after flush dropped C audio"
        );

        let chain = a.clips[&1].chain.lock().unwrap();
        assert_eq!(
            chain.chunks_received_after_flush, 0,
            "a late joiner offered a chunk after the frontier passed it"
        );
        assert!(chain.replaying.is_empty(), "replay sessions did not finish");
        assert!(
            chain.deferred_replays.is_empty(),
            "deferred replay was never serialized"
        );
        assert!(
            chain.replay_target.is_none(),
            "replay target leaked after the sessions finished"
        );
        assert!(
            chain.replay_processed.is_none(),
            "replay progress leaked after the sessions finished"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some(CHUNKS as isize),
            "late join after a flush left the chunk index behind the frontier"
        );
    }

    /// Ticket 0128: an active but idle clip never delivers a chunk at the
    /// replay frontier. The active session must still complete once all of its
    /// retained span has been processed, so a later joiner's serialized replay
    /// starts without any new chunk arriving.
    #[test]
    fn fm_idle_active_clip_late_join_completes_without_new_chunk() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM idle-clip late-join test");
            return;
        };
        let descriptor = multi_descriptor();
        // Longer than the production flush cadence, with no chunk past the
        // frontier: the source is paused, so `chunks_processed` never advances.
        const CHUNKS: usize = 66;
        const MID: usize = 41;
        let chunks: Vec<_> = (0..CHUNKS)
            .map(|index| test_chunk(12_000, index as u32 * 37 + 9))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        // A processes the whole retained clip and goes idle.
        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();

        // B joins and replays part of the span, then flushes. Its target is the
        // whole live span, but no chunk past it exists.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(MID).enumerate() {
            b.process_chunk(1, index as isize, chunk);
        }
        b.flush();

        // C joins behind B's already-flushed span and is deferred.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }

        // B finishes its replay. No chunk at `CHUNKS` is ever enqueued.
        for (index, chunk) in chunks.iter().enumerate().skip(MID) {
            b.process_chunk(1, index as isize, chunk);
        }
        a.flush();
        b.flush();
        c.flush();

        let a_output = collect_output(&a_receiver);
        let b_output = collect_output(&b_receiver);
        let c_output = collect_output(&c_receiver);
        assert!(!a_output.0.is_empty(), "early processor produced no IQ");
        assert!(
            !b_output.0.is_empty(),
            "first late processor produced no IQ"
        );
        assert!(
            !c_output.0.is_empty(),
            "deferred joiner on an idle clip produced no IQ"
        );

        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        assert_eq!(
            a_output.0,
            solo(&parameters_a).0,
            "idle replay changed A IQ"
        );
        assert_eq!(
            b_output.0,
            solo(&parameters_b).0,
            "idle replay changed B IQ"
        );
        assert_eq!(
            b_output.1,
            solo(&parameters_b).1,
            "idle replay changed B audio"
        );
        assert_eq!(
            c_output.0,
            solo(&parameters_c).0,
            "deferred joiner on an idle clip differs from solo"
        );
        assert_eq!(
            c_output.1,
            solo(&parameters_c).1,
            "deferred joiner audio differs from solo"
        );

        let chain = a.clips[&1].chain.lock().unwrap();
        assert!(
            chain.replaying.is_empty(),
            "the idle replay session never completed"
        );
        assert!(
            chain.deferred_replays.is_empty(),
            "the deferred session was never serialized"
        );
        assert!(
            chain.session_raw.is_empty() && chain.deferred_span.is_empty(),
            "retained span was not released"
        );
        assert!(chain.deferred_live.is_empty(), "buffered live work leaked");
        assert!(
            chain.replay_target.is_none() && chain.replay_processed.is_none(),
            "replay session state leaked after the idle clip completed"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some(CHUNKS as isize),
            "no chunk past the frontier should have been consumed"
        );
    }

    /// Ticket 0130: the active owner of a replay may be removed before it has
    /// replayed the whole span. A deferred channel that already offered the
    /// tag missing chunks must still get them; otherwise the serialized rebuild
    /// skips input and corrupts the shared front end for every channel.
    #[test]
    fn fm_owner_removal_mid_replay_keeps_deferred_output() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM owner-removal replay test");
            return;
        };
        let descriptor = multi_descriptor();
        // The replay span is `0..CLIP`; the final chunk is fed live after the
        // deferred rebuild so A's post-replay output is checked too.
        const CLIP: usize = 8;
        const MID: usize = 3;
        let chunks: Vec<_> = (0..=CLIP)
            .map(|index| test_chunk(12_000, index as u32 * 43 + 11))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        // A processes and flushes the whole clip, then goes idle.
        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(CLIP) {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();

        // B replays only the first `MID` chunks and flushes.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(MID) {
            b.process_chunk(1, index as isize, chunk);
        }
        b.flush();

        // C joins behind B's flushed span and re-feeds the whole clip. The
        // chunks B has not retained yet are kept for C.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(CLIP) {
            c.process_chunk(1, index as isize, chunk);
        }

        // Remove the owner mid-replay. Nothing else will retain the gap.
        drop(b);
        drop(b_receiver);

        // The next flush serializes C's deferred replay and rebuilds the
        // shared front end through the end of the span. The live chunk past
        // the span then follows for A and the (now caught-up) C.
        a.flush();
        a.process_chunk(1, CLIP as isize, &chunks[CLIP]);
        c.process_chunk(1, CLIP as isize, &chunks[CLIP]);
        a.flush();
        c.flush();

        let a_output = collect_output(&a_receiver);
        let c_output = collect_output(&c_receiver);
        assert!(
            !a_output.0.is_empty(),
            "the surviving early processor produced no IQ"
        );
        assert!(
            !c_output.0.is_empty(),
            "the deferred processor produced no IQ after the owner was removed"
        );

        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        let solo_a = solo(&parameters_a);
        let solo_c = solo(&parameters_c);
        assert_eq!(
            a_output.0, solo_a.0,
            "owner removal changed the surviving channel's IQ"
        );
        assert_eq!(
            a_output.1, solo_a.1,
            "owner removal changed the surviving channel's audio"
        );
        assert_eq!(
            c_output.0, solo_c.0,
            "owner removal dropped chunks from the deferred channel's IQ"
        );
        assert_eq!(
            c_output.1, solo_c.1,
            "owner removal dropped chunks from the deferred channel's audio"
        );

        let chain = a.clips[&1].chain.lock().unwrap();
        assert_eq!(
            chain.missing_retained_chunks, 0,
            "the deferred rebuild skipped a chunk the owner never retained"
        );
        assert_eq!(
            chain.chunks_received_after_flush, 0,
            "a channel offered a chunk after the live frontier passed it"
        );
        assert!(
            chain.session_raw.is_empty()
                && chain.deferred_span.is_empty()
                && chain.deferred_live.is_empty(),
            "the replay span was not released after the deferred replay"
        );
        assert!(
            chain.replaying.is_empty()
                && chain.deferred_replays.is_empty()
                && chain.replay_target.is_none()
                && chain.replay_processed.is_none(),
            "replay session state leaked after the owner was removed"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some((CLIP + 1) as isize),
            "the live chunk past the replay span was not consumed"
        );
    }

    /// Ticket 0129: a replay span that ends in a sub-frame chunk still counts
    /// as delivered for idle completion. A chunk of 512 samples at 2.4 MSPS
    /// never completes the chain's 1024-sample FFT frame on its own, and such
    /// chunks produce no batch segment to advance the replay high-water mark.
    #[test]
    fn fm_idle_replay_completes_with_sub_frame_tail() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM sub-frame replay test");
            return;
        };
        let descriptor = ClipDescriptor {
            name: "Sub-frame".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 512,
            fft_size: 8192,
            averaging_count: 8,
        };
        // With 512-sample chunks and a 1024-sample chain FFT, odd chunks
        // complete a frame and even chunks after the first are sub-frame. The
        // odd chunk count leaves the span ending in a partial frame, so the
        // framed-batch high-water mark stops one short of the frontier.
        const CHUNKS: usize = 25;
        const MID: usize = 2;
        let chunks: Vec<_> = (0..CHUNKS)
            .map(|index| test_chunk(512, index as u32 * 47 + 13))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        // A processes the whole retained clip and goes idle.
        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();

        // B replays the first two chunks and flushes, then finishes the span.
        // Its final chunk is sub-frame, so no framed batch advances the mark
        // past CHUNKS - 2.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate().take(MID) {
            b.process_chunk(1, index as isize, chunk);
        }
        b.flush();
        for (index, chunk) in chunks.iter().enumerate().skip(MID) {
            b.process_chunk(1, index as isize, chunk);
        }

        // C joins behind B's flushed mark and is deferred.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }

        // No chunk past the frontier ever arrives. B's flush must still close
        // the idle session so C's serialized replay can run.
        a.flush();
        b.flush();
        c.flush();

        let a_output = collect_output(&a_receiver);
        let b_output = collect_output(&b_receiver);
        let c_output = collect_output(&c_receiver);
        assert!(!a_output.0.is_empty(), "early processor produced no IQ");
        assert!(
            !c_output.0.is_empty(),
            "deferred joiner on a sub-frame idle clip produced no IQ"
        );

        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        let solo_a = solo(&parameters_a);
        let solo_b = solo(&parameters_b);
        let solo_c = solo(&parameters_c);
        assert_eq!(a_output.0, solo_a.0, "sub-frame idle replay changed A IQ");
        assert_eq!(b_output.0, solo_b.0, "sub-frame replay changed B IQ");
        assert_eq!(b_output.1, solo_b.1, "sub-frame replay changed B audio");
        assert_eq!(
            c_output.0, solo_c.0,
            "deferred joiner on a sub-frame idle clip differs from solo"
        );
        assert_eq!(
            c_output.1, solo_c.1,
            "deferred joiner audio on a sub-frame idle clip differs from solo"
        );

        let chain = a.clips[&1].chain.lock().unwrap();
        assert!(
            chain.replaying.is_empty(),
            "the sub-frame idle replay session never completed"
        );
        assert!(
            chain.deferred_replays.is_empty(),
            "the deferred session was never serialized"
        );
        assert!(
            chain.session_raw.is_empty() && chain.deferred_span.is_empty(),
            "retained span was not released"
        );
        assert!(chain.deferred_live.is_empty(), "buffered live work leaked");
        assert!(
            chain.replay_target.is_none() && chain.replay_processed.is_none(),
            "replay session state leaked after the sub-frame clip completed"
        );
        assert_eq!(
            chain.next_chunk_index,
            Some(CHUNKS as isize),
            "no chunk past the frontier should have been consumed"
        );
    }

    /// Ticket 0127: a late join must retain one shared copy of the replay span,
    /// not one per deferred channel plus the whole-span enqueue. The retained
    /// bytes are instrumented and bounded to a single span plus the batch being
    /// assembled; the deferred replay is streamed, not materialized at once.
    #[test]
    fn fm_late_join_retains_one_span_and_streams_deferred_replay() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM replay-memory test");
            return;
        };
        let descriptor = multi_descriptor();
        const CHUNKS: usize = 96;
        // Only the last two chunks are unflushed by the active replayer, so the
        // measured peak is dominated by the deferred rebuild rather than by
        // input the test deliberately left queued.
        const MID: usize = CHUNKS - 2;
        const CHUNK_BYTES: usize = 12_000 * std::mem::size_of::<Complex<f32>>();
        let span_bytes = CHUNKS * CHUNK_BYTES;
        let chunks: Vec<_> = (0..CHUNKS)
            .map(|index| test_chunk(12_000, index as u32 * 41 + 3))
            .collect();
        let parameters_a = fm_parameters(99.4e6);
        let parameters_b = fm_parameters(100.0e6);
        let parameters_c = fm_parameters(100.6e6);

        let group = crate::processor::new_processor_group();
        let (a_sender, a_receiver) = channel();
        let mut a = FmProcessor::new(&parameters_a, a_sender, &device, &queue, group);
        a.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            a.process_chunk(1, index as isize, chunk);
        }
        a.flush();

        // B replays the span but flushes before the last two chunks, leaving a
        // flushed mark that forces C into a deferred serialized session.
        let (b_sender, b_receiver) = channel();
        let mut b = FmProcessor::new(&parameters_b, b_sender, &device, &queue, group);
        b.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().take(MID).enumerate() {
            b.process_chunk(1, index as isize, chunk);
        }
        b.flush();

        // C joins and replays the whole span; every chunk is behind B's
        // flushed mark, so C must not copy the span again.
        let (c_sender, c_receiver) = channel();
        let mut c = FmProcessor::new(&parameters_c, c_sender, &device, &queue, group);
        c.start_clip(1, &descriptor);
        for (index, chunk) in chunks.iter().enumerate() {
            c.process_chunk(1, index as isize, chunk);
        }
        {
            let chain = a.clips[&1].chain.lock().unwrap();
            // At most one copy of each span index: `session_raw` holds the
            // chunks the owner replayed, `deferred_span` the ones it has not
            // reached yet, and the two sets are disjoint. The remainder is
            // input queued but not yet submitted (less than one chunk).
            let bound = span_bytes + CHUNK_BYTES;
            assert!(
                chain.retained_replay_bytes() <= bound,
                "deferred joiner retained a second copy of the span: {} bytes \
                 for a {span_bytes}-byte clip (bound {bound})",
                chain.retained_replay_bytes()
            );
            assert_eq!(
                chain.deferred_live.len(),
                0,
                "the deferred span must not be buffered per channel"
            );
        }

        // B finishes the span and never enqueues a chunk past the frontier.
        for (index, chunk) in chunks.iter().enumerate().skip(MID) {
            b.process_chunk(1, index as isize, chunk);
        }
        {
            // Measure only the deferred rebuild: the active replay's queued
            // input above was a test artifact (production flushes every 64).
            let mut chain = a.clips[&1].chain.lock().unwrap();
            chain.session_retained_peak = 0;
        }
        a.flush();
        b.flush();
        c.flush();

        let b_output = collect_output(&b_receiver);
        let c_output = collect_output(&c_receiver);
        let _a_output = collect_output(&a_receiver);
        assert!(
            !c_output.0.is_empty(),
            "deferred joiner produced no IQ after streaming replay"
        );

        let solo = |parameters: &FmProcessorParameters| {
            let group = crate::processor::new_processor_group();
            let (_, output) = run_composite(
                &device,
                &queue,
                group,
                &descriptor,
                std::slice::from_ref(parameters),
                &chunks,
            );
            output.into_iter().next().unwrap()
        };
        let solo_b = solo(&parameters_b);
        let solo_c = solo(&parameters_c);
        assert_eq!(b_output.0, solo_b.0, "streamed replay changed B IQ");
        assert_eq!(b_output.1, solo_b.1, "streamed replay changed B audio");
        assert_eq!(c_output.0, solo_c.0, "streamed replay changed C IQ");
        assert_eq!(c_output.1, solo_c.1, "streamed replay changed C audio");

        let chain = a.clips[&1].chain.lock().unwrap();
        // One retained span plus at most the batch being assembled (a handful
        // of chunks); a second full copy would be roughly twice this.
        let bound = span_bytes + 8 * CHUNK_BYTES;
        assert!(
            chain.session_retained_peak <= bound,
            "deferred replay retained {} bytes; one span is {span_bytes} and \
             the bound is {bound}",
            chain.session_retained_peak
        );
        assert!(
            chain.session_raw.is_empty() && chain.deferred_span.is_empty(),
            "retained span was not released"
        );
        assert!(chain.deferred_live.is_empty(), "buffered live work leaked");
        assert!(
            chain.replaying.is_empty()
                && chain.deferred_replays.is_empty()
                && chain.replay_target.is_none()
                && chain.replay_processed.is_none(),
            "replay session state leaked after the deferred replay"
        );
    }

    /// A processor may queue several chunks before a slower peer queues the
    /// first one, as the benchmark and a long catch-up pass do. Every channel
    /// must still join every queued chunk, and the chunk still costs one
    /// submission.
    #[test]
    fn fm_composite_keeps_every_channel_when_processors_batch_per_processor() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM processor-outer batching test");
            return;
        };
        let descriptor = multi_descriptor();
        let chunks: Vec<_> = (0..3)
            .map(|index| test_chunk(12_000, index * 13 + 1))
            .collect();
        let parameters: Vec<_> = [99.1e6, 99.5e6, 100.0e6, 100.5e6, 100.9e6]
            .iter()
            .map(|frequency| fm_parameters(*frequency))
            .collect();
        let group = crate::processor::new_processor_group();

        let mut processors = Vec::new();
        let mut receivers = Vec::new();
        for parameters in &parameters {
            let (sender, receiver) = channel();
            let mut processor = FmProcessor::new(parameters, sender, &device, &queue, group);
            processor.start_clip(1, &descriptor);
            receivers.push(receiver);
            processors.push(Box::new(processor));
        }
        // Processor-outer order: each processor queues all chunks before the
        // next processor queues anything.
        for processor in &mut processors {
            for (index, chunk) in chunks.iter().enumerate() {
                processor.process_chunk(1, index as isize, chunk);
            }
        }
        for processor in &mut processors {
            processor.flush();
        }

        let outputs: Vec<_> = receivers.iter().map(collect_output).collect();
        let first_len = outputs[0].0.len();
        assert!(first_len > 0, "no output from the first channel");
        for (index, (iq, audio)) in outputs.iter().enumerate() {
            assert_eq!(
                iq.len(),
                first_len,
                "channel {index} lost chunks when processors batched"
            );
            assert!(!audio.is_empty(), "channel {index} produced no audio");
        }

        let chain = processors[0].clips[&1].chain.lock().unwrap();
        assert!(
            chain.submissions >= 1 && chain.submissions <= (chunks.len() * 2) as u64,
            "one submission per batch, got {}",
            chain.submissions
        );
        assert!(
            chain.stft_passes >= 1 && chain.stft_passes <= 4,
            "shared STFT must not run per processor, got {} passes",
            chain.stft_passes
        );
    }

    /// At narrow bandwidths one result chunk carries output completed over
    /// many document chunks. Its timeline duration must follow its samples,
    /// not the document chunk period.
    #[test]
    fn fm_transmission_timeline_uses_chunk_durations() {
        let sample_rate = 14_062.5;
        let mut transmission =
            FmTransmission::new(1, "Narrow".into(), 100.0, 14, 0.005, sample_rate);
        let start = 100.0 + 14.0 * 0.005;
        assert_eq!(transmission.start_time(), start);
        assert_eq!(transmission.end_time(), start);

        let first_duration = 1024.0 / sample_rate;
        transmission.push(
            vec![Complex::new(0.0, 0.0); 1024].into_boxed_slice(),
            vec![0.0f32; 3496].into(),
        );
        assert!((transmission.end_time() - (start + first_duration)).abs() < 1e-9);
        assert!(
            transmission.end_time() - transmission.start_time() > 0.07,
            "a narrowband result chunk spans many document chunk periods"
        );

        let second_duration = 512.0 / sample_rate;
        transmission.push(
            vec![Complex::new(0.0, 0.0); 512].into_boxed_slice(),
            vec![0.0f32; 1748].into(),
        );
        assert!(
            (transmission.end_time() - (start + first_duration + second_duration)).abs() < 1e-9
        );
        assert_eq!(transmission.chunk_at_time(start + 0.5 * first_duration), 14);
        assert_eq!(
            transmission.chunk_at_time(start + first_duration + 0.5 * second_duration),
            15
        );
        assert_eq!(transmission.chunk_start_time(14), start);
        assert!((transmission.chunk_start_time(15) - (start + first_duration)).abs() < 1e-9);
        assert_eq!(
            transmission.chunk_boundary_at_time(start + 0.5 * first_duration),
            15
        );
        assert_eq!(
            transmission.chunk_boundary_at_time(start + first_duration + 0.5 * second_duration),
            16
        );

        assert!(transmission.prune_old_data(start + 0.5 * first_duration));
        assert_eq!(transmission.chunks.start_index(), 14);
        assert!(transmission.prune_old_data(start + first_duration + 0.5 * second_duration));
        assert_eq!(transmission.chunks.start_index(), 15);
        assert!(!transmission.prune_old_data(200.0));
        assert!(transmission.chunks.is_empty());
    }
}
