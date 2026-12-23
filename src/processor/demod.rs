use std::{
    collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry},
    sync::{
        Arc, Mutex, OnceLock, Weak,
        mpsc::{Receiver, Sender},
    },
};

use crate::{
    AmDemodulator, FmDemodulator, Istft, RealGain, RealIstft, RealResampler, RealStft, RowPowerSum,
    Stft, TypedBufferSlice,
};
#[cfg(feature = "ui")]
use egui::{Align, Layout};
use num_complex::Complex;

use crate::{
    audio,
    batch::{IqFormat, fm_stft_fft_size},
    chunked_deque::ChunkedDeque,
    document::{ClipDescriptor, ClipId},
    fm_perf::{self, Counter, Field},
    id_factory::IdFactory,
    processor::{BatchInput, Processor, ProcessorHistory},
};
#[cfg(feature = "ui")]
use crate::{
    audio::{AudioBuffer, AudioOutput, FeedResult},
    processor::ProcessorUi,
    ui::{
        PlayState, StreamTransmissionResponse, TransmissionInspectorState, Viewport,
        stream_transmission_ui,
    },
    ui_glyphs,
};
use std::any::Any;

type TransmissionId = usize;

pub const CHANNEL_MARGIN: f64 = 0.05; // Add 5% of channel bandwidth as margin on each side
const AUDIO_CUTOFF_FREQ: f64 = 22e3;
/// Length of the baseband stream rows handed to the real STFT.
///
/// This only controls how the continuous baseband stream is repacked; it does
/// not change the channel's sample rate. It must be a power of two for
/// [`RealStft`].
const DEMOD_CHUNK: usize = 1024;

/// Default energy squelch threshold, in dB.
pub const DEFAULT_SQUELCH_DB: f64 = -100.0;
/// Default squelch hysteresis, in dB.
pub const DEFAULT_SQUELCH_HYSTERESIS_DB: f64 = 3.0;

use super::ProcessorKind as DemodKind;

/// Demodulator-specific configuration applied to each channel's baseband.
#[derive(Clone, Copy, Debug)]
pub enum DemodulatorSpec {
    /// FM phase discriminator with the given maximum frequency deviation in
    /// radians per sample.
    Fm { omega_max: f32 },
    /// AM complex-magnitude demodulator.
    Am,
}

/// Automatic gain control and DC removal settings for the audio gain stage.
#[derive(Clone, Copy, Debug)]
pub struct GainParameters {
    /// First-order time constant for gain increases, in samples.
    pub gain_up_time_constant: f32,
    /// First-order time constant for gain decreases, in samples.
    pub gain_down_time_constant: f32,
    /// First-order DC tracking time constant, in samples.
    pub dc_time_constant: f32,
    /// Target steady-state peak envelope, for example `0.8`.
    pub target_max_amplitude: f32,
}

/// Channel geometry, squelch, and demodulator configuration for one processor.
#[derive(Clone, Debug)]
pub struct DemodChannelParameters {
    pub frequency: f64,
    pub bandwidth: f64,
    pub squelch_db: f64,
    pub squelch_hysteresis_db: f64,
    pub demodulator: DemodulatorSpec,
    /// Post-resampling audio gain stage, when present.
    pub gain: Option<GainParameters>,
}

/// A complex STFT selected by the input sample format.
enum StftKind {
    I8(Stft<i8>),
    I16(Stft<i16>),
    F32(Stft<f32>),
}

impl StftKind {
    fn new(device: &wgpu::Device, chunk_size: usize, format: IqFormat) -> crate::Result<Self> {
        Ok(match format {
            IqFormat::Cs8 => StftKind::I8(Stft::<i8>::new(device, chunk_size)?),
            IqFormat::Cs16 { .. } => {
                StftKind::I16(Stft::<i16>::new(device, chunk_size, format.full_scale())?)
            }
            IqFormat::F32 => StftKind::F32(Stft::<f32>::new(device, chunk_size)?),
        })
    }

    fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            StftKind::I8(processor) => processor.scratch_size(chunks),
            StftKind::I16(processor) => processor.scratch_size(chunks),
            StftKind::F32(processor) => processor.scratch_size(chunks),
        }
    }

    fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            StftKind::I8(processor) => processor.reset_state(encoder),
            StftKind::I16(processor) => processor.reset_state(encoder),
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
    ) -> crate::Result<()> {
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
            StftKind::I16(processor) => processor.encode(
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

pub struct DemodProcessor {
    parameters: DemodChannelParameters,
    clips: BTreeMap<ClipId, ClipProcessor>,
    sender: Sender<DemodMessage>,
    transmission_id_factory: IdFactory,
    device: wgpu::Device,
    queue: wgpu::Queue,
    group: crate::processor::ProcessorGroup,
}

impl DemodProcessor {
    pub fn new(
        parameters: &DemodChannelParameters,
        sender: Sender<DemodMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> DemodProcessor {
        DemodProcessor {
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

impl Processor for DemodProcessor {
    fn reset(&mut self) {
        self.clips.clear();
        self.sender.send(DemodMessage::Reset).ok();
    }

    fn reset_clip(&mut self, clip_id: ClipId) {
        self.clips.remove(&clip_id);
        self.sender.send(DemodMessage::ResetClip(clip_id)).ok();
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
                        "failed to create GPU state for the demodulator processor on clip {clip_id}"
                    );
                }
            }
            Entry::Occupied(_) => {
                panic!("start_clip() called with a clip that already exists");
            }
        }
    }

    fn begin_batch(&mut self, clip_id: ClipId, batch: &BatchInput<'_>) {
        if let Some(processor) = self.clips.get_mut(&clip_id) {
            processor.begin_batch(batch);
        }
    }

    fn flush_clip(&mut self, clip_id: ClipId) {
        if let Some(processor) = self.clips.get_mut(&clip_id) {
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

/// Parsed per-channel output waiting to be delivered by that channel's
/// processor on its next flush.
struct ChannelResult {
    start_time: f64,
    energy: f32,
    iq: Box<[Complex<f32>]>,
    audio: Box<[f32]>,
}

impl ChannelResult {
    fn empty(start_time: f64) -> Self {
        Self {
            start_time,
            energy: 0.0,
            iq: Box::new([]),
            audio: Box::new([]),
        }
    }
}

/// Sizes and counts of one channel's contribution to a submitted chunk.
#[derive(Clone, Copy, Debug)]
struct ChannelEncoded {
    istft_rows: u64,
    iq_bytes: u64,
    power_bytes: u64,
    resampled_bytes: u64,
}

/// A channel's final-audio automatic gain and DC removal stage and its output
/// buffer.
struct GainStage {
    processor: RealGain,
    output: wgpu::Buffer,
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
    demodulator: Demodulator,
    /// Automatic gain and DC removal stage on the final audio output.
    gain: Option<GainStage>,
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

/// One channel's complex-magnitude or frequency discriminator stage.
enum Demodulator {
    Fm(FmDemodulator),
    Am(AmDemodulator),
}

impl Demodulator {
    fn encode(
        &mut self,
        device: &wgpu::Device,
        input: &wgpu::Buffer,
        input_bytes: u64,
        output: &wgpu::Buffer,
        output_bytes: u64,
        shape: [u64; 3],
        encoder: &mut wgpu::CommandEncoder,
    ) -> crate::Result<()> {
        let input = TypedBufferSlice::new(input.slice(0..input_bytes), shape)?;
        let output = TypedBufferSlice::new(output.slice(0..output_bytes), shape)?;
        match self {
            Demodulator::Fm(demod) => demod.encode(device, input, output, encoder),
            Demodulator::Am(demod) => demod.encode(device, input, output, encoder),
        }
    }
}

impl ChannelState {
    fn new(
        device: &wgpu::Device,
        descriptor: &ClipDescriptor,
        parameters: &DemodChannelParameters,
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
        let (demodulator, gain_processor) = match parameters.demodulator {
            DemodulatorSpec::Fm { omega_max } => (
                Demodulator::Fm(FmDemodulator::new(device, omega_e, omega_max).ok()?),
                None,
            ),
            DemodulatorSpec::Am => {
                let processor = match parameters.gain {
                    Some(gain) => Some(
                        RealGain::new(
                            device,
                            gain.gain_up_time_constant,
                            gain.gain_down_time_constant,
                            gain.dc_time_constant,
                            gain.target_max_amplitude,
                        )
                        .ok()?,
                    ),
                    None => None,
                };
                (Demodulator::Am(AmDemodulator::new(device).ok()?), processor)
            }
        };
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
            label: Some("Demod ISTFT output"),
            size: istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let demod_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod demodulated"),
            size: demod_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gain_output_buffer = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Demod audio gain output"),
                size: size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let gain = gain_processor.map(|processor| GainStage {
            processor,
            output: gain_output_buffer(resampler_output_size),
        });
        let real_stft_output = storage_buffer(device, "Demod audio STFT", real_stft_output_size);
        let real_istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod audio ISTFT"),
            size: real_istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let resampler_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod audio"),
            size: resampler_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let power_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod channel power"),
            size: power_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("Demod ISTFT scratch {index}")),
                size: istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let real_stft_scratch = storage_buffer(
            device,
            "Demod audio STFT scratch",
            real_stft_scratch_size.max(4),
        );
        let real_istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("Demod audio ISTFT scratch {index}")),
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
        let iq_staging = staging("Demod IQ readback", istft_output_size);
        let audio_staging = staging("Demod audio readback", resampler_output_size);
        let power_staging = staging("Demod power readback", power_output_size);

        Some(ChannelState {
            output_sample_rate,
            demod_chunk,
            audio_chunk,
            synthesis_len,
            allocated_fft_chunks: max_fft_chunks,
            istft,
            istft_scratch,
            demodulator,
            gain,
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

    /// Store one batch result for this channel.
    fn push_result(&mut self, result: ChannelResult) {
        self.results.push(result);
    }

    /// Grow the size-dependent GPU buffers to hold one batch of
    /// `batch_fft_chunks` whole frames.
    ///
    /// Only the processor-owned state buffers carry DSP state; every buffer
    /// recreated here is scratch, output, or staging, so growing never resets
    /// the chain.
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
            label: Some("Demod ISTFT output"),
            size: istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.demod_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod demodulated"),
            size: demod_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if let Some(gain) = &mut self.gain {
            gain.output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Demod audio gain output"),
                size: resampler_output_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
        }
        self.real_stft_output = storage_buffer(device, "Demod audio STFT", real_stft_output_size);
        self.real_istft_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod audio ISTFT"),
            size: real_istft_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.resampler_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod audio"),
            size: resampler_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.power_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Demod channel power"),
            size: power_output_size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("Demod ISTFT scratch {index}")),
                size: istft_scratch_size.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        self.real_stft_scratch = storage_buffer(
            device,
            "Demod audio STFT scratch",
            real_stft_scratch_size.max(4),
        );
        self.real_istft_scratch = std::array::from_fn(|index| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("Demod audio ISTFT scratch {index}")),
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
        self.iq_staging = staging("Demod IQ readback", istft_output_size);
        self.audio_staging = staging("Demod audio readback", resampler_output_size);
        self.power_staging = staging("Demod power readback", power_output_size);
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
        encoder: &mut wgpu::CommandEncoder,
    ) -> crate::Result<Option<ChannelEncoded>> {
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
            log::error!("demodulator row power encode failed: {error}");
        }

        let demod_bytes = rows_u64 * row_samples * 4;
        let encode_start = fm_perf::span();
        let demod_result = self.demodulator.encode(
            device,
            &self.istft_output,
            iq_bytes,
            &self.demod_output,
            demod_bytes,
            [rows_u64, row_samples, 1],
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
                log::error!("demodulator resampler encode failed: {error}");
            }
        }

        if resampled_bytes > 0 {
            if let Some(gain) = &mut self.gain {
                let encode_start = fm_perf::span();
                let gain_input = TypedBufferSlice::new(
                    self.resampler_output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap();
                let gain_output = TypedBufferSlice::new(
                    gain.output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap();
                let gain_result = gain
                    .processor
                    .encode(device, gain_input, gain_output, encoder);
                fm_perf::add(Field::EncodeGain, encode_start);
                gain_result?;
            }
        }

        let copy_start = fm_perf::span();
        if iq_bytes > 0 {
            encoder.copy_buffer_to_buffer(&self.istft_output, 0, &self.iq_staging, 0, iq_bytes);
        }
        if power_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.power_output,
                0,
                &self.power_staging,
                0,
                power_bytes,
            );
        }
        if resampled_bytes > 0 {
            let audio_source = self
                .gain
                .as_ref()
                .map_or(&self.resampler_output, |gain| &gain.output);
            encoder.copy_buffer_to_buffer(audio_source, 0, &self.audio_staging, 0, resampled_bytes);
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

#[derive(Clone, Copy, Debug)]
enum ChannelOutcome {
    NoneRows,
    Encoded(ChannelEncoded),
    Error,
}

/// One externally uploaded batch waiting to be encoded through the shared
/// front-end STFT and the participating channels.
struct PendingBatch {
    input: wgpu::Buffer,
    format: IqFormat,
    chunks: usize,
    start_time: f64,
    reset_front_end: bool,
    participants: Vec<ChannelId>,
}

/// A clip's shared GPU chain: one front-end STFT and its overlap state,
/// shared by every processor channel attached to the clip, plus the channels'
/// own ISTFT state.
///
/// Input samples are uploaded once by the clip's processor stream into its
/// batch input buffer; this chain binds slices of that buffer directly, so it
/// never owns or uploads a second copy of the clip samples.
struct ClipChain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fft_size: usize,
    format: Option<IqFormat>,
    stft: Option<StftKind>,
    stft_output: wgpu::Buffer,
    stft_scratch: wgpu::Buffer,
    allocated_chunks: usize,
    channels: BTreeMap<ChannelId, ChannelState>,
    next_channel_id: ChannelId,
    pending: Option<PendingBatch>,
    /// Diagnostics: batch submissions and shared STFT passes since creation.
    submissions: u64,
    stft_passes: u64,
}

impl ClipChain {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, fft_size: usize) -> ClipChain {
        ClipChain {
            device: device.clone(),
            queue: queue.clone(),
            fft_size,
            format: None,
            stft: None,
            stft_output: storage_buffer(device, "Demod shared STFT output", 4),
            stft_scratch: storage_buffer(device, "Demod shared STFT scratch", 4),
            allocated_chunks: 0,
            channels: BTreeMap::new(),
            next_channel_id: 0,
            pending: None,
            submissions: 0,
            stft_passes: 0,
        }
    }

    fn register(&mut self, mut channel: ChannelState) -> ChannelId {
        channel.reserve(&self.device, self.allocated_chunks.max(1));
        let id = self.next_channel_id;
        self.next_channel_id += 1;
        self.channels.insert(id, channel);
        id
    }

    fn unregister(&mut self, id: ChannelId) {
        self.channels.remove(&id);
        if let Some(pending) = &mut self.pending {
            pending
                .participants
                .retain(|participant| *participant != id);
        }
    }

    fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Register `channel_id` as a participant in the shared batch.
    fn begin_batch(&mut self, channel_id: ChannelId, batch: &BatchInput<'_>) {
        if !self.channels.contains_key(&channel_id) {
            return;
        }
        let format = batch.format;
        match self.format {
            Some(existing) if existing != format => {
                log::error!("demod chain received a different IQ sample format");
                return;
            }
            None => self.format = Some(format),
            _ => {}
        }
        let chunks = usize::try_from(batch.samples / self.fft_size as u64).unwrap_or(usize::MAX);
        if chunks > u32::MAX as usize / 2 {
            log::error!("demod chain batch has too many FFT frames: {chunks}");
            return;
        }
        match &mut self.pending {
            Some(pending) => {
                if pending.reset_front_end != batch.reset_front_end
                    || pending.start_time != batch.start_time
                    || pending.chunks != chunks
                {
                    log::error!("demod chain received mismatched participants for one batch");
                }
                if !pending.participants.contains(&channel_id) {
                    pending.participants.push(channel_id);
                }
            }
            None => {
                self.pending = Some(PendingBatch {
                    input: batch.buffer.clone(),
                    format,
                    chunks,
                    start_time: batch.start_time,
                    reset_front_end: batch.reset_front_end,
                    participants: vec![channel_id],
                });
            }
        }
    }

    fn ensure_capacity(&mut self, chunks: usize) {
        let chunks = chunks.max(1);
        if chunks <= self.allocated_chunks {
            return;
        }
        self.allocated_chunks = chunks;
        let output_size = 2u64
            .saturating_mul(chunks as u64)
            .saturating_mul(self.fft_size as u64)
            .saturating_mul(8);
        let scratch_size = self
            .stft
            .as_ref()
            .map_or(output_size, |stft| stft.scratch_size(chunks as u64));
        self.stft_output = storage_buffer(&self.device, "Demod shared STFT output", output_size);
        self.stft_scratch = storage_buffer(&self.device, "Demod shared STFT scratch", scratch_size);
    }

    /// Submit the pending batch through the shared STFT and every
    /// participating channel, then wait for and distribute the readbacks.
    fn flush_batch(&mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        if pending.chunks == 0 || pending.participants.is_empty() {
            return;
        }
        if self.stft.is_none() {
            match StftKind::new(&self.device, self.fft_size, pending.format) {
                Ok(stft) => self.stft = Some(stft),
                Err(error) => {
                    log::error!("Could not create shared STFT for demod clip: {error}");
                    for channel_id in &pending.participants {
                        if let Some(channel) = self.channels.get_mut(channel_id) {
                            channel.push_result(ChannelResult::empty(pending.start_time));
                        }
                    }
                    return;
                }
            }
        }
        self.ensure_capacity(pending.chunks);
        for channel_id in &pending.participants {
            if let Some(channel) = self.channels.get_mut(channel_id) {
                channel.reserve(&self.device, pending.chunks);
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Demod composite GPU chain"),
            });
        let chunks_u64 = pending.chunks as u64;
        let frames = 2 * chunks_u64;
        let mut stft = self.stft.take().expect("created above");
        if pending.reset_front_end {
            stft.reset_state(&mut encoder);
        }
        let scratch_bytes = stft.scratch_size(chunks_u64);
        let encode_start = fm_perf::span();
        let stft_result = stft.encode(
            &self.device,
            self.fft_size as u64,
            &pending.input,
            0,
            chunks_u64,
            &self.stft_output,
            self.stft_scratch.slice(0..scratch_bytes),
            &mut encoder,
        );
        fm_perf::add(Field::EncodeStft, encode_start);
        self.stft = Some(stft);
        self.stft_passes += 1;
        fm_perf::bump(Counter::SharedStftPasses);
        if let Err(error) = stft_result {
            log::error!("demod shared STFT encode failed: {error}");
            for channel_id in &pending.participants {
                if let Some(channel) = self.channels.get_mut(channel_id) {
                    channel.push_result(ChannelResult::empty(pending.start_time));
                }
            }
            return;
        }

        let mut outcomes = Vec::with_capacity(pending.participants.len());
        for channel_id in &pending.participants {
            let Some(channel) = self.channels.get_mut(channel_id) else {
                continue;
            };
            let outcome = match channel.encode(
                &self.device,
                &self.stft_output,
                self.fft_size as u64,
                frames,
                &mut encoder,
            ) {
                Ok(Some(encoded)) => ChannelOutcome::Encoded(encoded),
                Ok(None) => ChannelOutcome::NoneRows,
                Err(error) => {
                    log::error!("demod channel encode failed: {error}");
                    ChannelOutcome::Error
                }
            };
            outcomes.push((*channel_id, outcome));
        }

        let submit_start = fm_perf::span();
        self.queue.submit([encoder.finish()]);
        fm_perf::add(Field::Submit, submit_start);
        self.submissions += 1;
        fm_perf::bump(Counter::Submissions);
        fm_perf::bump(Counter::Batches);
        fm_perf::add_to(Counter::FftChunks, chunks_u64);
        fm_perf::add_to(
            Counter::InputBytes,
            chunks_u64 * self.fft_size as u64 * pending.format.bytes_per_sample() as u64,
        );
        fm_perf::max_of(Counter::MaxFftChunksPerSubmission, chunks_u64);

        let mut data = {
            let mut buffers: Vec<(&wgpu::Buffer, u64, ReadbackKind)> = Vec::new();
            for (channel_id, outcome) in &outcomes {
                if let ChannelOutcome::Encoded(encoded) = outcome
                    && let Some(channel) = self.channels.get(channel_id)
                {
                    if encoded.iq_bytes > 0 {
                        buffers.push((&channel.iq_staging, encoded.iq_bytes, ReadbackKind::Iq));
                    }
                    if encoded.resampled_bytes > 0 {
                        buffers.push((
                            &channel.audio_staging,
                            encoded.resampled_bytes,
                            ReadbackKind::F32,
                        ));
                    }
                    if encoded.power_bytes > 0 {
                        buffers.push((
                            &channel.power_staging,
                            encoded.power_bytes,
                            ReadbackKind::F32,
                        ));
                    }
                }
            }
            read_back_many(&self.device, &buffers)
        };
        let mut data_index = 0usize;
        for (channel_id, outcome) in outcomes {
            match outcome {
                ChannelOutcome::NoneRows => {}
                ChannelOutcome::Error => {
                    if let Some(channel) = self.channels.get_mut(&channel_id) {
                        channel.push_result(ChannelResult::empty(pending.start_time));
                    }
                }
                ChannelOutcome::Encoded(encoded) => {
                    let iq_data = if encoded.iq_bytes > 0 {
                        let item =
                            std::mem::replace(&mut data[data_index], ReadbackData::empty_iq());
                        data_index += 1;
                        match item {
                            ReadbackData::Iq(data) => data.into_boxed_slice(),
                            ReadbackData::F32(_) => Box::new([]),
                        }
                    } else {
                        Box::new([])
                    };
                    let audio_data = if encoded.resampled_bytes > 0 {
                        let item =
                            std::mem::replace(&mut data[data_index], ReadbackData::empty_f32());
                        data_index += 1;
                        match item {
                            ReadbackData::F32(data) => data.into_boxed_slice(),
                            ReadbackData::Iq(_) => Box::new([]),
                        }
                    } else {
                        Box::new([])
                    };
                    let power_data = if encoded.power_bytes > 0 {
                        let item =
                            std::mem::replace(&mut data[data_index], ReadbackData::empty_f32());
                        data_index += 1;
                        match item {
                            ReadbackData::F32(data) => data,
                            ReadbackData::Iq(_) => Vec::new(),
                        }
                    } else {
                        Vec::new()
                    };
                    let energy = if power_data.is_empty() {
                        0.0
                    } else {
                        power_data.iter().sum::<f32>()
                            / (encoded.istft_rows as f32 * DEMOD_CHUNK as f32)
                    };
                    if let Some(channel) = self.channels.get_mut(&channel_id) {
                        channel.push_result(ChannelResult {
                            start_time: pending.start_time,
                            energy,
                            iq: iq_data,
                            audio: audio_data,
                        });
                    }
                }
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
) -> Option<Arc<Mutex<ClipChain>>> {
    let key = (group, clip_id);
    let mut chains = clip_chains().lock().unwrap();
    if let Some(chain) = chains.get(&key).and_then(Weak::upgrade) {
        if chain.lock().unwrap().fft_size != fft_size {
            log::error!("demod processors for clip {clip_id} require different shared STFT sizes");
            return None;
        }
        return Some(chain);
    }
    chains.remove(&key);
    let chain = Arc::new(Mutex::new(ClipChain::new(device, queue, fft_size)));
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
        clip_id: ClipId,
        descriptor: &ClipDescriptor,
        parameters: &DemodChannelParameters,
    ) -> Option<ClipProcessor> {
        let fft_size = fm_stft_fft_size(descriptor.sample_rate);
        let channel = ChannelState::new(device, descriptor, parameters, fft_size, 1)?;
        let output_sample_rate = channel.output_sample_rate;
        let chain = clip_chain(device, queue, group, clip_id, fft_size)?;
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
        })
    }

    /// Register this channel as a participant in the already-uploaded batch.
    fn begin_batch(&mut self, batch: &BatchInput<'_>) {
        let _prof = fm_perf::Guard::new(Field::ProcessChunk);
        self.chain
            .lock()
            .unwrap()
            .begin_batch(self.channel_id, batch);
    }

    fn flush(
        &mut self,
        sender: &mut Sender<DemodMessage>,
        transmission_id_factory: &mut IdFactory,
    ) {
        let results = {
            let mut chain = self.chain.lock().unwrap();
            chain.flush_batch();
            chain.take_results(self.channel_id)
        };
        for result in results {
            self.update_transmission(
                result.energy,
                result.start_time,
                result.iq,
                result.audio.into(),
                sender,
                transmission_id_factory,
            );
        }
    }

    fn finish(
        &mut self,
        sender: &mut Sender<DemodMessage>,
        transmission_id_factory: &mut IdFactory,
    ) {
        self.flush(sender, transmission_id_factory);
        if let Some(transmission) = self.active_transmission.take() {
            sender
                .send(DemodMessage::EndTransmission(transmission))
                .ok();
        }
    }

    fn update_transmission(
        &mut self,
        energy: f32,
        start_time: f64,
        iq_data: Box<[Complex<f32>]>,
        audio_data: Arc<[f32]>,
        sender: &mut Sender<DemodMessage>,
        transmission_id_factory: &mut IdFactory,
    ) {
        let active_transmission_id = match &mut self.active_transmission {
            Some(transmission) => {
                if energy < self.squelch_low {
                    sender
                        .send(DemodMessage::EndTransmission(*transmission))
                        .ok();
                    self.active_transmission = None;
                    return;
                }
                Some(*transmission)
            }
            None => {
                if energy > self.squelch_high {
                    let transmission_id = transmission_id_factory.create();
                    self.active_transmission = Some(transmission_id);
                    sender
                        .send(DemodMessage::StartTransmission {
                            transmission_id,
                            clip_id: self.clip_id,
                            clip_name: self.clip_name.clone(),
                            start_time,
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
                .send(DemodMessage::PushChunk {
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
        log::error!("demodulator readback poll failed: {error}");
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
                log::error!("demodulator readback callback dropped: {error}");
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
                    .expect("demodulator readback mapped range unavailable");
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
                log::error!("demodulator readback map failed: {error}");
                ReadbackData::empty(kind)
            }
            None => ReadbackData::empty(kind),
        };
        fm_perf::add(Field::ReadbackCopy, copy_start);
        results.push(data);
    }
    results
}

pub enum DemodMessage {
    Reset,
    ResetClip(ClipId),
    StartTransmission {
        transmission_id: TransmissionId,
        clip_id: ClipId,
        clip_name: String,
        start_time: f64,
        iq_sample_rate: f64,
    },
    EndTransmission(TransmissionId),
    PushChunk {
        transmission_id: TransmissionId,
        iq_data: Box<[Complex<f32>]>,
        audio_data: Arc<[f32]>,
    },
}

impl std::fmt::Debug for DemodMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reset => write!(f, "Reset"),
            Self::ResetClip(clip_id) => f.debug_tuple("ResetClip").field(clip_id).finish(),
            Self::StartTransmission {
                transmission_id,
                clip_id,
                clip_name,
                start_time,
                iq_sample_rate,
            } => f
                .debug_struct("StartTransmission")
                .field("transmission_id", transmission_id)
                .field("clip_id", clip_id)
                .field("clip_name", clip_name)
                .field("start_time", start_time)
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

#[cfg(feature = "ui")]
pub struct DemodUi {
    kind: DemodKind,
    inspector_state: Option<TransmissionInspectorState>,
    player: Option<Player>,
    /// Cached `iq_plot_half_extent` for the inspected `(transmission, chunk)`.
    /// The IQ payload is immutable once pushed, so the peak is scanned once
    /// per inspected chunk rather than once per frame.
    iq_extent_cache: Option<(TransmissionId, isize, f32)>,
    /// True after the processor instance was replaced. The next transmission
    /// from the new history is selected (and played when armed).
    awaiting_new_history: bool,
}

#[cfg(feature = "ui")]
impl DemodUi {
    pub fn new(kind: DemodKind) -> Self {
        DemodUi {
            kind,
            inspector_state: None,
            player: None,
            iq_extent_cache: None,
            awaiting_new_history: false,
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

    fn draw_export_items(
        ui: &mut egui::Ui,
        kind: DemodKind,
        transmission: Option<&DemodTransmission>,
    ) {
        if ui
            .add_enabled(transmission.is_some(), egui::Button::new("Export audio..."))
            .clicked()
            && let Some(transmission) = transmission
        {
            ui.close();
            let default_name = format!("{}.wav", kind.file_prefix())
                .replace(" ", "_")
                .replace("/", "_");
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter("WAV Audio", &["wav"])
                .save_file()
                && let Err(e) = transmission.export_audio_data(&path)
            {
                eprintln!("Failed to export audio data: {}", e);
            }
        }
        if ui
            .add_enabled(
                transmission.is_some(),
                egui::Button::new("Export IQ data..."),
            )
            .clicked()
            && let Some(transmission) = transmission
        {
            ui.close();
            let default_name = format!(
                "{}_{}sps.raw",
                kind.file_prefix(),
                transmission.iq_sample_rate.round()
            )
            .replace(" ", "_")
            .replace("/", "_");
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter("Raw (complex f32 samples)", &["raw"])
                .save_file()
                && let Err(e) = transmission.export_iq_data(&path)
            {
                eprintln!("Failed to export IQ data: {}", e);
            }
        }
    }
}

#[cfg(feature = "ui")]
impl ProcessorUi for DemodUi {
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
        region_menu: &mut dyn FnMut(&mut egui::Ui, Option<f64>),
    ) {
        let kind = self.kind;
        let fm_history = history
            .as_any_mut()
            .downcast_mut::<DemodHistory>()
            .expect("DemodUi should only be used with DemodHistory");

        let freq_min = fm_history.frequency - 0.5 * fm_history.bandwidth;
        let freq_max = fm_history.frequency + 0.5 * fm_history.bandwidth;
        let fallback_frequency = fm_history.frequency;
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

                    let menu_frequency_id = ui.scope_id().with("transmission_menu_frequency");
                    if response.secondary_clicked()
                        && let Some(position) = response.interact_pointer_pos()
                    {
                        let frequency = viewport.canvas_y(position.y - figure_rect.top());
                        if frequency.is_finite() {
                            ui.ctx().memory_mut(|memory| {
                                memory.data.insert_temp(menu_frequency_id, frequency);
                            });
                        }
                    }
                    let menu_frequency = ui
                        .ctx()
                        .memory(|memory| memory.data.get_temp::<f64>(menu_frequency_id))
                        .or(Some(fallback_frequency));

                    egui::Popup::context_menu(&response)
                        .id(ui.scope_id().with("context_menu"))
                        .show(|ui| {
                            region_menu(ui, menu_frequency);
                            ui.separator();
                            Self::draw_export_items(ui, kind, Some(transmission));
                        });
                    //response.on_hover_text(descriptor.name.clone());
                },
            );
        }
    }

    fn draw_export_menu_items(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        clip_id: ClipId,
        time: Option<f64>,
    ) {
        let kind = self.kind;
        let fm_history = history
            .as_any_mut()
            .downcast_mut::<DemodHistory>()
            .expect("DemodUi should only be used with DemodHistory");
        let transmission = fm_history.transmission_for_context_menu(clip_id, time);
        Self::draw_export_items(ui, kind, transmission);
    }

    fn on_processor_replaced(&mut self) {
        self.player = None;
        self.iq_extent_cache = None;
        self.awaiting_new_history = self.inspector_state.is_some();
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
            .downcast_mut::<DemodHistory>()
            .expect("DemodUi should only be used with DemodHistory");

        let mut close_inspector = false;

        // Transmissions are ordered by start time in the list and in playback
        // navigation, regardless of the order in which they were produced.
        let ordered_transmissions = fm_history.chronological_transmissions();
        let chronological_next = |transmission_id: TransmissionId| {
            let index = ordered_transmissions
                .iter()
                .position(|&(id, _)| id == transmission_id)?;
            ordered_transmissions.get(index + 1).copied()
        };
        let chronological_previous = |transmission_id: TransmissionId| {
            let index = ordered_transmissions
                .iter()
                .position(|&(id, _)| id == transmission_id)?;
            index
                .checked_sub(1)
                .and_then(|index| ordered_transmissions.get(index))
                .copied()
        };

        // Show list of available transmissions
        egui::ScrollArea::vertical()
            .max_height(400.0)
            .show(ui, |ui| {
                for &(transmission_id, transmission) in &ordered_transmissions {
                    if transmission.chunks.is_empty() {
                        continue;
                    }
                    let start_time = transmission.start_time();
                    let end_time = transmission.end_time();
                    let duration = end_time - start_time;

                    let is_current = self
                        .inspector_state
                        .as_ref()
                        .map_or(false, |s| s.transmission_id == transmission_id);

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
                            transmission_id,
                            start_time,
                        );
                    }
                }
            });

        // This variable is slightly different from inspector.play_state
        // because it may be set to false if the end of a transmission has been reached
        let mut playing = false;

        if let Some(inspector) = &mut self.inspector_state {
            // Handle mouse release--stop temp play
            if let PlayState::PlayTemp { seek_on_release } = inspector.play_state
                && !ui.ctx().input(|i| i.pointer.primary_down())
            {
                Self::stop_temp_play(inspector, &mut self.player, seek_on_release);
            }

            if self.awaiting_new_history {
                // Recreated processors restart transmission ids, so ignore the
                // old id and attach to the first transmission of the new
                // history. Playback resumes automatically when it was armed.
                self.player = None;
                if let Some(&(transmission_id, transmission)) = ordered_transmissions
                    .iter()
                    .find(|(_, transmission)| !transmission.chunks.is_empty())
                {
                    inspector.transmission_id = transmission_id;
                    inspector.time = transmission.start_time();
                    self.awaiting_new_history = false;
                }
            }

            if !self.awaiting_new_history
                && let Some(transmission) = fm_history.transmissions.get(&inspector.transmission_id)
            {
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
                        // Advance to the next transmission if there is one.
                        // Otherwise, stay armed at the end and wait for one.
                        if let Some((next_transmission_id, next_transmission)) =
                            chronological_next(inspector.transmission_id)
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
            } else if !self.awaiting_new_history {
                // The inspected transmission vanished (for example, all clips
                // were removed from the processor). Keep the inspector and its
                // player widget alive; armed playback waits for the next
                // transmission and starts it immediately.
                self.player = None;
                let next_transmission = ordered_transmissions
                    .iter()
                    .find(|(id, _)| *id > inspector.transmission_id)
                    .copied();
                if inspector.play_state == PlayState::Play
                    && let Some((next_transmission_id, next_transmission)) = next_transmission
                {
                    inspector.transmission_id = next_transmission_id;
                    inspector.time = next_transmission.start_time();
                    playing = true;
                }
            }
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
                    if let Some((prev_transmission_id, prev_transmission)) =
                        chronological_previous(inspector.transmission_id)
                    {
                        let prev_start_time = prev_transmission.start_time();
                        inspector.transmission_id = prev_transmission_id;
                        inspector.time = prev_start_time;
                        self.player = None; // Invalidate the player due to seek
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
                        if let Some((next_transmission_id, next_transmission)) =
                            chronological_next(inspector.transmission_id)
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
        }

        if close_inspector {
            self.inspector_state = None;
            self.player = None;
        }
    }
}

pub struct DemodHistory {
    kind: DemodKind,
    frequency: f64,
    bandwidth: f64,
    receiver: Receiver<DemodMessage>,
    pub transmissions: BTreeMap<TransmissionId, DemodTransmission>,
}

impl DemodHistory {
    pub fn new(
        kind: DemodKind,
        frequency: f64,
        bandwidth: f64,
        receiver: Receiver<DemodMessage>,
    ) -> Self {
        DemodHistory {
            kind,
            frequency,
            bandwidth,
            receiver,
            transmissions: BTreeMap::new(),
        }
    }

    /// Pick a transmission to export from a processor-region context menu:
    /// the one containing `time`, or the latest one for the clip.
    fn transmission_for_context_menu(
        &self,
        clip_id: ClipId,
        time: Option<f64>,
    ) -> Option<&DemodTransmission> {
        let mut fallback = None;
        for (_, transmission) in self.chronological_transmissions() {
            if transmission.clip_id != clip_id || transmission.chunks.is_empty() {
                continue;
            }
            if let Some(time) = time
                && transmission.start_time() <= time
                && time <= transmission.end_time()
            {
                return Some(transmission);
            }
            fallback = Some(transmission);
        }
        fallback
    }

    /// Transmissions sorted by start time, with the transmission id breaking
    /// ties.
    fn chronological_transmissions(&self) -> Vec<(TransmissionId, &DemodTransmission)> {
        let mut ordered: Vec<_> = self
            .transmissions
            .iter()
            .map(|(&id, transmission)| (id, transmission))
            .collect();
        ordered.sort_by(|(a_id, a), (b_id, b)| {
            a.start_time()
                .total_cmp(&b.start_time())
                .then_with(|| a_id.cmp(b_id))
        });
        ordered
    }
}

impl ProcessorHistory for DemodHistory {
    fn update(&mut self) {
        let _prof = fm_perf::Guard::new(Field::HistoryUpdate);
        for msg in self.receiver.try_iter() {
            match msg {
                DemodMessage::Reset => {
                    self.transmissions.clear();
                }
                DemodMessage::ResetClip(clip_id) => {
                    self.transmissions
                        .retain(|_, transmission| transmission.clip_id != clip_id);
                }
                DemodMessage::StartTransmission {
                    transmission_id,
                    clip_id,
                    clip_name,
                    start_time,
                    iq_sample_rate,
                } => match self.transmissions.entry(transmission_id) {
                    Entry::Vacant(e) => {
                        e.insert(DemodTransmission::new(
                            clip_id,
                            clip_name,
                            start_time,
                            iq_sample_rate,
                        ));
                    }
                    Entry::Occupied(_) => {
                        panic!("Tried to add a new transmission that already exists");
                    }
                },
                DemodMessage::EndTransmission(transmission_id) => {
                    if let Some(transmission) = self.transmissions.get_mut(&transmission_id) {
                        transmission.active = false;
                    }
                    // Transmission may be missing if it was expired
                }
                DemodMessage::PushChunk {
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

    fn expire_recording_clips(&mut self, retain_time: f64, active_clips: &BTreeSet<ClipId>) {
        self.transmissions.retain(|_, transmission| {
            !active_clips.contains(&transmission.clip_id)
                || transmission.prune_old_data(retain_time)
        });
    }

    #[cfg(feature = "ui")]
    fn new_ui(&self) -> Box<dyn ProcessorUi> {
        Box::new(DemodUi::new(self.kind))
    }

    fn name(&self) -> &str {
        self.kind.type_name()
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub struct DemodTransmission {
    active: bool,
    clip_id: ClipId,
    clip_name: String,
    iq_sample_rate: f64,
    /// Start time before the first chunk arrives.
    initial_time: f64,
    chunks: ChunkedDeque<DemodTransmissionChunk>,
}

impl DemodTransmission {
    fn new(
        clip_id: ClipId,
        clip_name: String,
        start_time: f64,
        iq_sample_rate: f64,
    ) -> DemodTransmission {
        DemodTransmission {
            active: true,
            clip_id,
            clip_name,
            iq_sample_rate,
            initial_time: start_time,
            chunks: ChunkedDeque::new(),
        }
    }

    fn push(&mut self, iq_data: Box<[Complex<f32>]>, audio_data: Arc<[f32]>) {
        // A result chunk contains the output samples completed by the batch
        // processed since the previous result. Its duration comes from its
        // sample count.
        let duration = if !iq_data.is_empty()
            && self.iq_sample_rate.is_finite()
            && self.iq_sample_rate > 0.0
        {
            iq_data.len() as f64 / self.iq_sample_rate
        } else if !audio_data.is_empty() {
            audio_data.len() as f64 / audio::SAMPLE_RATE
        } else {
            0.0
        };
        let start_time = self.end_time();
        let end_time = start_time + duration;
        self.chunks.push_back(DemodTransmissionChunk {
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
pub struct DemodTransmissionChunk {
    pub iq_data: Box<[Complex<f32>]>,
    /// Shared with playback so feeding the audio queue does not copy the
    /// chunk payload. The transmission history keeps the sole owned copy.
    pub audio_data: Arc<[f32]>,
    start_time: f64,
    end_time: f64,
}

///////////////////////////////////////////////////////////////////////////////

#[cfg(feature = "ui")]
const IQ_PLOT_MARGIN: f32 = 1.5;
#[cfg(feature = "ui")]
const AUDIO_LOOKAHEAD_DURATION: f64 = 0.2;

/// Symmetric half-extent (including [`IQ_PLOT_MARGIN`]) that contains every IQ
/// point. Non-finite samples are ignored; empty and all-zero input yields a
/// small positive value so the plot bounds stay finite and non-degenerate.
#[cfg(feature = "ui")]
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
#[cfg(feature = "ui")]
fn audio_plot_x_max(num_audio_samples: usize) -> f64 {
    (num_audio_samples as f64).max(1.0)
}

#[cfg(feature = "ui")]
struct Player {
    audio_output: AudioOutput,
    next_seq_num: isize,
    time_adj: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{batch::BatchCadence, hardware::RawIqSamples};
    use std::sync::Weak;
    use std::sync::mpsc::channel;

    #[cfg(feature = "ui")]
    #[test]
    fn iq_plot_half_extent_tracks_changing_magnitudes() {
        let small = [Complex::new(0.25, -0.5), Complex::new(0.1, 0.2)];
        let large = [Complex::new(0.25, -0.5), Complex::new(2.0, 0.2)];

        let small_extent = iq_plot_half_extent(&small);
        let large_extent = iq_plot_half_extent(&large);

        assert!(large_extent > small_extent);
        assert!(small_extent >= 0.5 * IQ_PLOT_MARGIN);
        assert!(large_extent >= 2.0 * IQ_PLOT_MARGIN);
        for sample in small.iter().chain(large.iter()) {
            let peak = sample.re.abs().max(sample.im.abs());
            assert!(peak <= large_extent);
        }
    }

    #[cfg(feature = "ui")]
    #[test]
    fn iq_plot_half_extent_is_safe_for_empty_zero_and_non_finite() {
        assert_eq!(iq_plot_half_extent(&[]), 1e-6);
        assert_eq!(iq_plot_half_extent(&[Complex::new(0.0, 0.0)]), 1e-6);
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

    #[cfg(feature = "ui")]
    #[test]
    fn audio_plot_x_bound_covers_decimated_sample_indices() {
        let num_audio_samples = 960;
        let plot_width = 300.0;
        let audio_stride = (num_audio_samples as f32 / plot_width).ceil().max(1.0) as usize;
        let audio_points: Vec<[f64; 2]> = (0..num_audio_samples)
            .step_by(audio_stride)
            .map(|i| [i as f64, 0.0])
            .collect();
        let x_max = audio_plot_x_max(num_audio_samples);
        assert!(audio_points.iter().all(|point| point[0] < x_max));
        assert!((audio_points.len() as f64) < audio_points.last().unwrap()[0]);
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

    fn test_descriptor() -> ClipDescriptor {
        ClipDescriptor {
            name: "Test".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        }
    }

    fn test_parameters(frequency: f64) -> DemodChannelParameters {
        DemodChannelParameters {
            frequency,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
            demodulator: DemodulatorSpec::Fm {
                omega_max: std::f32::consts::PI,
            },
            gain: None,
        }
    }

    fn test_am_parameters(frequency: f64, target_max_amplitude: f32) -> DemodChannelParameters {
        DemodChannelParameters {
            frequency,
            bandwidth: 200e3,
            squelch_db: -200.0,
            squelch_hysteresis_db: 0.0,
            demodulator: DemodulatorSpec::Am,
            gain: Some(GainParameters {
                gain_up_time_constant: 96.0,
                gain_down_time_constant: 24.0,
                dc_time_constant: 96.0,
                target_max_amplitude,
            }),
        }
    }

    fn test_am_chunk(chunk_size: usize, seed: u32) -> RawIqSamples {
        let samples = (0..chunk_size)
            .map(|index| {
                let n = (index as u32).wrapping_mul(1_664_525).wrapping_add(seed);
                let noise = (n.rotate_left(9) as f32 / u32::MAX as f32 - 0.5) * 0.02;
                let carrier = std::f32::consts::TAU * 2_000.0 * index as f32 / 2.4e6;
                let modulation = std::f32::consts::TAU * 1_000.0 * index as f32 / 2.4e6;
                let envelope = 0.4 + 0.2 * modulation.sin();
                Complex::new(
                    envelope * carrier.cos() + noise,
                    envelope * carrier.sin() - noise,
                )
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        RawIqSamples::CF32(samples)
    }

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

    #[derive(Default)]
    struct FmOutput {
        iq: Vec<Complex<f32>>,
        audio: Vec<f32>,
        started: bool,
        start_time: Option<f64>,
    }

    fn collect_output(receiver: &Receiver<DemodMessage>) -> FmOutput {
        let mut output = FmOutput::default();
        for message in receiver.try_iter() {
            match message {
                DemodMessage::StartTransmission { start_time, .. } => {
                    output.started = true;
                    output.start_time = Some(start_time);
                }
                DemodMessage::PushChunk {
                    iq_data,
                    audio_data,
                    ..
                } => {
                    output.iq.extend_from_slice(&iq_data);
                    output.audio.extend_from_slice(&audio_data);
                }
                DemodMessage::EndTransmission(_)
                | DemodMessage::Reset
                | DemodMessage::ResetClip(_) => {}
            }
        }
        output
    }

    struct RunResult {
        outputs: Vec<FmOutput>,
        batch_sizes: Vec<u64>,
        stft_passes: u64,
        submissions: u64,
    }

    fn upload_bytes(queue: &wgpu::Queue, buffer: &wgpu::Buffer, bytes: &[u8]) {
        if bytes.len().is_multiple_of(4) {
            queue.write_buffer(buffer, 0, bytes);
        } else {
            let mut padded = vec![0u8; bytes.len().next_multiple_of(4)];
            padded[..bytes.len()].copy_from_slice(bytes);
            queue.write_buffer(buffer, 0, &padded);
        }
    }

    fn run_fm_batches(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        descriptor: &ClipDescriptor,
        parameter_sets: &[DemodChannelParameters],
        target_ms: f64,
        chunks: &[RawIqSamples],
    ) -> Option<RunResult> {
        let first = chunks.first()?;
        let format = IqFormat::of(first);
        let mut raw = Vec::new();
        for chunk in chunks {
            if IqFormat::of(chunk) != format {
                return None;
            }
            raw.extend_from_slice(IqFormat::bytes_of(chunk));
        }
        let group = crate::processor::new_processor_group();
        let mut processors = Vec::new();
        let mut receivers = Vec::new();
        for parameters in parameter_sets {
            let (sender, receiver) = channel();
            let mut processor = DemodProcessor::new(parameters, sender, device, queue, group);
            processor.start_clip(1, descriptor);
            processors.push(processor);
            receivers.push(receiver);
        }

        let bytes_per_sample = format.bytes_per_sample();
        let quantum = fm_stft_fft_size(descriptor.sample_rate);
        let mut cadence = BatchCadence::new(target_ms, descriptor.sample_rate, quantum);
        let max_bytes = cadence.max_batch_samples() as usize * bytes_per_sample;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fm test batch input"),
            size: max_bytes.max(4).next_multiple_of(4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fm_fft = fm_stft_fft_size(descriptor.sample_rate);
        let mut batch_sizes = Vec::new();
        let mut offset_bytes = 0usize;
        let mut offset_samples = 0u64;
        let total_samples = (raw.len() / bytes_per_sample) as u64;
        while offset_samples < total_samples {
            let remaining = total_samples - offset_samples;
            let required = cadence.required_samples();
            let samples = remaining.min(required);
            if samples == 0 {
                break;
            }
            let bytes = samples as usize * bytes_per_sample;
            upload_bytes(queue, &buffer, &raw[offset_bytes..offset_bytes + bytes]);
            let start_time =
                descriptor.reference_time + offset_samples as f64 / descriptor.sample_rate;
            let batch = BatchInput {
                buffer: &buffer,
                format,
                samples,
                start_time,
                reset_front_end: false,
            };
            if samples >= fm_fft as u64 {
                for processor in &mut processors {
                    processor.begin_batch(1, &batch);
                }
                for processor in &mut processors {
                    processor.flush_clip(1);
                }
            }
            batch_sizes.push(samples);
            offset_bytes += bytes;
            offset_samples += samples;
            if samples == required {
                cadence.commit_batch();
            } else {
                break;
            }
        }

        let (stft_passes, submissions) = {
            let chains = clip_chains().lock().unwrap();
            let chain = chains.get(&(group, 1)).and_then(Weak::upgrade);
            chain.map_or((0, 0), |chain| {
                let chain = chain.lock().unwrap();
                (chain.stft_passes, chain.submissions)
            })
        };
        for processor in &mut processors {
            processor.end_clip(1);
        }
        let outputs = receivers.iter().map(collect_output).collect();
        Some(RunResult {
            outputs,
            batch_sizes,
            stft_passes,
            submissions,
        })
    }

    fn assert_outputs_close(actual: &FmOutput, expected: &FmOutput, label: &str) {
        assert_eq!(actual.iq.len(), expected.iq.len(), "{label}: IQ length");
        assert_eq!(
            actual.audio.len(),
            expected.audio.len(),
            "{label}: audio length"
        );
        for (index, (a, b)) in actual.iq.iter().zip(&expected.iq).enumerate() {
            assert!(
                (a - b).norm() < 1e-4,
                "{label}: IQ sample {index}: {a:?} vs {b:?}"
            );
        }
        for (index, (a, b)) in actual.audio.iter().zip(&expected.audio).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "{label}: audio sample {index}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn fm_chain_produces_finite_audio_and_iq() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping FM chain test");
            return;
        };
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..3)
            .map(|index| test_chunk(12_000, index as u32 + 1))
            .collect();
        let result = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[test_parameters(100e6)],
            15.0,
            &chunks,
        )
        .unwrap();
        let output = &result.outputs[0];
        assert!(output.started, "squelch should open for the tone");
        assert!(!output.iq.is_empty());
        assert!(!output.audio.is_empty());
        assert!(output.audio.iter().all(|sample| sample.is_finite()));
        assert!(
            output
                .iq
                .iter()
                .all(|sample| sample.re.is_finite() && sample.im.is_finite())
        );
        let fm_fft = fm_stft_fft_size(descriptor.sample_rate);
        let submitted = result
            .batch_sizes
            .iter()
            .filter(|samples| **samples >= fm_fft as u64)
            .count() as u64;
        assert_eq!(result.stft_passes, submitted);
        assert_eq!(result.submissions, submitted);
    }

    #[test]
    fn am_chain_produces_finite_audio_and_iq() {
        let _ = env_logger::builder().is_test(true).try_init();
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping AM chain test");
            return;
        };
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..3)
            .map(|index| test_am_chunk(12_000, index as u32 + 1))
            .collect();
        let result = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[test_am_parameters(100e6, 0.8)],
            15.0,
            &chunks,
        )
        .unwrap();
        let output = &result.outputs[0];
        assert!(output.started, "squelch should open for the tone");
        assert!(!output.iq.is_empty());
        assert!(!output.audio.is_empty());
        assert!(output.audio.iter().all(|sample| sample.is_finite()));
        assert!(
            output
                .iq
                .iter()
                .all(|sample| sample.re.is_finite() && sample.im.is_finite())
        );
        assert!(
            output.iq.iter().any(|sample| sample.im.abs() > 1e-3),
            "AM constellation should show the complex baseband"
        );
        let am_fft = fm_stft_fft_size(descriptor.sample_rate);
        let submitted = result
            .batch_sizes
            .iter()
            .filter(|samples| **samples >= am_fft as u64)
            .count() as u64;
        assert_eq!(result.stft_passes, submitted);
        assert_eq!(result.submissions, submitted);
    }

    #[test]
    fn am_agc_target_scales_audio_but_not_constellation_output() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping AM gain stage test");
            return;
        }
        let (device, queue) = gpu().unwrap();
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..6)
            .map(|index| test_am_chunk(12_000, index as u32 + 5))
            .collect();
        let low = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[test_am_parameters(100e6, 0.4)],
            15.0,
            &chunks,
        )
        .unwrap();
        let high = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[test_am_parameters(100e6, 0.8)],
            15.0,
            &chunks,
        )
        .unwrap();
        let low = &low.outputs[0];
        let high = &high.outputs[0];
        assert!(!low.iq.is_empty());
        assert!(!low.audio.is_empty());
        assert_eq!(low.iq.len(), high.iq.len());
        assert_eq!(low.audio.len(), high.audio.len());
        assert!(
            low.iq.iter().any(|sample| sample.im.abs() > 1e-3),
            "constellation should show the complex channel baseband"
        );
        for (a, b) in low.iq.iter().zip(&high.iq) {
            assert!((a - b).norm() < 1e-6, "gain changed constellation data");
        }
        let tail_start = low.audio.len() / 2;
        let low_peak = low.audio[tail_start..]
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0f32, f32::max);
        let high_peak = high.audio[tail_start..]
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0f32, f32::max);
        assert!(low_peak > 1e-3, "audio should not be silent");
        assert!(
            high_peak > low_peak * 1.5,
            "higher target should raise audio peak: {low_peak} vs {high_peak}"
        );
    }

    #[test]
    fn fm_chain_output_is_invariant_to_batch_target() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping FM batch-target invariance test");
            return;
        }
        let (device, queue) = gpu().unwrap();
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..6)
            .map(|index| test_chunk(12_000, 0x9e37_79b9u32.wrapping_mul(index as u32 + 1)))
            .collect();
        let parameters = [test_parameters(100e6)];
        let five = run_fm_batches(&device, &queue, &descriptor, &parameters, 5.0, &chunks).unwrap();
        let fifteen =
            run_fm_batches(&device, &queue, &descriptor, &parameters, 15.0, &chunks).unwrap();
        let thirty =
            run_fm_batches(&device, &queue, &descriptor, &parameters, 30.0, &chunks).unwrap();
        let base = &five.outputs[0];
        assert!(!base.iq.is_empty());
        assert_outputs_close(&fifteen.outputs[0], base, "15ms target");
        assert_outputs_close(&thirty.outputs[0], base, "30ms target");
        assert!(
            five.batch_sizes.len() > fifteen.batch_sizes.len(),
            "5ms target should submit more batches than 15ms"
        );
        assert!(
            fifteen.batch_sizes.len() > thirty.batch_sizes.len(),
            "15ms target should submit more batches than 30ms"
        );
        let quantum = fm_stft_fft_size(descriptor.sample_rate) as u64;
        let regular = |sizes: &[u64]| {
            sizes[..sizes.len().saturating_sub(1)]
                .iter()
                .all(|samples| *samples % quantum == 0)
        };
        assert!(regular(&five.batch_sizes));
        assert!(regular(&fifteen.batch_sizes));
        assert!(regular(&thirty.batch_sizes));
    }

    #[test]
    fn fm_composite_output_matches_independent_processors() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping FM composite chain test");
            return;
        }
        let (device, queue) = gpu().unwrap();
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..4)
            .map(|index| test_chunk(12_000, index as u32 * 17 + 3))
            .collect();
        let first = test_parameters(100e6);
        let second = test_parameters(100.05e6);
        let solo_first = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[first.clone()],
            15.0,
            &chunks,
        )
        .unwrap();
        let solo_second = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[second.clone()],
            15.0,
            &chunks,
        )
        .unwrap();
        let composite = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[first, second],
            15.0,
            &chunks,
        )
        .unwrap();
        assert_eq!(composite.outputs.len(), 2);
        assert_outputs_close(&composite.outputs[0], &solo_first.outputs[0], "channel 1");
        assert_outputs_close(&composite.outputs[1], &solo_second.outputs[0], "channel 2");
        assert_eq!(
            composite.stft_passes,
            composite.batch_sizes.len() as u64,
            "one shared STFT pass per submitted batch"
        );
        assert_eq!(composite.submissions, composite.batch_sizes.len() as u64);
    }

    #[test]
    fn out_of_range_target_produces_finite_output() {
        if gpu().is_none() {
            eprintln!("no GPU adapter, skipping FM out-of-range test");
            return;
        }
        let (device, queue) = gpu().unwrap();
        let descriptor = test_descriptor();
        let chunks: Vec<_> = (0..2)
            .map(|index| test_chunk(12_000, index as u32 + 7))
            .collect();
        let result = run_fm_batches(
            &device,
            &queue,
            &descriptor,
            &[test_parameters(1.0e9)],
            15.0,
            &chunks,
        )
        .unwrap();
        let output = &result.outputs[0];
        assert!(
            output
                .iq
                .iter()
                .all(|sample| sample.re.is_finite() && sample.im.is_finite())
        );
        assert!(output.audio.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn fm_transmission_timeline_uses_chunk_durations() {
        let sample_rate = 14_062.5;
        let start = 100.0;
        let mut transmission = DemodTransmission::new(1, "Narrow".into(), start, sample_rate);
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
        assert_eq!(transmission.chunk_at_time(start + 0.5 * first_duration), 0);
        assert_eq!(
            transmission.chunk_at_time(start + first_duration + 0.5 * second_duration),
            1
        );
        assert_eq!(transmission.chunk_start_time(0), start);
        assert!((transmission.chunk_start_time(1) - (start + first_duration)).abs() < 1e-9);
        assert_eq!(
            transmission.chunk_boundary_at_time(start + 0.5 * first_duration),
            1
        );
        assert_eq!(
            transmission.chunk_boundary_at_time(start + first_duration + 0.5 * second_duration),
            2
        );
        assert!(transmission.prune_old_data(start + 0.5 * first_duration));
        assert_eq!(transmission.chunks.start_index(), 0);
        assert!(transmission.prune_old_data(start + first_duration + 0.5 * second_duration));
        assert_eq!(transmission.chunks.start_index(), 1);
        assert!(!transmission.prune_old_data(200.0));
        assert!(transmission.chunks.is_empty());
    }
}
