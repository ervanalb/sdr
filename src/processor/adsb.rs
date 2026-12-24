//! ADS-B receiver processor parameters and pipeline.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, Sender, channel};

use serde::{Deserialize, Serialize};

use crate::batch::{IqFormat, fm_stft_fft_size};
use crate::document::{ClipDescriptor, ClipId};
use crate::id_factory::IdFactory;
use crate::processor::{BatchInput, Processor, ProcessorHistory};
use crate::slice::TypedBufferSlice;
use crate::stages::{
    ComplexPower, CrossCorrelator, Istft, PeakDetector, RealResampler, Slicer, Stft,
    normalized_signal,
};

/// Fixed ADS-B receiver bandwidth, in Hz.
pub const ADSB_BANDWIDTH_HZ: f64 = 2_000_000.0;
/// Default ADS-B receiver center frequency, in Hz.
pub const ADSB_DEFAULT_FREQUENCY_HZ: f64 = 1_090_000_000.0;
/// Default frequency-domain upsampling factor.
pub const ADSB_DEFAULT_UPSAMPLING_FACTOR: u32 = 8;
/// Default preamble correlation threshold.
pub const ADSB_DEFAULT_THRESHOLD: f32 = 1.0;

/// ADSB preamble chips (0.5 us each).
const ADSB_PREAMBLE: &str = "1010000101000000";
/// Number of data bits in a Mode S extended squitter message.
const ADSB_DATA_BITS: usize = 112;
/// Output chunk size of the channel inverse STFT.
const OUTPUT_CHUNK: usize = 1024;
/// Peak indices kept per batch before overrun discards the extras.
const MAX_PEAKS_PER_BATCH: usize = 64;
/// Packet slices kept per batch.
const MAX_PACKETS_PER_BATCH: usize = 32;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AdsbProcessorParameters {
    /// Target center frequency, in Hz.
    pub frequency: f64,
    /// Frequency-domain upsampling factor applied before the inverse STFT.
    pub upsampling_factor: u32,
    /// Threshold applied to the normalized preamble correlation.
    pub threshold: f32,
}

impl Default for AdsbProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: ADSB_DEFAULT_FREQUENCY_HZ,
            upsampling_factor: ADSB_DEFAULT_UPSAMPLING_FACTOR,
            threshold: ADSB_DEFAULT_THRESHOLD,
        }
    }
}

impl AdsbProcessorParameters {
    /// The fixed target bandwidth, in Hz.
    pub fn bandwidth(&self) -> f64 {
        ADSB_BANDWIDTH_HZ
    }

    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> (Box<dyn Processor>, Box<dyn ProcessorHistory>) {
        let (sender, receiver) = channel();
        let processor = Box::new(AdsbProcessor::new(
            self.clone(),
            sender,
            device,
            queue,
            group,
        ));
        let history = Box::new(AdsbHistory::new(receiver));
        (processor, history)
    }

    #[cfg(feature = "ui")]
    pub fn draw_setup(&mut self, ui: &mut egui::Ui) -> bool {
        use crate::ui::frequency_drag_value;

        let mut changed = false;

        ui.label("Frequency:");
        changed |= ui
            .add(frequency_drag_value(
                &mut self.frequency,
                0.0..=f64::MAX,
                None,
            ))
            .changed();

        ui.label("Upsampling Factor:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.upsampling_factor)
                    .speed(1)
                    .range(1..=32),
            )
            .changed();

        ui.label("Threshold:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.threshold)
                    .speed(0.01)
                    .range(0.0..=f32::MAX as f64),
            )
            .changed();

        changed
    }

    /// Apply a channel-plan preset to these parameters.
    ///
    /// `settings` is the plan's type-specific object. Missing fields keep the
    /// ADSB defaults; unknown fields are rejected so a typo is reported instead
    /// of silently ignored. ADS-B has a fixed 2 MHz channel bandwidth.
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
        if (bandwidth - ADSB_BANDWIDTH_HZ).abs() > 1e-6 {
            return Err("ADSB bandwidth is fixed at 2 MHz".to_string());
        }

        let settings: AdsbChannelPresetSettings = if settings.is_null() {
            AdsbChannelPresetSettings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|error| format!("invalid ADSB channel settings: {error}"))?
        };
        if !(1..=32).contains(&settings.upsampling_factor) {
            return Err("ADSB upsampling_factor must be between 1 and 32".to_string());
        }
        if !settings.threshold.is_finite() || settings.threshold < 0.0 {
            return Err("ADSB threshold must be finite and non-negative".to_string());
        }

        self.frequency = frequency;
        self.upsampling_factor = settings.upsampling_factor;
        self.threshold = settings.threshold;
        Ok(())
    }
}

/// Type-specific `channels.json` settings for the ADSB processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AdsbChannelPresetSettings {
    upsampling_factor: u32,
    threshold: f32,
}

impl Default for AdsbChannelPresetSettings {
    fn default() -> Self {
        let defaults = AdsbProcessorParameters::default();
        Self {
            upsampling_factor: defaults.upsampling_factor,
            threshold: defaults.threshold,
        }
    }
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
            StftKind::I8(stft) => stft.scratch_size(chunks),
            StftKind::I16(stft) => stft.scratch_size(chunks),
            StftKind::F32(stft) => stft.scratch_size(chunks),
        }
    }

    fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            StftKind::I8(stft) => stft.reset_state(encoder),
            StftKind::I16(stft) => stft.reset_state(encoder),
            StftKind::F32(stft) => stft.reset_state(encoder),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        device: &wgpu::Device,
        chunk_size: u64,
        input: &wgpu::Buffer,
        chunks: u64,
        output: &wgpu::Buffer,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> crate::Result<()> {
        let frames = 2 * chunks;
        let output_bytes = frames * chunk_size * 8;
        match self {
            StftKind::I8(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            StftKind::I16(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
            StftKind::F32(stft) => stft.encode(
                device,
                TypedBufferSlice::new(
                    input.slice(0..chunks * stft.chunk_bytes()),
                    [chunks, chunk_size, 1],
                )?,
                TypedBufferSlice::new(output.slice(0..output_bytes), [frames, chunk_size, 1])?,
                scratch,
                encoder,
            ),
        }
    }
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn staging_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4).next_multiple_of(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Center frequency of a DC-centered STFT bin, in cycles per sample.
fn fft_bin2freq(fft_size: usize, bin: i64) -> f64 {
    (bin as f64 - (fft_size / 2) as f64) / fft_size as f64
}

/// Nearest DC-centered STFT bin for a normalized frequency.
fn fft_freq2bin(fft_size: usize, freq: f64) -> i64 {
    ((freq * fft_size as f64) + (fft_size / 2) as f64).round() as i64
}

/// Build the raw repeated chip waveform for a bit string.
fn repeated_chips(bits: &str, repeats: usize, target: &mut Vec<f32>) {
    for character in bits.chars() {
        let value = if character == '1' { 1.0 } else { 0.0 };
        for _ in 0..repeats {
            target.push(value);
        }
    }
}

/// Derived ADS-B geometry for one upsampling factor.
struct AdsbGeometry {
    upsampling_factor: u32,
    preamble_len: usize,
    bit_len: usize,
    packet_len: usize,
    decoded_per_packet: usize,
    preamble_signal: Vec<f32>,
    decoder_signal: Vec<f32>,
}

impl AdsbGeometry {
    fn new(parameters: &AdsbProcessorParameters) -> Option<Self> {
        let upsampling_factor = parameters.upsampling_factor;
        if !(1..=32).contains(&upsampling_factor)
            || !parameters.threshold.is_finite()
            || parameters.threshold < 0.0
        {
            return None;
        }
        let upsampling = upsampling_factor as usize;
        let preamble_len = ADSB_PREAMBLE.len() * upsampling;
        let bit_len = 2 * upsampling;
        let packet_len = (ADSB_PREAMBLE.len() + ADSB_DATA_BITS * 2) * upsampling;
        let decoded_per_packet = packet_len / bit_len;

        let mut preamble_raw = Vec::with_capacity(preamble_len);
        repeated_chips(ADSB_PREAMBLE, upsampling, &mut preamble_raw);
        let preamble_signal = normalized_signal(&preamble_raw).ok()?;

        let mut decoder_raw = Vec::with_capacity(bit_len);
        repeated_chips("10", upsampling, &mut decoder_raw);
        let decoder_signal = normalized_signal(&decoder_raw).ok()?;

        Some(Self {
            upsampling_factor,
            preamble_len,
            bit_len,
            packet_len,
            decoded_per_packet,
            preamble_signal,
            decoder_signal,
        })
    }
}

struct PendingBatch {
    input: wgpu::Buffer,
    format: IqFormat,
    chunks: usize,
    reset_front_end: bool,
}

/// One clip's complete ADS-B GPU chain, from shared STFT to decoded bits.
struct AdsbClipChain {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fft_size: usize,
    synthesis_len: usize,
    geometry: AdsbGeometry,

    format: Option<IqFormat>,
    stft: Option<StftKind>,
    stft_output: wgpu::Buffer,
    stft_scratch: wgpu::Buffer,
    allocated_chunks: usize,
    pending: Option<PendingBatch>,

    istft: Istft,
    istft_scratch: [wgpu::Buffer; 2],
    power: ComplexPower,
    resampler: RealResampler,
    correlator: CrossCorrelator,
    peak_detector: PeakDetector,
    slicer: Slicer,
    decoder: CrossCorrelator,

    istft_output: wgpu::Buffer,
    power_output: wgpu::Buffer,
    resampler_output: wgpu::Buffer,
    correlator_output: wgpu::Buffer,
    peak_scratch: [wgpu::Buffer; 2],

    peaks_output: wgpu::Buffer,
    peak_count: wgpu::Buffer,
    slices_output: wgpu::Buffer,
    packet_count: wgpu::Buffer,
    decoder_output: wgpu::Buffer,

    peak_count_staging: wgpu::Buffer,
    packet_count_staging: wgpu::Buffer,
    slices_staging: wgpu::Buffer,
    decoder_staging: wgpu::Buffer,
}

impl AdsbClipChain {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        descriptor: &ClipDescriptor,
        parameters: &AdsbProcessorParameters,
    ) -> Option<Self> {
        let geometry = AdsbGeometry::new(parameters)?;
        let upsampling = geometry.upsampling_factor as usize;
        let fft_size = fm_stft_fft_size(descriptor.sample_rate);
        if !descriptor.sample_rate.is_finite() || descriptor.sample_rate <= 0.0 {
            return None;
        }

        let signal_bin_count_f = fft_size as f64 * ADSB_BANDWIDTH_HZ / descriptor.sample_rate;
        if !signal_bin_count_f.is_finite() {
            return None;
        }
        let signal_bin_count =
            ((signal_bin_count_f / 2.0).max(1.0).ceil() as usize).checked_mul(2)?;
        let synthesis_len = signal_bin_count.checked_mul(upsampling)?;
        let base_pad = synthesis_len
            .checked_sub(signal_bin_count)?
            .checked_div(2)?;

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
            (0, 0, signal_bin_count, 0)
        } else {
            (0, 0, 0, signal_bin_count)
        };
        let left_pad = base_pad.checked_add(missing_low)?;
        let right_pad = base_pad.checked_add(missing_high)?;

        let tuning_error = fft_bin2freq(fft_size, center_bin) * descriptor.sample_rate
            + descriptor.frequency
            - parameters.frequency;
        let output_sample_rate = descriptor.sample_rate * synthesis_len as f64 / fft_size as f64;
        let omega_e = (-tuning_error / output_sample_rate * std::f64::consts::TAU) as f32;

        let istft = Istft::new(
            device,
            start_bin,
            n_bins,
            left_pad,
            right_pad,
            OUTPUT_CHUNK,
            omega_e,
        )
        .ok()?;
        let power = ComplexPower::new(device).ok()?;
        let target_rate = 2_000_000.0 * upsampling as f64;
        let resampler = RealResampler::new(device, output_sample_rate / target_rate).ok()?;
        let correlator = CrossCorrelator::new(device, &geometry.preamble_signal).ok()?;
        let peak_window = geometry.preamble_len;
        let peak_detector = PeakDetector::new(
            device,
            parameters.threshold,
            peak_window,
            geometry.packet_len,
        )
        .ok()?;

        let slice_start = -((geometry.preamble_len - 1) as i32);
        let slice_end = slice_start + geometry.packet_len as i32;
        let offset_range = -((peak_window - 1) as i32)..(i32::MAX / 2);
        let slicer = Slicer::new(device, offset_range, slice_start..slice_end).ok()?;
        let decoder =
            CrossCorrelator::with_decimation(device, &geometry.decoder_signal, true).ok()?;

        let peaks_output = storage_buffer(device, "ADSB peaks", MAX_PEAKS_PER_BATCH as u64 * 4);
        let peak_count = storage_buffer(device, "ADSB peak count", 4);
        let slices_output = storage_buffer(
            device,
            "ADSB packet slices",
            (MAX_PACKETS_PER_BATCH * geometry.packet_len * 4) as u64,
        );
        let packet_count = storage_buffer(device, "ADSB packet count", 4);
        let decoder_output = storage_buffer(
            device,
            "ADSB decoded symbols",
            (MAX_PACKETS_PER_BATCH * geometry.decoded_per_packet * 4) as u64,
        );
        let peak_count_staging = staging_buffer(device, "ADSB peak count staging", 4);
        let packet_count_staging = staging_buffer(device, "ADSB packet count staging", 4);
        let slices_staging = staging_buffer(
            device,
            "ADSB slices staging",
            (MAX_PACKETS_PER_BATCH * geometry.packet_len * 4) as u64,
        );
        let decoder_staging = staging_buffer(
            device,
            "ADSB decoder staging",
            (MAX_PACKETS_PER_BATCH * geometry.decoded_per_packet * 4) as u64,
        );

        let mut chain = Self {
            device: device.clone(),
            queue: queue.clone(),
            fft_size,
            synthesis_len,
            geometry,
            format: None,
            stft: None,
            stft_output: storage_buffer(device, "ADSB shared STFT output", 4),
            stft_scratch: storage_buffer(device, "ADSB shared STFT scratch", 4),
            allocated_chunks: 0,
            pending: None,
            istft,
            istft_scratch: [
                storage_buffer(device, "ADSB ISTFT scratch 0", 4),
                storage_buffer(device, "ADSB ISTFT scratch 1", 4),
            ],
            power,
            resampler,
            correlator,
            peak_detector,
            slicer,
            decoder,
            istft_output: storage_buffer(device, "ADSB ISTFT output", 4),
            power_output: storage_buffer(device, "ADSB power output", 4),
            resampler_output: storage_buffer(device, "ADSB resampled output", 4),
            correlator_output: storage_buffer(device, "ADSB correlator output", 4),
            peak_scratch: [
                storage_buffer(device, "ADSB peak scratch 0", 4),
                storage_buffer(device, "ADSB peak scratch 1", 4),
            ],
            peaks_output,
            peak_count,
            slices_output,
            packet_count,
            decoder_output,
            peak_count_staging,
            packet_count_staging,
            slices_staging,
            decoder_staging,
        };
        chain.reserve(device, 1);
        Some(chain)
    }

    fn reserve(&mut self, device: &wgpu::Device, chunks: usize) {
        let chunks = chunks.max(1);
        if chunks <= self.allocated_chunks {
            return;
        }
        self.allocated_chunks = chunks;

        let synthesis_len = self.synthesis_len;
        let max_istft_rows =
            (chunks as u64 * synthesis_len as u64).div_ceil(OUTPUT_CHUNK as u64) as usize + 4;
        let max_istft_samples = max_istft_rows * OUTPUT_CHUNK;
        let max_resampled = self.resampler.output_len(max_istft_samples as u64) as usize + 32;

        let stft_output_size = 2u64
            .saturating_mul(chunks as u64)
            .saturating_mul(self.fft_size as u64)
            .saturating_mul(8);
        let stft_scratch_size = self
            .stft
            .as_ref()
            .map_or(stft_output_size, |stft| stft.scratch_size(chunks as u64));
        self.stft_output = storage_buffer(device, "ADSB shared STFT output", stft_output_size);
        self.stft_scratch = storage_buffer(device, "ADSB shared STFT scratch", stft_scratch_size);

        let istft_scratch_size = self.istft.scratch_size(2 * chunks as u64);
        self.istft_scratch = std::array::from_fn(|index| {
            storage_buffer(
                device,
                &format!("ADSB ISTFT scratch {index}"),
                istft_scratch_size,
            )
        });
        self.istft_output = storage_buffer(
            device,
            "ADSB ISTFT output",
            max_istft_rows as u64 * OUTPUT_CHUNK as u64 * 8,
        );
        self.power_output =
            storage_buffer(device, "ADSB power output", max_istft_samples as u64 * 4);
        self.resampler_output =
            storage_buffer(device, "ADSB resampled output", max_resampled as u64 * 4);
        self.correlator_output =
            storage_buffer(device, "ADSB correlator output", max_resampled as u64 * 4);
        let [trigger_bytes, offset_bytes] = self.peak_detector.scratch_sizes(max_resampled as u64);
        self.peak_scratch = [
            storage_buffer(device, "ADSB peak scratch 0", trigger_bytes),
            storage_buffer(device, "ADSB peak scratch 1", offset_bytes),
        ];
    }

    fn queue_batch(&mut self, batch: &BatchInput<'_>) {
        let format = batch.format;
        match self.format {
            Some(existing) if existing != format => {
                log::error!("ADSB chain received a different IQ sample format");
                return;
            }
            None => self.format = Some(format),
            _ => {}
        }
        let chunks = usize::try_from(batch.samples / self.fft_size as u64).unwrap_or(usize::MAX);
        if chunks == 0 {
            return;
        }
        if chunks > u32::MAX as usize / 2 {
            log::error!("ADSB chain batch has too many FFT frames: {chunks}");
            return;
        }
        self.pending = Some(PendingBatch {
            input: batch.buffer.clone(),
            format,
            chunks,
            reset_front_end: batch.reset_front_end,
        });
    }

    fn reset_all(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(stft) = &mut self.stft {
            stft.reset_state(encoder);
        }
        self.istft.reset_state(encoder);
        self.resampler.reset_state(encoder);
        self.correlator.reset_state(encoder);
        self.peak_detector.reset_state(encoder);
        self.slicer.reset_state(encoder);
        self.decoder.reset_state(encoder);
    }

    fn flush_batch(&mut self) -> Vec<RawPacket> {
        let Some(pending) = self.pending.take() else {
            return Vec::new();
        };
        if self.stft.is_none() {
            match StftKind::new(&self.device, self.fft_size, pending.format) {
                Ok(stft) => self.stft = Some(stft),
                Err(error) => {
                    log::error!("Could not create ADSB STFT: {error}");
                    return Vec::new();
                }
            }
        }
        let device = self.device.clone();
        self.reserve(&device, pending.chunks);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ADSB composite GPU chain"),
            });
        if pending.reset_front_end {
            self.reset_all(&mut encoder);
        }

        let chunks_u64 = pending.chunks as u64;
        let frames = 2 * chunks_u64;
        let mut stft = self.stft.take().expect("created above");
        let scratch_bytes = stft.scratch_size(chunks_u64);
        let stft_result = stft.encode(
            &self.device,
            self.fft_size as u64,
            &pending.input,
            chunks_u64,
            &self.stft_output,
            self.stft_scratch.slice(0..scratch_bytes),
            &mut encoder,
        );
        self.stft = Some(stft);
        if let Err(error) = stft_result {
            log::error!("ADSB shared STFT encode failed: {error}");
            return Vec::new();
        }

        let istft_rows = self.istft.output_chunks(frames);
        let istft_bytes = istft_rows * OUTPUT_CHUNK as u64 * 8;
        let istft_result = self.istft.encode(
            &self.device,
            TypedBufferSlice::new(
                self.stft_output.slice(0..frames * self.fft_size as u64 * 8),
                [frames, self.fft_size as u64, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.istft_output.slice(0..istft_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )
            .unwrap(),
            [
                self.istft_scratch[0].slice(..),
                self.istft_scratch[1].slice(..),
            ],
            &mut encoder,
        );
        if let Err(error) = istft_result {
            log::error!("ADSB ISTFT encode failed: {error}");
            self.queue.submit([encoder.finish()]);
            return Vec::new();
        }

        if istft_rows == 0 {
            self.queue.submit([encoder.finish()]);
            return Vec::new();
        }

        let power_bytes = istft_rows * OUTPUT_CHUNK as u64 * 4;
        if let Err(error) = self.power.encode(
            &self.device,
            TypedBufferSlice::new(
                self.istft_output.slice(0..istft_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )
            .unwrap(),
            TypedBufferSlice::new(
                self.power_output.slice(0..power_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )
            .unwrap(),
            &mut encoder,
        ) {
            log::error!("ADSB complex power encode failed: {error}");
            self.queue.submit([encoder.finish()]);
            return Vec::new();
        }

        let istft_samples = istft_rows * OUTPUT_CHUNK as u64;
        let resampled_len = self.resampler.output_len(istft_samples);
        let mut decode_bytes = 0u64;
        let mut slices_bytes = 0u64;
        if resampled_len > 0 {
            let resampled_bytes = resampled_len * 4;
            if let Err(error) = self.resampler.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.power_output.slice(0..power_bytes),
                    [istft_rows, OUTPUT_CHUNK as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.resampler_output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap(),
                &mut encoder,
            ) {
                log::error!("ADSB resampler encode failed: {error}");
                self.queue.submit([encoder.finish()]);
                return Vec::new();
            }

            let corr_len = self.correlator.output_len(resampled_len);
            if let Err(error) = self.correlator.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.resampler_output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.correlator_output.slice(0..corr_len * 4),
                    [corr_len, 1, 1],
                )
                .unwrap(),
                &mut encoder,
            ) {
                log::error!("ADSB correlator encode failed: {error}");
                self.queue.submit([encoder.finish()]);
                return Vec::new();
            }

            let peak_scratch_bytes = self.peak_detector.scratch_sizes(corr_len);
            if let Err(error) = self.peak_detector.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.correlator_output.slice(0..corr_len * 4),
                    [corr_len, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.peaks_output.slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                    [MAX_PEAKS_PER_BATCH as u64, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(self.peak_count.slice(..4), [1, 1, 1]).unwrap(),
                [
                    self.peak_scratch[0].slice(0..peak_scratch_bytes[0]),
                    self.peak_scratch[1].slice(0..peak_scratch_bytes[1]),
                ],
                &mut encoder,
            ) {
                log::error!("ADSB peak detector encode failed: {error}");
                self.queue.submit([encoder.finish()]);
                return Vec::new();
            }

            let slices_bytes_expected =
                (MAX_PACKETS_PER_BATCH * self.geometry.packet_len * 4) as u64;
            if let Err(error) = self.slicer.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.resampler_output.slice(0..resampled_bytes),
                    [resampled_len, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.peaks_output.slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                    [MAX_PEAKS_PER_BATCH as u64, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.slices_output.slice(0..slices_bytes_expected),
                    [
                        MAX_PACKETS_PER_BATCH as u64,
                        self.geometry.packet_len as u64,
                        1,
                    ],
                )
                .unwrap(),
                TypedBufferSlice::new(self.packet_count.slice(..4), [1, 1, 1]).unwrap(),
                &mut encoder,
            ) {
                log::error!("ADSB slicer encode failed: {error}");
                self.queue.submit([encoder.finish()]);
                return Vec::new();
            }
            slices_bytes = slices_bytes_expected;

            let decoder_input_elements = (MAX_PACKETS_PER_BATCH * self.geometry.packet_len) as u64;
            let decoded_len = self.decoder.output_len(decoder_input_elements);
            decode_bytes = decoded_len * 4;
            if let Err(error) = self.decoder.encode(
                &self.device,
                TypedBufferSlice::new(
                    self.slices_output.slice(0..slices_bytes),
                    [decoder_input_elements, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    self.decoder_output.slice(0..decode_bytes),
                    [decoded_len, 1, 1],
                )
                .unwrap(),
                &mut encoder,
            ) {
                log::error!("ADSB decoder encode failed: {error}");
                self.queue.submit([encoder.finish()]);
                return Vec::new();
            }
            encoder.copy_buffer_to_buffer(&self.peak_count, 0, &self.peak_count_staging, 0, 4);
            encoder.copy_buffer_to_buffer(&self.packet_count, 0, &self.packet_count_staging, 0, 4);
            encoder.copy_buffer_to_buffer(
                &self.decoder_output,
                0,
                &self.decoder_staging,
                0,
                decode_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.slices_output,
                0,
                &self.slices_staging,
                0,
                slices_bytes,
            );
        }

        self.queue.submit([encoder.finish()]);
        if resampled_len == 0 {
            return Vec::new();
        }
        let buffers: [(&wgpu::Buffer, u64); 4] = [
            (&self.peak_count_staging, 4),
            (&self.packet_count_staging, 4),
            (&self.decoder_staging, decode_bytes),
            (&self.slices_staging, slices_bytes),
        ];
        let data = read_back_buffers(&self.device, &buffers);
        if data.len() != 4 {
            return Vec::new();
        }
        let peak_total = bytemuck::cast_slice::<u8, u32>(&data[0])[0];
        if peak_total as usize > MAX_PEAKS_PER_BATCH {
            log::warn!("ADSB peak detector overflowed its per-batch capacity: {peak_total} peaks");
        }
        let packet_total = bytemuck::cast_slice::<u8, u32>(&data[1])[0];
        let rows = (packet_total as usize).min(MAX_PACKETS_PER_BATCH);
        let decoded_values: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data[2]).to_vec();
        let slice_values: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data[3]).to_vec();
        let symbols_per_packet = self.geometry.decoded_per_packet;
        let preamble_symbols = self.geometry.preamble_len / self.geometry.bit_len;
        let mut packets = Vec::with_capacity(rows);
        for row in 0..rows {
            let sample_start = row * self.geometry.packet_len;
            let samples = slice_values[sample_start..sample_start + self.geometry.packet_len]
                .to_vec()
                .into_boxed_slice();
            let symbol_start = row * symbols_per_packet + preamble_symbols;
            let mut bits = vec![0u8; ADSB_DATA_BITS];
            for (index, bit) in bits.iter_mut().enumerate() {
                let correlation = decoded_values
                    .get(symbol_start + index)
                    .copied()
                    .unwrap_or(0.0);
                *bit = u8::from(correlation > 0.0);
            }
            packets.push(RawPacket {
                samples,
                bits: bits.into_boxed_slice(),
            });
        }
        packets
    }
}

struct RawPacket {
    samples: Box<[f32]>,
    bits: Box<[u8]>,
}

fn read_back_buffers(device: &wgpu::Device, buffers: &[(&wgpu::Buffer, u64)]) -> Vec<Vec<u8>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    for (index, &(buffer, bytes)) in buffers.iter().enumerate() {
        let sender = sender.clone();
        buffer
            .slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send((index, result)).ok();
            });
    }
    drop(sender);
    if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return Vec::new();
    }
    let mut mapped: Vec<Option<Result<(), wgpu::BufferAsyncError>>> = vec![None; buffers.len()];
    for _ in 0..buffers.len() {
        match receiver.recv() {
            Ok((index, result)) => mapped[index] = Some(result),
            Err(_) => break,
        }
    }
    let mut results = Vec::with_capacity(buffers.len());
    for (index, &(buffer, bytes)) in buffers.iter().enumerate() {
        let data = if let Some(Ok(())) = mapped[index].take() {
            let slice = buffer.slice(0..bytes);
            let view = slice.get_mapped_range().expect("readback mapped range");
            let bytes = view.to_vec();
            drop(view);
            buffer.unmap();
            bytes
        } else {
            Vec::new()
        };
        results.push(data);
    }
    results
}

pub struct AdsbProcessor {
    parameters: AdsbProcessorParameters,
    clips: BTreeMap<ClipId, AdsbClipProcessor>,
    sender: Sender<AdsbMessage>,
    packet_id_factory: IdFactory,
    device: wgpu::Device,
    queue: wgpu::Queue,
    _group: crate::processor::ProcessorGroup,
}

struct AdsbClipProcessor {
    clip_id: ClipId,
    clip_name: String,
    chain: AdsbClipChain,
}

impl AdsbProcessor {
    fn new(
        parameters: AdsbProcessorParameters,
        sender: Sender<AdsbMessage>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
    ) -> Self {
        Self {
            parameters,
            clips: BTreeMap::new(),
            sender,
            packet_id_factory: IdFactory::default(),
            device: device.clone(),
            queue: queue.clone(),
            _group: group,
        }
    }
}

impl Processor for AdsbProcessor {
    fn reset(&mut self) {
        self.clips.clear();
        self.sender.send(AdsbMessage::Reset).ok();
    }

    fn reset_clip(&mut self, clip_id: ClipId) {
        self.clips.remove(&clip_id);
        self.sender.send(AdsbMessage::ResetClip(clip_id)).ok();
    }

    fn start_clip(&mut self, clip_id: ClipId, descriptor: &ClipDescriptor) {
        match self.clips.entry(clip_id) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                if let Some(chain) =
                    AdsbClipChain::new(&self.device, &self.queue, descriptor, &self.parameters)
                {
                    entry.insert(AdsbClipProcessor {
                        clip_id,
                        clip_name: descriptor.name.clone(),
                        chain,
                    });
                } else {
                    log::error!(
                        "failed to create GPU state for the ADSB processor on clip {clip_id}"
                    );
                }
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                panic!("start_clip() called with a clip that already exists");
            }
        }
    }

    fn begin_batch(&mut self, clip_id: ClipId, batch: &BatchInput<'_>) {
        if let Some(clip) = self.clips.get_mut(&clip_id) {
            clip.chain.queue_batch(batch);
        }
    }

    fn flush_clip(&mut self, clip_id: ClipId) {
        if let Some(clip) = self.clips.get_mut(&clip_id) {
            let packets = clip.chain.flush_batch();
            for packet in packets {
                let packet_id = self.packet_id_factory.create();
                self.sender
                    .send(AdsbMessage::Packet {
                        packet_id,
                        clip_id: clip.clip_id,
                        clip_name: clip.clip_name.clone(),
                        upsampling_factor: self.parameters.upsampling_factor,
                        samples: packet.samples,
                        bits: packet.bits,
                    })
                    .ok();
            }
        }
    }

    fn end_clip(&mut self, clip_id: ClipId) {
        self.clips.remove(&clip_id);
    }
}

enum AdsbMessage {
    Reset,
    ResetClip(ClipId),
    Packet {
        packet_id: usize,
        clip_id: ClipId,
        clip_name: String,
        upsampling_factor: u32,
        samples: Box<[f32]>,
        bits: Box<[u8]>,
    },
}

pub struct AdsbPacket {
    pub packet_id: usize,
    pub clip_id: ClipId,
    pub clip_name: String,
    pub upsampling_factor: u32,
    pub samples: Box<[f32]>,
    pub bits: Box<[u8]>,
}

impl AdsbPacket {
    /// The 112 decoded bits as a binary string.
    pub fn bit_string(&self) -> String {
        self.bits
            .iter()
            .map(|bit| if *bit != 0 { '1' } else { '0' })
            .collect()
    }

    /// The 112 decoded bits as 28 hexadecimal digits.
    pub fn hex_string(&self) -> String {
        let mut out = String::with_capacity(self.bits.len().div_ceil(4));
        for chunk in self.bits.chunks(4) {
            let mut value = 0u8;
            for bit in chunk {
                value = (value << 1) | u8::from(*bit != 0);
            }
            let digit = match value {
                0..=9 => char::from(b'0' + value),
                10..=15 => char::from(b'A' + value - 10),
                _ => '?',
            };
            out.push(digit);
        }
        out
    }

    /// The expected real power waveform for this packet: the preamble plus
    /// Manchester-encoded data, as 0/1 chips repeated by the upsampling factor.
    pub fn reference_signal(&self) -> Vec<f32> {
        let repeats = self.upsampling_factor.max(1) as usize;
        let mut reference =
            Vec::with_capacity((ADSB_PREAMBLE.len() + self.bits.len() * 2) * repeats);
        repeated_chips(ADSB_PREAMBLE, repeats, &mut reference);
        for bit in &self.bits {
            let chips = if *bit != 0 { "10" } else { "01" };
            repeated_chips(chips, repeats, &mut reference);
        }
        reference
    }
}

pub struct AdsbHistory {
    receiver: Receiver<AdsbMessage>,
    pub packets: BTreeMap<usize, AdsbPacket>,
}

impl AdsbHistory {
    fn new(receiver: Receiver<AdsbMessage>) -> Self {
        Self {
            receiver,
            packets: BTreeMap::new(),
        }
    }
}

impl ProcessorHistory for AdsbHistory {
    fn update(&mut self) {
        for message in self.receiver.try_iter() {
            match message {
                AdsbMessage::Reset => self.packets.clear(),
                AdsbMessage::ResetClip(clip_id) => {
                    self.packets.retain(|_, packet| packet.clip_id != clip_id);
                }
                AdsbMessage::Packet {
                    packet_id,
                    clip_id,
                    clip_name,
                    upsampling_factor,
                    samples,
                    bits,
                } => {
                    self.packets.insert(
                        packet_id,
                        AdsbPacket {
                            packet_id,
                            clip_id,
                            clip_name,
                            upsampling_factor,
                            samples,
                            bits,
                        },
                    );
                }
            }
        }
    }

    fn expire(&mut self, _retain_time: f64) {}

    #[cfg(feature = "ui")]
    fn new_ui(&self) -> Box<dyn crate::processor::ProcessorUi> {
        Box::new(AdsbUi::default())
    }

    fn name(&self) -> &str {
        "ADSB Receiver"
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(feature = "ui")]
#[derive(Default)]
struct AdsbUi {
    selected: Option<usize>,
}

#[cfg(feature = "ui")]
impl crate::processor::ProcessorUi for AdsbUi {
    fn draw_clip(
        &mut self,
        _history: &mut Box<dyn ProcessorHistory>,
        _ui: &mut egui::Ui,
        _figure_painter: &egui::Painter,
        _figure_rect: egui::Rect,
        _viewport: &crate::viewport::Viewport,
        _dt: f64,
        _clip_id: ClipId,
        _clip_response: &mut egui::Response,
        _region_menu: &mut dyn FnMut(&mut egui::Ui, Option<f64>),
    ) {
    }

    fn on_processor_replaced(&mut self) {
        self.selected = None;
    }

    fn draw(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        id: egui::Id,
        _dt: f64,
    ) {
        let history = history
            .as_any_mut()
            .downcast_mut::<AdsbHistory>()
            .expect("AdsbUi should only be used with AdsbHistory");

        if history.packets.is_empty() {
            ui.label("No ADSB packets received.");
            return;
        }

        if self
            .selected
            .is_some_and(|selected| !history.packets.contains_key(&selected))
        {
            self.selected = None;
        }

        egui::ScrollArea::vertical()
            .max_height(300.0)
            .show(ui, |ui| {
                for (&packet_id, packet) in &history.packets {
                    let is_current = self.selected == Some(packet_id);
                    let label = format!(
                        "{} | #{} | {}",
                        packet.clip_name,
                        packet_id,
                        packet.hex_string()
                    );
                    if ui
                        .add(egui::Button::new(label).selected(is_current))
                        .clicked()
                    {
                        self.selected = Some(packet_id);
                    }
                }
            });

        if let Some(packet) = self.selected.and_then(|id| history.packets.get(&id)) {
            ui.separator();
            ui.label(format!("Bits: {}", packet.bit_string()));
            ui.separator();
            let reference = packet.reference_signal();
            let len = packet.samples.len().max(reference.len()).max(1);
            let data_points: Vec<[f64; 2]> = packet
                .samples
                .iter()
                .enumerate()
                .map(|(index, &value)| [index as f64, f64::from(value)])
                .collect();
            let data_min = packet
                .samples
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .fold(f32::INFINITY, f32::min);
            let data_max = packet
                .samples
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
            let (low, high) = if data_min.is_finite() && data_max.is_finite() {
                (data_min, data_max)
            } else {
                (0.0, 1.0)
            };
            let span = (high - low).max(1e-6);
            let reference_points: Vec<[f64; 2]> = reference
                .iter()
                .enumerate()
                .map(|(index, &value)| [index as f64, f64::from(low + value * span)])
                .collect();

            use egui_plot::{Line, Plot, PlotBounds};
            Plot::new(id.with(("adsb_packet", packet.packet_id)))
                .allow_axis_zoom_drag(false)
                .allow_boxed_zoom(false)
                .allow_double_click_reset(false)
                .allow_drag(false)
                .allow_scroll(false)
                .allow_zoom(false)
                .width(ui.available_width().max(200.0))
                .height(220.0)
                .auto_bounds(false)
                .show(ui, |plot_ui| {
                    plot_ui.set_plot_bounds(PlotBounds::from_min_max(
                        [0.0, f64::from(low - 0.1 * span)],
                        [len as f64, f64::from(high + 0.1 * span)],
                    ));
                    plot_ui.line(Line::new("upsampled", data_points));
                    plot_ui.line(Line::new("reference", reference_points));
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_parameters_and_presets_match_the_adsb_band() {
        let parameters = AdsbProcessorParameters::default();
        assert_eq!(parameters.frequency, 1_090_000_000.0);
        assert_eq!(parameters.bandwidth(), 2_000_000.0);
        assert_eq!(parameters.upsampling_factor, 8);
        assert!(parameters.threshold > 0.0);

        let mut preset = AdsbProcessorParameters::default();
        preset
            .apply_channel_preset(
                1_090_000_000.0,
                2_000_000.0,
                &serde_json::json!({ "upsampling_factor": 4, "threshold": 2.5 }),
            )
            .unwrap();
        assert_eq!(preset.upsampling_factor, 4);
        assert_eq!(preset.threshold, 2.5);
        assert!(
            preset
                .apply_channel_preset(1_090_000_000.0, 200_000.0, &serde_json::json!({}))
                .is_err()
        );
        assert!(
            preset
                .apply_channel_preset(
                    1_090_000_000.0,
                    2_000_000.0,
                    &serde_json::json!({ "unknown": 1 }),
                )
                .is_err()
        );
    }

    #[test]
    fn geometry_matches_adsb_symbol_lengths() {
        let geometry = AdsbGeometry::new(&AdsbProcessorParameters::default()).unwrap();
        assert_eq!(geometry.upsampling_factor, 8);
        assert_eq!(geometry.preamble_len, 128);
        assert_eq!(geometry.bit_len, 16);
        assert_eq!(geometry.packet_len, 1920);
        assert_eq!(geometry.decoded_per_packet, 120);
        assert_eq!(geometry.preamble_signal.len(), 128);
        assert_eq!(geometry.decoder_signal.len(), 16);
    }

    #[test]
    fn reference_signal_matches_packet_length_and_bits() {
        let packet = AdsbPacket {
            packet_id: 0,
            clip_id: 0,
            clip_name: "test".into(),
            upsampling_factor: 8,
            samples: Box::new([]),
            bits: (0..ADSB_DATA_BITS).map(|i| u8::from(i % 2 == 0)).collect(),
        };
        let reference = packet.reference_signal();
        assert_eq!(reference.len(), 240 * 8);
        assert_eq!(packet.bits.len(), 112);
        assert_eq!(packet.bit_string().len(), 112);
        assert_eq!(packet.hex_string().len(), 28);
    }

    fn synth_packet_signal(bits: &[u8], clip_sample_rate: f64) -> Vec<f32> {
        // Chip period is 0.5 us; repeat each chip by the clip samples per chip.
        let chip_samples = ((clip_sample_rate * 0.5e-6).round() as usize).max(1);
        let mut chips: Vec<u8> = Vec::new();
        for character in ADSB_PREAMBLE.chars() {
            let chip = u8::from(character == '1');
            chips.extend(std::iter::repeat_n(chip, chip_samples));
        }
        for &bit in bits {
            let (first, second) = if bit != 0 { (1u8, 0u8) } else { (0u8, 1u8) };
            chips.extend(std::iter::repeat_n(first, chip_samples));
            chips.extend(std::iter::repeat_n(second, chip_samples));
        }
        chips.into_iter().map(f32::from).collect()
    }

    #[test]
    fn adsb_chain_decodes_a_synthetic_packet() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping ADSB chain test");
            return;
        };
        let clip_rate = 8_000_000.0;
        let descriptor = ClipDescriptor {
            name: "ADSB test".into(),
            frequency: ADSB_DEFAULT_FREQUENCY_HZ,
            sample_rate: clip_rate,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        };
        let bits: Vec<u8> = (0..ADSB_DATA_BITS)
            .map(|index| u8::from((index * 7 + 3) % 2 == 0))
            .collect();
        let envelope = synth_packet_signal(&bits, clip_rate);
        let packet_offset = 32_000usize;
        let total_samples = 65_536usize;
        let mut envelope_stream = vec![0.0f32; total_samples];
        envelope_stream[packet_offset..packet_offset + envelope.len()].copy_from_slice(&envelope);
        let mut interleaved = Vec::with_capacity(total_samples * 2);
        for value in envelope_stream {
            interleaved.push(value);
            interleaved.push(0.0);
        }

        let parameters = AdsbProcessorParameters::default();
        let (sender, receiver) = channel();
        let mut processor = AdsbProcessor::new(
            parameters,
            sender,
            &device,
            &queue,
            crate::processor::new_processor_group(),
        );
        processor.start_clip(1, &descriptor);

        let batch_samples = 16_384usize;
        let batch_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adsb test batch"),
            size: batch_samples as u64 * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (batch_index, chunk) in interleaved.chunks(batch_samples * 2).enumerate() {
            queue.write_buffer(&batch_buffer, 0, bytemuck::cast_slice(chunk));
            let samples = (chunk.len() / 2) as u64;
            let batch = BatchInput {
                buffer: &batch_buffer,
                format: IqFormat::F32,
                samples,
                start_time: (batch_index * batch_samples) as f64 / clip_rate,
                reset_front_end: false,
            };
            processor.begin_batch(1, &batch);
            processor.flush_clip(1);
        }
        processor.end_clip(1);

        let mut packets = Vec::new();
        for message in receiver.try_iter() {
            if let AdsbMessage::Packet { samples, bits, .. } = message {
                packets.push((samples, bits));
            }
        }
        assert!(!packets.is_empty(), "expected at least one decoded packet");
        let matches = packets.iter().any(|(samples, decoded)| {
            samples.len() == 240 * 8 && decoded.as_ref() == bits.as_slice()
        });
        assert!(
            matches,
            "no decoded packet matched the transmitted bits; decoded {} packets: {:?}",
            packets.len(),
            packets
                .iter()
                .map(|(_, decoded)| decoded
                    .iter()
                    .map(|bit| char::from(b'0' + bit))
                    .collect::<String>())
                .collect::<Vec<_>>()
        );
    }
}
