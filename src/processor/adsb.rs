//! ADS-B receiver processor parameters and pipeline.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::batch::processor_stft_fft_size;
use crate::document::{ClipDescriptor, ClipId, ProcessorId};
use crate::id_factory::IdFactory;
use crate::processor::adsb_decode::{self, CrcStatus, DecodedPacket, MessageKind};
use crate::processor::clip_chain::{
    self, ChannelId, ClipChain, ReadbackData, ReadbackKind, ReadbackSpec,
};
use crate::processor::{BatchInput, Processor, ProcessorGroup, ProcessorHistory, ProcessorOutput};
use crate::slice::TypedBufferSlice;
use crate::stages::{
    AmDemodulator, CrossCorrelator, Istft, PeakDetector, RealResampler, Slicer, normalized_signal,
};

/// Fixed ADS-B receiver bandwidth, in Hz.
pub const ADSB_BANDWIDTH_HZ: f64 = 2_000_000.0;
/// Default ADS-B receiver center frequency, in Hz.
pub const ADSB_DEFAULT_FREQUENCY_HZ: f64 = 1_090_000_000.0;
/// Default frequency-domain upsampling factor.
pub const ADSB_DEFAULT_UPSAMPLING_FACTOR: u32 = 4;
/// Default preamble correlation threshold, in decibels.
pub const ADSB_DEFAULT_THRESHOLD_DB: f32 = -8.0;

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
/// Full-scale complex power convention `|1 + 1i|^2 = 2`, matching the
/// receive meter's dBFS reference.
const ADSB_FULL_SCALE_POWER: f32 = 2.0;
/// Lowest squelch setting, in dBFS (`10^(-120/10)` linear power fraction).
pub const ADSB_MIN_SQUELCH_DB: f32 = -120.0;
const ADSB_MIN_SQUELCH_FRACTION: f32 = 1e-12;
/// Default squelch linear power fraction, corresponding to -30 dBFS.
const ADSB_DEFAULT_SQUELCH_FRACTION: f32 = 1e-3;

fn default_squelch() -> f32 {
    ADSB_DEFAULT_SQUELCH_FRACTION
}
/// Above this many received packets, packet markers are omitted from the
/// canvas to keep overlay drawing bounded.
#[cfg(feature = "ui")]
const MAX_CANVAS_PACKET_MARKERS: usize = 10_000;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AdsbProcessorParameters {
    /// Target center frequency, in Hz.
    pub frequency: f64,
    /// Frequency-domain upsampling factor applied before the inverse STFT.
    pub upsampling_factor: u32,
    /// Preamble match threshold in decibels: `20 * log10` of the
    /// normalized cross-correlation coefficient threshold.
    pub threshold_db: f32,
    /// Squelch as a linear fraction of full-scale complex power
    /// (`|1 + 1i|^2 = 2`) that, if present on the preamble's 1 chips, meets
    /// the window-energy gate. The setup UI displays this value in dBFS; it
    /// is always active and cannot be disabled.
    #[serde(default = "default_squelch")]
    pub squelch: f32,
}

impl Default for AdsbProcessorParameters {
    fn default() -> Self {
        Self {
            frequency: ADSB_DEFAULT_FREQUENCY_HZ,
            upsampling_factor: ADSB_DEFAULT_UPSAMPLING_FACTOR,
            threshold_db: ADSB_DEFAULT_THRESHOLD_DB,
            squelch: default_squelch(),
        }
    }
}

impl AdsbProcessorParameters {
    /// The fixed target bandwidth, in Hz.
    pub fn bandwidth(&self) -> f64 {
        ADSB_BANDWIDTH_HZ
    }

    /// Minimum correlation window energy derived from the squelch knob.
    ///
    /// The preamble has 16 upsample-factor chips, one quarter of which are
    /// high. A high-chip power fraction `f` corresponds to normalized power
    /// `f * ADSB_FULL_SCALE_POWER`, and the correlator's magnitude input has
    /// energy equal to that power, so the window energy over the high chips is
    /// `(preamble_len / 4) * (f * ADSB_FULL_SCALE_POWER) = preamble_len * f / 2`.
    pub fn min_window_energy(&self) -> f32 {
        let preamble_len = ADSB_PREAMBLE.len() as f32 * self.upsampling_factor as f32;
        let high_samples = preamble_len / 4.0;
        let high_power = self.squelch * ADSB_FULL_SCALE_POWER;
        high_samples * high_power
    }

    pub fn create_processor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: crate::processor::ProcessorGroup,
        target_bin_width_hz: f64,
    ) -> Box<dyn Processor> {
        Box::new(AdsbProcessor::new(
            self.clone(),
            target_bin_width_hz,
            device,
            queue,
            group,
        ))
    }

    pub fn create_history(&self) -> Box<dyn ProcessorHistory> {
        Box::new(AdsbHistory::new(self.frequency, self.bandwidth()))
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

        ui.label("Squelch (dBFS):");
        let mut squelch_db = 10.0 * self.squelch.max(ADSB_MIN_SQUELCH_FRACTION).log10();
        let squelch_response = ui
            .add(
                egui::DragValue::new(&mut squelch_db)
                    .speed(0.1)
                    .range(ADSB_MIN_SQUELCH_DB..=120.0)
                    .suffix(" dB"),
            )
            .on_hover_text(
                "Approximate full-scale power fraction present on the 1 bits, in dBFS \
                 relative to full-scale complex power |1+1i|^2 = 2 (assumes unity \
                 resampling gain).",
            );
        if squelch_response.changed() {
            self.squelch = 10_f32.powf(squelch_db / 10.0);
            changed = true;
        }

        ui.label("Preamble Match Threshold:");
        changed |= ui
            .add(
                egui::DragValue::new(&mut self.threshold_db)
                    .speed(0.1)
                    .range(-120.0..=120.0)
                    .suffix(" dB"),
            )
            .on_hover_text("Normalized cross-correlation coefficient")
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
        if threshold_from_db(settings.threshold_db).is_none() {
            return Err("ADSB threshold_db must be finite and representable".to_string());
        }
        if !settings.squelch.is_finite()
            || settings.squelch <= 0.0
            || !(settings.squelch * settings.squelch).is_finite()
            || (settings.squelch * settings.squelch) <= 0.0
        {
            return Err("ADSB squelch must be finite and positive".to_string());
        }

        self.frequency = frequency;
        self.upsampling_factor = settings.upsampling_factor;
        self.threshold_db = settings.threshold_db;
        self.squelch = settings.squelch;
        Ok(())
    }
}

/// Type-specific `channels.json` settings for the ADSB processor.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AdsbChannelPresetSettings {
    upsampling_factor: u32,
    threshold_db: f32,
    squelch: f32,
}

impl Default for AdsbChannelPresetSettings {
    fn default() -> Self {
        let defaults = AdsbProcessorParameters::default();
        Self {
            upsampling_factor: defaults.upsampling_factor,
            threshold_db: defaults.threshold_db,
            squelch: defaults.squelch,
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

/// Convert a decibel threshold to the linear correlation threshold.
fn threshold_from_db(threshold_db: f32) -> Option<f32> {
    if !threshold_db.is_finite() {
        return None;
    }
    let value = 10f64.powf(f64::from(threshold_db) / 20.0);
    if value.is_finite() && value > 0.0 && value <= f64::from(f32::MAX) {
        Some(value as f32)
    } else {
        None
    }
}

fn decoded_packet_samples(decoded: &DecodedPacket, geometry: &AdsbGeometry) -> usize {
    geometry
        .preamble_len
        .saturating_add(decoded.bit_len.saturating_mul(geometry.bit_len))
        .min(geometry.packet_len)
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
            || threshold_from_db(parameters.threshold_db).is_none()
            || !parameters.squelch.is_finite()
            || parameters.squelch <= 0.0
            || !parameters.min_window_energy().is_finite()
            || parameters.min_window_energy() <= 0.0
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

/// Output sizes of one active ADS-B channel batch.
pub(crate) struct AdsbEncoded {
    decode_bytes: u64,
    slices_bytes: u64,
    resampled_base: u64,
}

/// One clip's ADS-B channel stages and buffers after the shared front-end
/// STFT.
pub(crate) struct AdsbChannelState {
    synthesis_len: usize,
    geometry: AdsbGeometry,
    allocated_chunks: usize,
    target_rate: f64,
    fft_chunk_duration: f64,
    resampled_stream_samples: u64,
    stream_start_time: Option<f64>,
    pending_packet_times: VecDeque<f64>,
    pending_packet_strengths: VecDeque<f32>,

    istft: Istft,
    istft_scratch: [wgpu::Buffer; 2],
    magnitude: AmDemodulator,
    resampler: RealResampler,
    correlator: CrossCorrelator,
    peak_detector: PeakDetector,
    strength_slicer: Slicer,
    slicer: Slicer,
    decoder: CrossCorrelator,

    istft_output: wgpu::Buffer,
    magnitude_output: wgpu::Buffer,
    resampler_output: wgpu::Buffer,
    correlator_output: wgpu::Buffer,
    peak_scratch: [wgpu::Buffer; 2],

    peaks_output: wgpu::Buffer,
    peak_count: wgpu::Buffer,
    strength_output: wgpu::Buffer,
    strength_count: wgpu::Buffer,
    slices_output: wgpu::Buffer,
    packet_count: wgpu::Buffer,
    decoder_output: wgpu::Buffer,

    peak_count_staging: wgpu::Buffer,
    packet_count_staging: wgpu::Buffer,
    peaks_staging: wgpu::Buffer,
    strength_staging: wgpu::Buffer,
    slices_staging: wgpu::Buffer,
    decoder_staging: wgpu::Buffer,

    results: Vec<RawPacket>,
}

impl AdsbChannelState {
    pub(crate) fn new(
        device: &wgpu::Device,
        descriptor: &ClipDescriptor,
        parameters: &AdsbProcessorParameters,
        fft_size: usize,
    ) -> Option<Self> {
        let geometry = AdsbGeometry::new(parameters)?;
        let upsampling = geometry.upsampling_factor as usize;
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
        let magnitude = AmDemodulator::new(device).ok()?;
        let target_rate = 2_000_000.0 * upsampling as f64;
        let resampler = RealResampler::new(device, output_sample_rate / target_rate).ok()?;
        let correlator = CrossCorrelator::with_options(
            device,
            &geometry.preamble_signal,
            false,
            true,
            parameters.min_window_energy(),
        )
        .ok()?;
        let peak_window = geometry.preamble_len;
        let peak_detector = PeakDetector::new(
            device,
            threshold_from_db(parameters.threshold_db)?,
            peak_window,
            geometry.packet_len,
        )
        .ok()?;

        let slice_start = -((geometry.preamble_len - 1) as i32);
        let slice_end = slice_start + geometry.packet_len as i32;
        let offset_range = -((peak_window - 1) as i32)..(i32::MAX / 2);
        let slicer = Slicer::new(device, offset_range.clone(), slice_start..slice_end).ok()?;
        let strength_slicer = Slicer::new(device, offset_range, 0..1).ok()?;
        let decoder =
            CrossCorrelator::with_decimation(device, &geometry.decoder_signal, true).ok()?;

        let peaks_output = storage_buffer(device, "ADSB peaks", MAX_PEAKS_PER_BATCH as u64 * 4);
        let peak_count = storage_buffer(device, "ADSB peak count", 4);
        let strength_output = storage_buffer(
            device,
            "ADSB peak strengths",
            MAX_PEAKS_PER_BATCH as u64 * 4,
        );
        let strength_count = storage_buffer(device, "ADSB strength count", 4);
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
        let peaks_staging =
            staging_buffer(device, "ADSB peaks staging", MAX_PEAKS_PER_BATCH as u64 * 4);
        let strength_staging = staging_buffer(
            device,
            "ADSB strength staging",
            MAX_PEAKS_PER_BATCH as u64 * 4,
        );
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

        let mut channel = Self {
            synthesis_len,
            geometry,
            allocated_chunks: 0,
            target_rate,
            fft_chunk_duration: fft_size as f64 / descriptor.sample_rate,
            resampled_stream_samples: 0,
            stream_start_time: None,
            pending_packet_times: VecDeque::new(),
            pending_packet_strengths: VecDeque::new(),
            istft,
            istft_scratch: [
                storage_buffer(device, "ADSB ISTFT scratch 0", 4),
                storage_buffer(device, "ADSB ISTFT scratch 1", 4),
            ],
            magnitude,
            resampler,
            correlator,
            peak_detector,
            strength_slicer,
            slicer,
            decoder,
            istft_output: storage_buffer(device, "ADSB ISTFT output", 4),
            magnitude_output: storage_buffer(device, "ADSB magnitude output", 4),
            resampler_output: storage_buffer(device, "ADSB resampled output", 4),
            correlator_output: storage_buffer(device, "ADSB correlator output", 4),
            peak_scratch: [
                storage_buffer(device, "ADSB peak scratch 0", 4),
                storage_buffer(device, "ADSB peak scratch 1", 4),
            ],
            peaks_output,
            peak_count,
            strength_output,
            strength_count,
            slices_output,
            packet_count,
            decoder_output,
            peak_count_staging,
            packet_count_staging,
            peaks_staging,
            strength_staging,
            slices_staging,
            decoder_staging,
            results: Vec::new(),
        };
        channel.reserve(device, 1);
        Some(channel)
    }

    pub(crate) fn reserve(&mut self, device: &wgpu::Device, chunks: usize) {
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
        self.magnitude_output = storage_buffer(
            device,
            "ADSB magnitude output",
            max_istft_samples as u64 * 4,
        );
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

    fn reset_stages(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.istft.reset_state(encoder);
        self.resampler.reset_state(encoder);
        self.correlator.reset_state(encoder);
        self.peak_detector.reset_state(encoder);
        self.strength_slicer.reset_state(encoder);
        self.slicer.reset_state(encoder);
        self.decoder.reset_state(encoder);
        self.resampled_stream_samples = 0;
        self.stream_start_time = None;
        self.pending_packet_times.clear();
        self.pending_packet_strengths.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        reset_front_end: bool,
        start_time: f64,
        stft_output: &wgpu::Buffer,
        fft_size: u64,
        frames: u64,
        encoder: &mut wgpu::CommandEncoder,
    ) -> crate::Result<Option<AdsbEncoded>> {
        if reset_front_end {
            self.reset_stages(encoder);
        }
        if self.stream_start_time.is_none() {
            self.stream_start_time = Some(start_time);
        }
        let resampled_base = self.resampled_stream_samples;

        let istft_rows = self.istft.output_chunks(frames);
        let istft_bytes = istft_rows * OUTPUT_CHUNK as u64 * 8;
        self.istft.encode(
            device,
            TypedBufferSlice::new(
                stft_output.slice(0..frames * fft_size * 8),
                [frames, fft_size, 1],
            )?,
            TypedBufferSlice::new(
                self.istft_output.slice(0..istft_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )?,
            [
                self.istft_scratch[0].slice(..),
                self.istft_scratch[1].slice(..),
            ],
            encoder,
        )?;
        if istft_rows == 0 {
            return Ok(None);
        }

        let magnitude_bytes = istft_rows * OUTPUT_CHUNK as u64 * 4;
        self.magnitude.encode(
            device,
            TypedBufferSlice::new(
                self.istft_output.slice(0..istft_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )?,
            TypedBufferSlice::new(
                self.magnitude_output.slice(0..magnitude_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )?,
            encoder,
        )?;

        let istft_samples = istft_rows * OUTPUT_CHUNK as u64;
        let resampled_len = self.resampler.output_len(istft_samples);
        if resampled_len == 0 {
            return Ok(None);
        }
        let resampled_bytes = resampled_len * 4;
        self.resampler.encode(
            device,
            TypedBufferSlice::new(
                self.magnitude_output.slice(0..magnitude_bytes),
                [istft_rows, OUTPUT_CHUNK as u64, 1],
            )?,
            TypedBufferSlice::new(
                self.resampler_output.slice(0..resampled_bytes),
                [resampled_len, 1, 1],
            )?,
            encoder,
        )?;
        self.resampled_stream_samples = self.resampled_stream_samples.saturating_add(resampled_len);

        let corr_len = self.correlator.output_len(resampled_len);
        self.correlator.encode(
            device,
            TypedBufferSlice::new(
                self.resampler_output.slice(0..resampled_bytes),
                [resampled_len, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.correlator_output.slice(0..corr_len * 4),
                [corr_len, 1, 1],
            )?,
            encoder,
        )?;

        let peak_scratch_bytes = self.peak_detector.scratch_sizes(corr_len);
        self.peak_detector.encode(
            device,
            TypedBufferSlice::new(
                self.correlator_output.slice(0..corr_len * 4),
                [corr_len, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.peaks_output.slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                [MAX_PEAKS_PER_BATCH as u64, 1, 1],
            )?,
            TypedBufferSlice::new(self.peak_count.slice(..4), [1, 1, 1])?,
            [
                self.peak_scratch[0].slice(0..peak_scratch_bytes[0]),
                self.peak_scratch[1].slice(0..peak_scratch_bytes[1]),
            ],
            encoder,
        )?;

        self.strength_slicer.encode(
            device,
            TypedBufferSlice::new(
                self.correlator_output.slice(0..corr_len * 4),
                [corr_len, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.peaks_output.slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                [MAX_PEAKS_PER_BATCH as u64, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.strength_output
                    .slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                [MAX_PEAKS_PER_BATCH as u64, 1, 1],
            )?,
            TypedBufferSlice::new(self.strength_count.slice(..4), [1, 1, 1])?,
            encoder,
        )?;

        let slices_bytes = (MAX_PACKETS_PER_BATCH * self.geometry.packet_len * 4) as u64;
        self.slicer.encode(
            device,
            TypedBufferSlice::new(
                self.resampler_output.slice(0..resampled_bytes),
                [resampled_len, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.peaks_output.slice(0..MAX_PEAKS_PER_BATCH as u64 * 4),
                [MAX_PEAKS_PER_BATCH as u64, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.slices_output.slice(0..slices_bytes),
                [
                    MAX_PACKETS_PER_BATCH as u64,
                    self.geometry.packet_len as u64,
                    1,
                ],
            )?,
            TypedBufferSlice::new(self.packet_count.slice(..4), [1, 1, 1])?,
            encoder,
        )?;

        let decoder_input_elements = (MAX_PACKETS_PER_BATCH * self.geometry.packet_len) as u64;
        let decoded_len = self.decoder.output_len(decoder_input_elements);
        let decode_bytes = decoded_len * 4;
        self.decoder.encode(
            device,
            TypedBufferSlice::new(
                self.slices_output.slice(0..slices_bytes),
                [decoder_input_elements, 1, 1],
            )?,
            TypedBufferSlice::new(
                self.decoder_output.slice(0..decode_bytes),
                [decoded_len, 1, 1],
            )?,
            encoder,
        )?;

        encoder.copy_buffer_to_buffer(&self.peak_count, 0, &self.peak_count_staging, 0, 4);
        encoder.copy_buffer_to_buffer(&self.packet_count, 0, &self.packet_count_staging, 0, 4);
        encoder.copy_buffer_to_buffer(
            &self.peaks_output,
            0,
            &self.peaks_staging,
            0,
            MAX_PEAKS_PER_BATCH as u64 * 4,
        );
        encoder.copy_buffer_to_buffer(
            &self.strength_output,
            0,
            &self.strength_staging,
            0,
            MAX_PEAKS_PER_BATCH as u64 * 4,
        );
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
        Ok(Some(AdsbEncoded {
            decode_bytes,
            slices_bytes,
            resampled_base,
        }))
    }

    pub(crate) fn readback_specs(&self, encoded: &AdsbEncoded) -> Vec<ReadbackSpec> {
        vec![
            ReadbackSpec {
                buffer: self.peak_count_staging.clone(),
                bytes: 4,
                kind: ReadbackKind::U32,
            },
            ReadbackSpec {
                buffer: self.packet_count_staging.clone(),
                bytes: 4,
                kind: ReadbackKind::U32,
            },
            ReadbackSpec {
                buffer: self.peaks_staging.clone(),
                bytes: MAX_PEAKS_PER_BATCH as u64 * 4,
                kind: ReadbackKind::U32,
            },
            ReadbackSpec {
                buffer: self.strength_staging.clone(),
                bytes: MAX_PEAKS_PER_BATCH as u64 * 4,
                kind: ReadbackKind::F32,
            },
            ReadbackSpec {
                buffer: self.decoder_staging.clone(),
                bytes: encoded.decode_bytes,
                kind: ReadbackKind::F32,
            },
            ReadbackSpec {
                buffer: self.slices_staging.clone(),
                bytes: encoded.slices_bytes,
                kind: ReadbackKind::F32,
            },
        ]
    }

    pub(crate) fn finish_readback(
        &mut self,
        encoded: &AdsbEncoded,
        data: &mut VecDeque<ReadbackData>,
    ) {
        let peak_total = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_u32)
            .into_u32()
            .first()
            .copied()
            .unwrap_or(0);
        if peak_total as usize > MAX_PEAKS_PER_BATCH {
            log::warn!("ADSB peak detector overflowed its per-batch capacity: {peak_total} peaks");
        }
        let packet_total = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_u32)
            .into_u32()
            .first()
            .copied()
            .unwrap_or(0);
        let peak_offsets = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_u32)
            .into_u32();
        let peak_strengths = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_f32)
            .into_f32();
        let decoded_values = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_f32)
            .into_f32();
        let slice_values = data
            .pop_front()
            .unwrap_or_else(ReadbackData::empty_f32)
            .into_f32();

        let valid_peaks = (peak_total as usize).min(MAX_PEAKS_PER_BATCH);
        let preamble_len = self.geometry.preamble_len as i64;
        let base = encoded.resampled_base as i64;
        let stream_start_time = self.stream_start_time.unwrap_or(0.0);
        for index in 0..valid_peaks {
            let offset = peak_offsets.get(index).copied().unwrap_or(i32::MIN as u32) as i32;
            if offset == i32::MIN {
                break;
            }
            let slice_start = base + i64::from(offset) - (preamble_len - 1);
            let time =
                stream_start_time - self.fft_chunk_duration + slice_start as f64 / self.target_rate;
            self.pending_packet_times.push_back(time);
            self.pending_packet_strengths
                .push_back(peak_strengths.get(index).copied().unwrap_or(0.0));
        }

        let symbols_per_packet = self.geometry.decoded_per_packet;
        let preamble_symbols = self.geometry.preamble_len / self.geometry.bit_len;
        let mut rows = (packet_total as usize).min(MAX_PACKETS_PER_BATCH);
        rows = rows.min(slice_values.len() / self.geometry.packet_len);
        rows = rows.min(decoded_values.len() / symbols_per_packet.max(1));
        for row in 0..rows {
            let sample_start = row * self.geometry.packet_len;
            let symbol_start = row * symbols_per_packet + preamble_symbols;
            let mut bits = vec![0u8; ADSB_DATA_BITS];
            for (index, bit) in bits.iter_mut().enumerate() {
                let correlation = decoded_values
                    .get(symbol_start + index)
                    .copied()
                    .unwrap_or(0.0);
                *bit = u8::from(correlation > 0.0);
            }
            let decoded = adsb_decode::decode_adsb(&bits);
            let bit_len = decoded.bit_len.min(bits.len());
            bits.truncate(bit_len);
            let packet_samples = decoded_packet_samples(&decoded, &self.geometry);
            let sample_end = (sample_start + packet_samples).min(slice_values.len());
            let samples = slice_values[sample_start..sample_end]
                .to_vec()
                .into_boxed_slice();
            let time = self
                .pending_packet_times
                .pop_front()
                .unwrap_or(stream_start_time);
            let strength = self.pending_packet_strengths.pop_front().unwrap_or(0.0);
            let preamble_samples = self.geometry.preamble_len.min(samples.len());
            let window_energy = samples[..preamble_samples]
                .iter()
                .map(|sample| sample * sample)
                .sum();
            self.results.push(RawPacket {
                time,
                strength,
                window_energy,
                decoded,
                samples,
                bits: bits.into_boxed_slice(),
            });
        }
    }

    pub(crate) fn take_results(&mut self) -> Vec<RawPacket> {
        std::mem::take(&mut self.results)
    }
}

pub(crate) struct RawPacket {
    pub(crate) time: f64,
    pub(crate) strength: f32,
    pub(crate) window_energy: f32,
    pub(crate) decoded: DecodedPacket,
    pub(crate) samples: Box<[f32]>,
    pub(crate) bits: Box<[u8]>,
}

pub struct AdsbProcessor {
    parameters: AdsbProcessorParameters,
    target_bin_width_hz: f64,
    clips: BTreeMap<ClipId, AdsbClipProcessor>,
    sender: Sender<AdsbMessage>,
    receiver: Receiver<AdsbMessage>,
    packet_id_factory: IdFactory,
    device: wgpu::Device,
    queue: wgpu::Queue,
    group: ProcessorGroup,
}

struct AdsbClipProcessor {
    clip_id: ClipId,
    clip_name: String,
    group: ProcessorGroup,
    channel_id: ChannelId,
    chain: Arc<Mutex<ClipChain>>,
}

impl Drop for AdsbClipProcessor {
    fn drop(&mut self) {
        clip_chain::unregister_channel(self.group, self.clip_id, self.channel_id);
    }
}

impl AdsbProcessor {
    fn new(
        parameters: AdsbProcessorParameters,
        target_bin_width_hz: f64,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        group: ProcessorGroup,
    ) -> Self {
        let (sender, receiver) = channel();
        Self {
            parameters,
            target_bin_width_hz,
            clips: BTreeMap::new(),
            sender,
            receiver,
            packet_id_factory: IdFactory::default(),
            device: device.clone(),
            queue: queue.clone(),
            group,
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
                let fft_size =
                    processor_stft_fft_size(descriptor.sample_rate, self.target_bin_width_hz);
                let Some(channel) =
                    AdsbChannelState::new(&self.device, descriptor, &self.parameters, fft_size)
                else {
                    log::error!(
                        "failed to create GPU state for the ADSB processor on clip {clip_id}"
                    );
                    return;
                };
                let Some(chain) = clip_chain::clip_chain(
                    &self.device,
                    &self.queue,
                    self.group,
                    clip_id,
                    fft_size,
                ) else {
                    log::error!(
                        "failed to create shared GPU chain for the ADSB processor on clip {clip_id}"
                    );
                    return;
                };
                let channel_id = {
                    let mut chain = chain.lock().unwrap();
                    chain.register_adsb(channel)
                };
                entry.insert(AdsbClipProcessor {
                    clip_id,
                    clip_name: descriptor.name.clone(),
                    group: self.group,
                    channel_id,
                    chain,
                });
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                panic!("start_clip() called with a clip that already exists");
            }
        }
    }

    fn begin_batch(&mut self, clip_id: ClipId, batch: &BatchInput<'_>) {
        if let Some(clip) = self.clips.get_mut(&clip_id) {
            let channel_id = clip.channel_id;
            clip.chain.lock().unwrap().begin_batch(channel_id, batch);
        }
    }

    fn flush_clip(&mut self, clip_id: ClipId) {
        let Some(clip) = self.clips.get_mut(&clip_id) else {
            return;
        };
        let clip_name = clip.clip_name.clone();
        let packets = {
            let mut chain = clip.chain.lock().unwrap();
            chain.flush_batch();
            chain.take_adsb_results(clip.channel_id)
        };
        for packet in packets {
            let packet_id = self.packet_id_factory.create();
            self.sender
                .send(AdsbMessage::Packet {
                    packet_id,
                    clip_id,
                    clip_name: clip_name.clone(),
                    upsampling_factor: self.parameters.upsampling_factor,
                    time: packet.time,
                    strength: packet.strength,
                    window_energy: packet.window_energy,
                    decoded: packet.decoded,
                    samples: packet.samples,
                    bits: packet.bits,
                })
                .ok();
        }
    }

    fn end_clip(&mut self, clip_id: ClipId) {
        self.clips.remove(&clip_id);
    }

    fn take_outputs(&mut self) -> Vec<ProcessorOutput> {
        self.receiver.try_iter().map(ProcessorOutput::new).collect()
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
        time: f64,
        strength: f32,
        window_energy: f32,
        decoded: DecodedPacket,
        samples: Box<[f32]>,
        bits: Box<[u8]>,
    },
}

/// Update derived aircraft state from one ADS-B processor output, returning
/// the output unchanged so the processor history still observes it.
pub(crate) fn ingest_aircraft_output(
    aircraft: &mut crate::aircraft::AircraftState,
    processor_id: ProcessorId,
    output: ProcessorOutput,
) -> ProcessorOutput {
    match output.downcast::<AdsbMessage>() {
        Ok(message) => {
            match &message {
                AdsbMessage::Reset => aircraft.remove_processor(processor_id),
                AdsbMessage::ResetClip(clip_id) => aircraft.remove_clip(*clip_id),
                AdsbMessage::Packet {
                    packet_id,
                    clip_id,
                    time,
                    decoded,
                    ..
                } => aircraft.ingest_packet(processor_id, *clip_id, *packet_id, *time, decoded),
            }
            ProcessorOutput::new(message)
        }
        Err(output) => output,
    }
}

pub struct AdsbPacket {
    pub packet_id: usize,
    pub clip_id: ClipId,
    pub clip_name: String,
    pub upsampling_factor: u32,
    pub time: f64,
    /// Peak cross-correlation value of the preamble match.
    pub strength: f32,
    /// Energy (`sum of squares`) of the correlator window over the preamble.
    pub window_energy: f32,
    /// CPU-decoded Mode S fields and CRC status.
    pub(crate) decoded: DecodedPacket,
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

    /// The expected magnitude waveform for this packet: the preamble plus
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
    pub packets: BTreeMap<usize, AdsbPacket>,
    #[cfg_attr(not(feature = "ui"), allow(dead_code))]
    frequency: f64,
    #[cfg_attr(not(feature = "ui"), allow(dead_code))]
    bandwidth: f64,
}

impl AdsbHistory {
    fn new(frequency: f64, bandwidth: f64) -> Self {
        Self {
            packets: BTreeMap::new(),
            frequency,
            bandwidth,
        }
    }

    /// Drop packets older than `retain_time`; when `active_clips` is given,
    /// leave packets from other clips untouched.
    fn retain_packets_since(&mut self, retain_time: f64, active_clips: Option<&BTreeSet<ClipId>>) {
        self.packets.retain(|_, packet| {
            let recording = active_clips.is_none_or(|active| active.contains(&packet.clip_id));
            !recording || packet.time >= retain_time
        });
    }

    fn apply_message(&mut self, message: AdsbMessage) {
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
                time,
                strength,
                window_energy,
                decoded,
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
                        time,
                        strength,
                        window_energy,
                        decoded,
                        samples,
                        bits,
                    },
                );
            }
        }
    }
}

impl ProcessorHistory for AdsbHistory {
    fn apply_output(&mut self, output: ProcessorOutput) {
        match output.downcast::<AdsbMessage>() {
            Ok(message) => self.apply_message(message),
            Err(_) => log::error!("ADSB history received an unexpected output type"),
        }
    }

    fn clear(&mut self) {
        self.packets.clear();
    }

    fn clear_clip(&mut self, clip_id: ClipId) {
        self.packets.retain(|_, packet| packet.clip_id != clip_id);
    }

    fn expire(&mut self, retain_time: f64) {
        self.retain_packets_since(retain_time, None);
    }

    fn expire_recording_clips(&mut self, retain_time: f64, active_clips: &BTreeSet<ClipId>) {
        self.retain_packets_since(retain_time, Some(active_clips));
    }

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
struct AdsbUi {
    selected: Option<usize>,
    last_plotted_packet: Option<usize>,
    pending_scroll: Option<usize>,
    show_bad_crc: bool,
    visible_kinds: [bool; MessageKind::ALL.len()],
}

#[cfg(feature = "ui")]
impl Default for AdsbUi {
    fn default() -> Self {
        let mut visible_kinds = [true; MessageKind::ALL.len()];
        visible_kinds[MessageKind::UncheckedCrc.index()] = false;
        Self {
            selected: None,
            last_plotted_packet: None,
            pending_scroll: None,
            show_bad_crc: false,
            visible_kinds,
        }
    }
}

#[cfg(feature = "ui")]
fn decoded_field_name(field: &adsb_decode::DecodedField, prefix: &str) -> String {
    if prefix.is_empty() {
        field.label.to_string()
    } else {
        format!("{prefix}:{}", field.label)
    }
}

#[cfg(feature = "ui")]
struct DecodedTableRow {
    name: String,
    bits: usize,
    value: String,
    description: Option<String>,
    invalid: bool,
}

#[cfg(feature = "ui")]
const DECODED_TABLE_PAD_X: f32 = 4.0;
#[cfg(feature = "ui")]
const DECODED_TABLE_PAD_Y: f32 = 2.0;
#[cfg(feature = "ui")]
const DECODED_TABLE_BITS_GAP: f32 = 3.0;
#[cfg(feature = "ui")]
const DECODED_TABLE_BRIGHT_WHITE: egui::Color32 = egui::Color32::WHITE;
#[cfg(feature = "ui")]
const DECODED_TABLE_DIM_WHITE: egui::Color32 = egui::Color32::from_gray(170);

#[cfg(feature = "ui")]
fn draw_decoded_table(
    ui: &egui::Ui,
    rows: &[DecodedTableRow],
    left: f32,
    top: f32,
    width: f32,
) -> f32 {
    let painter = ui.painter();
    let font_id = egui::TextStyle::Body.resolve(ui.style());
    let border = ui.visuals().widgets.noninteractive.bg_stroke;
    let min_row_height = ui.spacing().interact_size.y;
    let error_color = ui.visuals().error_fg_color;

    let mut label_galleys = Vec::with_capacity(rows.len());
    let mut max_label_width = 0.0_f32;
    for row in rows {
        let bits_galley = (row.bits > 0).then(|| {
            painter.layout_no_wrap(
                format!("({}b)", row.bits),
                font_id.clone(),
                DECODED_TABLE_DIM_WHITE,
            )
        });
        let name_galley = painter.layout_no_wrap(
            row.name.clone(),
            font_id.clone(),
            DECODED_TABLE_BRIGHT_WHITE,
        );
        let bits_width = bits_galley.as_ref().map_or(0.0, |galley| galley.size().x);
        let gap = if bits_galley.is_some() {
            DECODED_TABLE_BITS_GAP
        } else {
            0.0
        };
        max_label_width = max_label_width.max(bits_width + gap + name_galley.size().x);
        label_galleys.push((bits_galley, name_galley));
    }
    let label_col_width = (max_label_width + 2.0 * DECODED_TABLE_PAD_X).min(width);
    let value_col_width = (width - label_col_width).max(0.0);
    let value_left = left + label_col_width;
    let wrap_width = (value_col_width - 2.0 * DECODED_TABLE_PAD_X).max(1.0);

    let mut row_top = top;
    for (row, (bits_galley, name_galley)) in rows.iter().zip(label_galleys) {
        let (description_color, value_color) = if row.invalid {
            (error_color, error_color)
        } else if row.description.is_some() {
            (DECODED_TABLE_BRIGHT_WHITE, DECODED_TABLE_DIM_WHITE)
        } else {
            (DECODED_TABLE_BRIGHT_WHITE, DECODED_TABLE_BRIGHT_WHITE)
        };
        let mut job = egui::text::LayoutJob::default();
        job.wrap.max_width = wrap_width;
        let has_value = row.description.is_some() || !row.value.is_empty();
        if has_value {
            if let Some(description) = &row.description {
                job.append(
                    description,
                    0.0,
                    egui::text::TextFormat::simple(font_id.clone(), description_color),
                );
                if !row.value.is_empty() {
                    job.append(
                        &format!(" ({})", row.value),
                        0.0,
                        egui::text::TextFormat::simple(font_id.clone(), value_color),
                    );
                }
            } else {
                job.append(
                    &row.value,
                    0.0,
                    egui::text::TextFormat::simple(font_id.clone(), value_color),
                );
            }
        }
        let value_galley = has_value.then(|| painter.layout_job(job));

        let bits_size = bits_galley
            .as_ref()
            .map_or(egui::Vec2::ZERO, |galley| galley.size());
        let gap = if bits_galley.is_some() {
            DECODED_TABLE_BITS_GAP
        } else {
            0.0
        };
        let name_size = name_galley.size();
        let label_width = bits_size.x + gap + name_size.x;
        let label_x = left + label_col_width - DECODED_TABLE_PAD_X - label_width;
        let label_y = row_top + DECODED_TABLE_PAD_Y;
        if let Some(bits_galley) = bits_galley {
            painter.galley(
                egui::pos2(label_x, label_y),
                bits_galley,
                DECODED_TABLE_DIM_WHITE,
            );
        }
        painter.galley(
            egui::pos2(label_x + bits_size.x + gap, label_y),
            name_galley,
            DECODED_TABLE_BRIGHT_WHITE,
        );

        let value_size = value_galley
            .as_ref()
            .map_or(egui::Vec2::ZERO, |galley| galley.size());
        if let Some(value_galley) = value_galley {
            painter.galley(
                egui::pos2(
                    value_left + DECODED_TABLE_PAD_X,
                    row_top + DECODED_TABLE_PAD_Y,
                ),
                value_galley,
                DECODED_TABLE_BRIGHT_WHITE,
            );
        }

        let left_bottom = row_top + bits_size.y.max(name_size.y) + 2.0 * DECODED_TABLE_PAD_Y;
        let right_bottom = row_top + value_size.y + 2.0 * DECODED_TABLE_PAD_Y;
        let row_bottom = left_bottom.max(right_bottom).max(row_top + min_row_height);
        let row_rect = egui::Rect::from_min_max(
            egui::pos2(left, row_top),
            egui::pos2(left + width, row_bottom),
        );
        painter.rect_stroke(row_rect, 0.0, border, egui::StrokeKind::Inside);
        painter.vline(value_left, row_top..=row_bottom, border);
        row_top = row_bottom;
    }
    row_top - top
}

#[cfg(feature = "ui")]
fn draw_decoded_report(ui: &mut egui::Ui, report: &adsb_decode::DecodedField) {
    let mut rows = Vec::new();
    for child in &report.children {
        if !child.children.is_empty() {
            for descendant in &child.children {
                rows.push(DecodedTableRow {
                    name: decoded_field_name(descendant, child.label),
                    bits: descendant.bits,
                    value: descendant.value.clone(),
                    description: descendant.meaning.clone(),
                    invalid: descendant.invalid,
                });
            }
            continue;
        }
        rows.push(DecodedTableRow {
            name: decoded_field_name(child, ""),
            bits: child.bits,
            value: child.value.clone(),
            description: child.meaning.clone(),
            invalid: child.invalid,
        });
    }
    if rows.is_empty() {
        return;
    }
    let width = ui.available_width().max(1.0);
    let origin = ui.cursor().min;
    let height = draw_decoded_table(ui, &rows, origin.x, origin.y, width);
    ui.allocate_space(egui::vec2(width, height));
}

#[cfg(feature = "ui")]
fn packet_flag_text(packet: &AdsbPacket) -> String {
    let mut label = format!("DF{}", packet.decoded.df);
    if let Some(icao) = packet.decoded.icao {
        label.push_str(&format!(" {icao:06X}"));
    }
    label
}

#[cfg(feature = "ui")]
fn draw_packet_flag(
    painter: &egui::Painter,
    marker_x: f32,
    line_top: f32,
    figure_rect: egui::Rect,
    text: &str,
    fill: egui::Color32,
) {
    let font_id = egui::FontId::proportional(14.0);
    let padding = 4.0;
    let galley = painter.layout_no_wrap(text.to_owned(), font_id.clone(), egui::Color32::BLACK);
    let bar_width = (galley.rect.width() + 2.0 * padding).min(figure_rect.width());
    let bar_left = (marker_x - 0.5 * bar_width).clamp(
        figure_rect.left(),
        (figure_rect.right() - bar_width).max(figure_rect.left()),
    );
    let bar_top = (line_top - crate::ui::CLIP_NAME_BAR_HEIGHT).max(figure_rect.top());
    let bar_rect = egui::Rect::from_min_size(
        egui::pos2(bar_left, bar_top),
        egui::vec2(bar_width, crate::ui::CLIP_NAME_BAR_HEIGHT),
    );
    let visible_rect = bar_rect.intersect(figure_rect);
    if visible_rect.width() <= 0.0 || visible_rect.height() <= 0.0 {
        return;
    }
    painter.rect_filled(visible_rect, 0.0, fill);
    let text_rect = egui::Rect::from_min_max(
        egui::pos2(visible_rect.left() + padding, visible_rect.top()),
        egui::pos2(visible_rect.right() - padding, visible_rect.bottom()),
    );
    crate::ui::paint_elided_text(
        painter,
        text_rect,
        text,
        font_id,
        egui::Color32::BLACK,
        false,
        false,
    );
}

#[cfg(feature = "ui")]
fn packet_title(packet: &AdsbPacket) -> String {
    let mut label = format!("{} | #{}", packet.clip_name, packet.packet_id);
    if let Some(icao) = packet.decoded.icao {
        label.push_str(&format!(" | {icao:06X}"));
    }
    label.push_str(&format!(" | DF{}", packet.decoded.df));
    if !packet.decoded.summary.is_empty() {
        label.push_str(&format!(" | {}", packet.decoded.summary));
    }
    label
}

#[cfg(feature = "ui")]
fn crc_status_color(ui: &egui::Ui, status: CrcStatus) -> egui::Color32 {
    match status {
        CrcStatus::Valid => egui::Color32::WHITE,
        CrcStatus::Invalid => ui.visuals().error_fg_color,
        CrcStatus::Unverified => egui::Color32::from_rgb(190, 160, 40),
    }
}

#[cfg(feature = "ui")]
impl AdsbUi {
    fn packet_visible(&self, packet: &AdsbPacket) -> bool {
        (self.show_bad_crc || packet.decoded.crc_status != CrcStatus::Invalid)
            && self
                .visible_kinds
                .get(packet.decoded.kind.index())
                .copied()
                .unwrap_or(true)
    }
}

#[cfg(feature = "ui")]
impl crate::processor::ProcessorUi for AdsbUi {
    fn draw_clip(
        &mut self,
        history: &mut Box<dyn ProcessorHistory>,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &crate::viewport::Viewport,
        _dt: f64,
        clip_id: ClipId,
        clip_response: &mut egui::Response,
        _region_menu: &mut dyn FnMut(&mut egui::Ui, Option<f64>),
    ) {
        let history = history
            .as_any_mut()
            .downcast_mut::<AdsbHistory>()
            .expect("AdsbUi should only be used with AdsbHistory");
        if history.packets.len() > MAX_CANVAS_PACKET_MARKERS {
            return;
        }
        let freq_min = history.frequency - 0.5 * history.bandwidth;
        let freq_max = history.frequency + 0.5 * history.bandwidth;
        let top = figure_rect.top() + viewport.screen_space_y(freq_max);
        let bottom = figure_rect.top() + viewport.screen_space_y(freq_min);
        let (line_top, line_bottom) = (top.min(bottom), top.max(bottom));
        if !line_top.is_finite()
            || !line_bottom.is_finite()
            || line_bottom <= figure_rect.top()
            || line_top >= figure_rect.bottom()
        {
            return;
        }
        let visible_top = line_top.max(figure_rect.top());
        let visible_bottom = line_bottom.min(figure_rect.bottom());
        for (&packet_id, packet) in &history.packets {
            if packet.clip_id != clip_id || !packet.time.is_finite() || !self.packet_visible(packet)
            {
                continue;
            }
            let x = figure_rect.left() + viewport.screen_space_x(packet.time);
            if !x.is_finite() || x < figure_rect.left() - 4.0 || x > figure_rect.right() + 4.0 {
                continue;
            }
            let selected = self.selected == Some(packet_id);
            let stroke_color = if selected {
                egui::Color32::from_rgb(255, 150, 40)
            } else {
                egui::Color32::WHITE
            };
            figure_painter.line_segment(
                [egui::pos2(x, line_top), egui::pos2(x, line_bottom)],
                egui::Stroke::new(if selected { 2.5 } else { 1.5 }, stroke_color),
            );
            let hit_rect = egui::Rect::from_min_max(
                egui::pos2(x - 4.0, visible_top),
                egui::pos2(x + 4.0, visible_bottom),
            )
            .intersect(figure_rect);
            if hit_rect.width() <= 0.0 || hit_rect.height() <= 0.0 {
                continue;
            }
            let response = ui.interact(
                hit_rect,
                ui.scope_id().with(("adsb_packet_marker", packet_id)),
                egui::Sense::click(),
            );
            if response.clicked() {
                self.selected = Some(packet_id);
                self.pending_scroll = Some(packet_id);
            }
            let is_selected = self.selected == Some(packet_id);
            if is_selected || response.hovered() {
                let fill = if is_selected {
                    egui::Color32::from_rgb(255, 150, 40)
                } else {
                    egui::Color32::WHITE
                };
                let text = packet_flag_text(packet);
                draw_packet_flag(figure_painter, x, line_top, figure_rect, &text, fill);
            }
            *clip_response = clip_response.union(response.clone());
        }
    }

    fn select_packet(
        &mut self,
        history: &mut Box<dyn crate::processor::ProcessorHistory>,
        clip_id: ClipId,
        packet_id: usize,
    ) -> bool {
        let history = history
            .as_any_mut()
            .downcast_mut::<AdsbHistory>()
            .expect("AdsbUi should only be used with AdsbHistory");
        let Some(packet) = history.packets.get(&packet_id) else {
            return false;
        };
        if packet.clip_id != clip_id {
            return false;
        }
        if packet.decoded.crc_status == CrcStatus::Invalid {
            self.show_bad_crc = true;
        }
        if let Some(visible) = self.visible_kinds.get_mut(packet.decoded.kind.index()) {
            *visible = true;
        }
        self.selected = Some(packet_id);
        self.pending_scroll = Some(packet_id);
        true
    }

    fn on_processor_replaced(&mut self) {
        self.selected = None;
        self.last_plotted_packet = None;
        self.pending_scroll = None;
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

        let total_matches = history.packets.len();
        let valid_crc = history
            .packets
            .values()
            .filter(|packet| packet.decoded.crc_status == CrcStatus::Valid)
            .count();
        let bad_crc = history
            .packets
            .values()
            .filter(|packet| packet.decoded.crc_status == CrcStatus::Invalid)
            .count();
        let unverified_crc = total_matches - valid_crc - bad_crc;
        ui.horizontal(|ui| {
            let mut menu_config = egui::menu::MenuConfig::default();
            menu_config.close_behavior = egui::PopupCloseBehavior::CloseOnClickOutside;
            let (filter_response, _) = egui::menu::MenuButton::new("Filter")
                .config(menu_config)
                .ui(ui, |ui| {
                    ui.set_min_width(160.0);
                    for (kind, visible) in
                        MessageKind::ALL.iter().zip(self.visible_kinds.iter_mut())
                    {
                        ui.checkbox(visible, kind.label());
                    }
                    ui.separator();
                    ui.checkbox(&mut self.show_bad_crc, "Show bad CRCs");
                });
            filter_response.on_hover_text("Filter packets by message type and CRC");
            ui.label(format!(
                "{valid_crc} valid CRC, {bad_crc} bad CRC, {unverified_crc} unverified CRC"
            ));
        });

        if total_matches == 0 {
            ui.label("No ADSB packets received.");
            return;
        }

        if self
            .selected
            .is_some_and(|selected| !history.packets.contains_key(&selected))
        {
            self.selected = None;
        }
        if self.selected.is_some_and(|selected| {
            history
                .packets
                .get(&selected)
                .is_some_and(|packet| !self.packet_visible(packet))
        }) {
            self.selected = None;
        }
        if self.selected.is_none() {
            self.last_plotted_packet = None;
            self.pending_scroll = None;
        }

        crate::ui::resizable_processor_list(ui, id.with("packets"), 300.0, |ui| {
            let mut visible_packets = 0usize;
            for (&packet_id, packet) in &history.packets {
                if !self.packet_visible(packet) {
                    continue;
                }
                visible_packets += 1;
                let is_current = self.selected == Some(packet_id);
                let color = crc_status_color(ui, packet.decoded.crc_status);
                let label = egui::RichText::new(packet_title(packet)).color(color);
                let response = ui.add(egui::Button::new(label).selected(is_current).min_size(
                    egui::vec2(ui.available_width(), ui.spacing().interact_size.y),
                ));
                if response.clicked() {
                    self.selected = Some(packet_id);
                }
                if self.pending_scroll == Some(packet_id) {
                    response.scroll_to_me(Some(egui::Align::Center));
                    self.pending_scroll = None;
                }
            }
            if visible_packets == 0 {
                ui.label("No packets match the current filters.");
            }
        });

        if let Some(packet) = self.selected.and_then(|id| history.packets.get(&id)) {
            ui.separator();
            ui.label(
                egui::RichText::new(packet_title(packet))
                    .strong()
                    .color(egui::Color32::WHITE),
            );
            draw_decoded_report(ui, &packet.decoded.report);
            ui.separator();
            let strength_db = if packet.strength > 0.0 {
                format!("{:.1} dB", 20.0 * packet.strength.log10())
            } else {
                "-inf dB".to_string()
            };
            ui.label(format!("Preamble strength: {strength_db}"));
            let window_energy_db = if packet.window_energy > 0.0 {
                format!("{:.1} dB", 10.0 * packet.window_energy.log10())
            } else {
                "-inf dB".to_string()
            };
            ui.label(format!("Window energy: {window_energy_db}"));
            ui.label(format!(
                "Bits: {} Hex: 0x{}",
                packet.bit_string(),
                packet.hex_string()
            ));
            ui.separator();
            let reference = packet.reference_signal();
            let len = packet.samples.len().max(reference.len()).max(1);
            let preamble_samples = ADSB_PREAMBLE.len() * (packet.upsampling_factor.max(1) as usize);
            let data_split = preamble_samples.min(packet.samples.len());
            let reference_split = preamble_samples.min(reference.len());

            let data_preamble_points: Vec<[f64; 2]> = packet.samples[..data_split]
                .iter()
                .enumerate()
                .map(|(index, &value)| [index as f64, f64::from(value)])
                .collect();
            let data_payload_points: Vec<[f64; 2]> = packet.samples[data_split..]
                .iter()
                .enumerate()
                .map(|(index, &value)| [(data_split + index) as f64, f64::from(value)])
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
            let reference_preamble_points: Vec<[f64; 2]> = reference[..reference_split]
                .iter()
                .enumerate()
                .map(|(index, &value)| [index as f64, f64::from(low + value * span)])
                .collect();
            let reference_payload_points: Vec<[f64; 2]> = reference[reference_split..]
                .iter()
                .enumerate()
                .map(|(index, &value)| {
                    [
                        (reference_split + index) as f64,
                        f64::from(low + value * span),
                    ]
                })
                .collect();

            let packet_changed = self.last_plotted_packet != Some(packet.packet_id);
            self.last_plotted_packet = Some(packet.packet_id);

            const PREAMBLE_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
            const DATA_COLOR: egui::Color32 = egui::Color32::from_rgb(80, 170, 255);
            const REFERENCE_PREAMBLE_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 215, 120);
            const REFERENCE_COLOR: egui::Color32 = egui::Color32::from_rgb(110, 220, 130);

            use egui_plot::{Line, Plot, PlotBounds};
            let plot_response = Plot::new(id.with("adsb_packet"))
                .width(ui.available_width().max(200.0))
                .height(220.0)
                .auto_bounds(false)
                .show(ui, |plot_ui| {
                    if packet_changed {
                        plot_ui.set_plot_bounds(PlotBounds::from_min_max(
                            [0.0, f64::from(low - 0.1 * span)],
                            [len as f64, f64::from(high + 0.1 * span)],
                        ));
                    }
                    if !data_preamble_points.is_empty() {
                        plot_ui.line(
                            Line::new("preamble", data_preamble_points)
                                .color(PREAMBLE_COLOR)
                                .width(1.5),
                        );
                    }
                    if !data_payload_points.is_empty() {
                        plot_ui.line(Line::new("data", data_payload_points).color(DATA_COLOR));
                    }
                    if !reference_preamble_points.is_empty() {
                        plot_ui.line(
                            Line::new("reference preamble", reference_preamble_points)
                                .color(REFERENCE_PREAMBLE_COLOR)
                                .width(1.0),
                        );
                    }
                    if !reference_payload_points.is_empty() {
                        plot_ui.line(
                            Line::new("reference data", reference_payload_points)
                                .color(REFERENCE_COLOR)
                                .width(1.0),
                        );
                    }
                });
            if plot_response.response.contains_pointer() {
                ui.input_mut(|input| {
                    input.smooth_scroll_delta = egui::Vec2::ZERO;
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::IqFormat;

    #[test]
    fn default_parameters_and_presets_match_the_adsb_band() {
        let parameters = AdsbProcessorParameters::default();
        assert_eq!(parameters.frequency, 1_090_000_000.0);
        assert_eq!(parameters.bandwidth(), 2_000_000.0);
        assert_eq!(parameters.upsampling_factor, 4);
        assert_eq!(parameters.threshold_db, ADSB_DEFAULT_THRESHOLD_DB);
        assert_eq!(parameters.squelch, ADSB_DEFAULT_SQUELCH_FRACTION);
        assert!((10.0 * parameters.squelch.log10() - (-30.0)).abs() < 1e-4);
        assert!(parameters.min_window_energy() > 0.0);

        let mut preset = AdsbProcessorParameters::default();
        preset
            .apply_channel_preset(
                1_090_000_000.0,
                2_000_000.0,
                &serde_json::json!({
                    "upsampling_factor": 4,
                    "threshold_db": -3.0,
                    "squelch": 0.5,
                }),
            )
            .unwrap();
        assert_eq!(preset.upsampling_factor, 4);
        assert_eq!(preset.threshold_db, -3.0);
        assert_eq!(preset.squelch, 0.5);
        assert_eq!(preset.min_window_energy(), 16.0);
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
        assert!(
            preset
                .apply_channel_preset(
                    1_090_000_000.0,
                    2_000_000.0,
                    &serde_json::json!({ "squelch": -1.0 }),
                )
                .is_err()
        );
        assert!(
            preset
                .apply_channel_preset(
                    1_090_000_000.0,
                    2_000_000.0,
                    &serde_json::json!({ "squelch": 0.0 }),
                )
                .is_err()
        );
    }

    #[test]
    fn squelch_maps_power_fraction_to_window_energy() {
        let mut parameters = AdsbProcessorParameters::default();
        parameters.squelch = 0.25;
        let preamble_len = 16.0 * parameters.upsampling_factor as f32;
        let high_samples = preamble_len / 4.0;
        let high_power = parameters.squelch * 2.0;
        assert_eq!(parameters.min_window_energy(), high_samples * high_power);
        parameters.squelch = ADSB_MIN_SQUELCH_FRACTION;
        assert!(parameters.min_window_energy() > 0.0);
    }

    #[test]
    fn threshold_db_converts_to_linear_threshold() {
        assert_eq!(threshold_from_db(0.0), Some(1.0));
        assert!((threshold_from_db(20.0).unwrap() - 10.0).abs() < 1e-5);
        assert!((threshold_from_db(-20.0).unwrap() - 0.1).abs() < 1e-6);
        assert!(threshold_from_db(f32::NAN).is_none());
        assert!(threshold_from_db(1000.0).is_none());
    }

    #[test]
    fn short_packets_truncate_samples_and_bits() {
        let geometry = AdsbGeometry::new(&AdsbProcessorParameters::default()).unwrap();
        let mut bits = vec![0u8; ADSB_DATA_BITS];
        // DF 11 = 0b01011.
        for index in [1usize, 3, 4] {
            bits[index] = 1;
        }
        let decoded = adsb_decode::decode_adsb(&bits);
        assert_eq!(decoded.df, 11);
        assert_eq!(decoded.bit_len, 56);
        assert_eq!(
            decoded_packet_samples(&decoded, &geometry),
            geometry.preamble_len + 56 * geometry.bit_len
        );
        let packet = AdsbPacket {
            packet_id: 0,
            clip_id: 0,
            clip_name: "test".into(),
            upsampling_factor: ADSB_DEFAULT_UPSAMPLING_FACTOR,
            time: 0.0,
            strength: 0.0,
            window_energy: 0.0,
            decoded,
            samples: Box::new([]),
            bits: bits[..56].to_vec().into_boxed_slice(),
        };
        assert_eq!(packet.bit_string().len(), 56);
        assert_eq!(
            packet.reference_signal().len(),
            geometry.preamble_len + 56 * geometry.bit_len
        );
    }

    #[test]
    fn geometry_matches_adsb_symbol_lengths() {
        let geometry = AdsbGeometry::new(&AdsbProcessorParameters::default()).unwrap();
        assert_eq!(geometry.upsampling_factor, 4);
        assert_eq!(geometry.preamble_len, 64);
        assert_eq!(geometry.bit_len, 8);
        assert_eq!(geometry.packet_len, 960);
        assert_eq!(geometry.decoded_per_packet, 120);
        assert_eq!(geometry.preamble_signal.len(), 64);
        assert_eq!(geometry.decoder_signal.len(), 8);
    }

    #[test]
    fn reference_signal_matches_packet_length_and_bits() {
        let packet = AdsbPacket {
            packet_id: 0,
            clip_id: 0,
            clip_name: "test".into(),
            upsampling_factor: ADSB_DEFAULT_UPSAMPLING_FACTOR,
            time: 0.0,
            strength: 0.0,
            window_energy: 0.0,
            decoded: DecodedPacket {
                df: 0,
                df_name: "Unknown",
                bit_len: 112,
                crc_status: CrcStatus::Unverified,
                parity: 0,
                crc_remainder: 0,
                icao: None,
                kind: MessageKind::UncheckedCrc,
                header_capability: None,
                payload: None,
                summary: String::new(),
                report: adsb_decode::DecodedField::new("Report", 0, ""),
            },
            samples: Box::new([]),
            bits: (0..ADSB_DATA_BITS).map(|i| u8::from(i % 2 == 0)).collect(),
        };
        let reference = packet.reference_signal();
        assert_eq!(
            reference.len(),
            240 * ADSB_DEFAULT_UPSAMPLING_FACTOR as usize
        );
        assert_eq!(packet.bits.len(), 112);
        assert_eq!(packet.bit_string().len(), 112);
        assert_eq!(packet.hex_string().len(), 28);
    }

    fn history_packet(packet_id: usize, clip_id: ClipId, time: f64) -> AdsbMessage {
        let bits = vec![0u8; ADSB_DATA_BITS];
        AdsbMessage::Packet {
            packet_id,
            clip_id,
            clip_name: format!("Clip {clip_id}"),
            upsampling_factor: 8,
            time,
            strength: 0.0,
            window_energy: 0.0,
            decoded: adsb_decode::decode_adsb(&bits),
            samples: Box::new([]),
            bits: bits.into_boxed_slice(),
        }
    }

    #[test]
    fn aircraft_state_ingests_outputs_and_clears_on_processor_removal() {
        let mut decoded_bits = Vec::new();
        let hex = "8D4840D6202CC371C32CE0576098";
        for character in hex.chars() {
            let value = character.to_digit(16).unwrap() as u8;
            for shift in (0..4).rev() {
                decoded_bits.push((value >> shift) & 1);
            }
        }
        let decoded = adsb_decode::decode_adsb(&decoded_bits);
        let parameters = crate::processor::ProcessorParameters {
            name: String::new(),
            enabled: true,
            specific_parameters: crate::processor::SpecificProcessorParameters::Adsb(
                AdsbProcessorParameters::default(),
            ),
            associated_clip: None,
            start_time: None,
            end_time: None,
        };
        let mut state = crate::core_state::CoreState::new(u64::MAX);
        let processor_id = state.add_processor(parameters);
        let instance_id = state.histories[&processor_id].instance_id;
        let output = ProcessorOutput::new(AdsbMessage::Packet {
            packet_id: 1,
            clip_id: 4,
            clip_name: "Clip 4".into(),
            upsampling_factor: 8,
            time: 2.0,
            strength: 0.0,
            window_energy: 0.0,
            decoded,
            samples: Box::new([]),
            bits: decoded_bits.into_boxed_slice(),
        });
        assert!(state.apply_processor_outputs(processor_id, instance_id, vec![output]));
        let aircraft = state
            .aircraft
            .get(0x4840D6)
            .expect("ADSB output created the aircraft");
        assert_eq!(aircraft.flight_id_value(), Some("KLM1023"));
        assert!(
            state
                .histories
                .get_mut(&processor_id)
                .unwrap()
                .history
                .as_any_mut()
                .downcast_mut::<AdsbHistory>()
                .is_some()
        );

        state.remove_processor(processor_id);
        assert!(state.aircraft.is_empty());
    }

    #[test]
    fn history_expire_drops_old_packets() {
        let mut history = AdsbHistory::new(ADSB_DEFAULT_FREQUENCY_HZ, ADSB_BANDWIDTH_HZ);
        for (packet_id, clip_id, time) in [
            (1, 10, 1.0),
            (2, 10, 4.0),
            (3, 10, 5.0),
            (4, 10, 9.0),
            (5, 20, 1.0),
            (6, 20, 7.0),
        ] {
            history.apply_output(ProcessorOutput::new(history_packet(
                packet_id, clip_id, time,
            )));
        }

        let active = BTreeSet::from([10]);
        history.expire_recording_clips(4.0, &active);
        assert_eq!(
            history.packets.keys().copied().collect::<Vec<_>>(),
            vec![2, 3, 4, 5, 6],
            "active recording clips drop packets before the retain time; other clips stay"
        );

        history.expire_recording_clips(20.0, &active);
        assert_eq!(
            history.packets.keys().copied().collect::<Vec<_>>(),
            vec![5, 6],
            "an empty active recording clip is fully expired"
        );

        history.expire(6.0);
        assert_eq!(history.packets.keys().copied().collect::<Vec<_>>(), vec![6]);
    }

    fn window_energy_expected(samples: &[f32], preamble_len: usize) -> f32 {
        samples[..preamble_len.min(samples.len())]
            .iter()
            .map(|sample| sample * sample)
            .sum()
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
            direction: crate::document::ClipDirection::Receive,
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
        let mut processor = AdsbProcessor::new(
            parameters,
            crate::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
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
        for message in processor
            .take_outputs()
            .into_iter()
            .filter_map(|output| output.downcast::<AdsbMessage>().ok())
        {
            if let AdsbMessage::Packet {
                samples,
                bits,
                time,
                strength,
                window_energy,
                ..
            } = message
            {
                packets.push((samples, bits, time, strength, window_energy));
            }
        }
        assert!(!packets.is_empty(), "expected at least one decoded packet");
        let geometry = AdsbGeometry::new(&AdsbProcessorParameters::default()).unwrap();
        let template_energy: f32 = geometry.preamble_signal.iter().map(|tap| tap * tap).sum();
        let template_scale = template_energy.sqrt().recip();
        let matches = packets
            .iter()
            .any(|(samples, decoded, time, strength, window_energy)| {
                if samples.len() != 240 * ADSB_DEFAULT_UPSAMPLING_FACTOR as usize
                    || decoded.as_ref() != bits.as_slice()
                    || (time - packet_offset as f64 / clip_rate).abs() >= 1e-4
                {
                    return false;
                }
                let numerator: f32 = geometry
                    .preamble_signal
                    .iter()
                    .zip(samples.iter())
                    .map(|(tap, sample)| tap * template_scale * sample)
                    .sum();
                let expected_window_energy = window_energy_expected(samples, geometry.preamble_len);
                let expected_strength = if expected_window_energy > 0.0 {
                    numerator / expected_window_energy.sqrt()
                } else {
                    0.0
                };
                strength.is_finite()
                    && *strength > threshold_from_db(ADSB_DEFAULT_THRESHOLD_DB).unwrap()
                    && (*strength - expected_strength).abs()
                        <= 1e-2 * expected_strength.abs().max(1e-3)
                    && (*window_energy - expected_window_energy).abs()
                        <= 1e-2 * expected_window_energy.abs().max(1e-3)
            });
        assert!(
            matches,
            "no decoded packet matched the transmitted bits; decoded {} packets: {:?}",
            packets.len(),
            packets
                .iter()
                .map(|(_, decoded, _, _, _)| decoded
                    .iter()
                    .map(|bit| char::from(b'0' + bit))
                    .collect::<String>())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn adsb_and_demod_share_one_front_end_stft() {
        use super::super::demod::{
            DemodChannelParameters, DemodMessage, DemodProcessor, DemodulatorSpec,
        };
        use crate::processor::clip_chain::clip_chains;
        use crate::processor::new_processor_group;

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping ADSB shared STFT test");
            return;
        };
        let clip_rate = 8_000_000.0;
        let descriptor = ClipDescriptor {
            name: "Shared chain test".into(),
            direction: crate::document::ClipDirection::Receive,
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

        let group = new_processor_group();
        let mut adsb = AdsbProcessor::new(
            AdsbProcessorParameters::default(),
            crate::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
            &device,
            &queue,
            group,
        );
        let mut fm = DemodProcessor::new(
            &DemodChannelParameters {
                frequency: ADSB_DEFAULT_FREQUENCY_HZ,
                bandwidth: 200e3,
                squelch_db: -200.0,
                squelch_hysteresis_db: 0.0,
                demodulator: DemodulatorSpec::Fm {
                    omega_max: std::f32::consts::PI,
                },
                gain: None,
            },
            crate::preferences::DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
            &device,
            &queue,
            group,
        );
        adsb.start_clip(1, &descriptor);
        fm.start_clip(1, &descriptor);

        let batch_samples = 16_384usize;
        let batch_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shared chain test batch"),
            size: batch_samples as u64 * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_count = interleaved.len() / (batch_samples * 2);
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
            adsb.begin_batch(1, &batch);
            fm.begin_batch(1, &batch);
            adsb.flush_clip(1);
            fm.flush_clip(1);
        }

        let (stft_passes, submissions) = {
            let chains = clip_chains().lock().unwrap();
            let chain = chains.get(&(group, 1)).and_then(std::sync::Weak::upgrade);
            chain.map_or((0, 0), |chain| {
                let chain = chain.lock().unwrap();
                (chain.stft_passes, chain.submissions)
            })
        };
        assert_eq!(stft_passes, batch_count as u64);
        assert_eq!(submissions, batch_count as u64);

        let mut decoded_match = false;
        for message in adsb
            .take_outputs()
            .into_iter()
            .filter_map(|output| output.downcast::<AdsbMessage>().ok())
        {
            if let AdsbMessage::Packet {
                samples,
                bits: decoded,
                ..
            } = message
            {
                decoded_match |= samples.len() == 240 * ADSB_DEFAULT_UPSAMPLING_FACTOR as usize
                    && decoded.as_ref() == bits.as_slice();
            }
        }
        assert!(decoded_match, "ADSB packet should still decode");

        let mut fm_started = false;
        let mut fm_chunks = 0usize;
        for message in fm
            .take_outputs()
            .into_iter()
            .filter_map(|output| output.downcast::<DemodMessage>().ok())
        {
            match message {
                DemodMessage::StartTransmission { .. } => fm_started = true,
                DemodMessage::PushChunk { .. } => fm_chunks += 1,
                _ => {}
            }
        }
        assert!(
            fm_started,
            "FM processor should still decode the same batch"
        );
        assert!(fm_chunks > 0);

        adsb.end_clip(1);
        fm.end_clip(1);
    }
}
