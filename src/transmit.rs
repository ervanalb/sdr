//! Transmit clip conversion planning and GPU pipeline.
//!
//! The coordinator converts transmit clips into hardware-rate baseband samples
//! through five stages:
//!
//! 1. cubic resampling to the rate implied by the chosen ISTFT bin slice,
//! 2. complex-exponential frequency conversion to align the clip center,
//! 3. a non-power-of-two STFT at the shared target bin width,
//! 4. pasting (and summing) those bins into a large power-of-two ISTFT
//!    spectrum, and
//! 5. the large power-of-two ISTFT at the hardware TX rate.
//!
//! This module computes the conversion parameters from a clip and hardware TX
//! stream (`plan_tx_conversion`) and owns the per-clip streaming stages.

use std::collections::VecDeque;

use num_complex::Complex;
use wgpu::BufferUsages;

use crate::{
    TypedBufferSlice,
    document::ClipData,
    hardware::RawIqSamples,
    stages::{FrequencyShift, Istft, Resampler, SpectrumPaste, Stft},
};

/// Conversion parameters for one transmit clip on one hardware TX channel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TxConversionPlan {
    /// Power-of-two large ISTFT transform length.
    pub istft_size: usize,
    /// Actual bin width of the large ISTFT, in Hz.
    pub bin_width_hz: f64,
    /// Conservative non-power-of-two input STFT width (even).
    pub stft_size: usize,
    /// Destination start bin of the pasted clip spectrum in the large spectrum.
    pub dest_start_bin: usize,
    /// Center bin of the pasted slice in the large DC-centered spectrum.
    pub slice_center_bin: usize,
    /// Baseband center frequency of the slice relative to the hardware TX
    /// channel center, in Hz.
    pub slice_center_frequency_hz: f64,
    /// Intermediate sample rate after arbitrary resampling, in Hz.
    pub resampled_rate: f64,
    /// Resampler output period in input samples (`clip_rate / resampled_rate`).
    pub resample_rate: f64,
    /// Sample-rate error (`resampled_rate - clip_rate`), in Hz.
    pub sample_rate_error_hz: f64,
    /// Residual center-frequency error, in Hz. The resampled clip is mixed by
    /// this frequency before its STFT.
    pub frequency_error_hz: f64,
    /// Angular frequency of the complex exponential, in radians per resampled
    /// sample.
    pub mix_omega: f64,
}

/// Derive the transmit conversion parameters for a clip and hardware TX
/// channel.
///
/// Returns `None` when inputs are non-finite or non-positive, or when no
/// non-empty slice fits in the large ISTFT.
pub(crate) fn plan_tx_conversion(
    clip_frequency: f64,
    clip_sample_rate: f64,
    hardware_frequency: f64,
    hardware_sample_rate: f64,
    target_bin_width_hz: f64,
) -> Option<TxConversionPlan> {
    if !clip_frequency.is_finite()
        || !hardware_frequency.is_finite()
        || !clip_sample_rate.is_finite()
        || clip_sample_rate <= 0.0
        || !hardware_sample_rate.is_finite()
        || hardware_sample_rate <= 0.0
        || !target_bin_width_hz.is_finite()
        || target_bin_width_hz <= 0.0
    {
        return None;
    }
    // The large ISTFT targets the shared target bin width using the smallest
    // power of two at or above hardware_rate / target_bin_width.
    let min_bins = (hardware_sample_rate / target_bin_width_hz).ceil();
    if !min_bins.is_finite() || min_bins > (1usize << (usize::BITS - 1)) as f64 {
        return None;
    }
    let istft_size = (min_bins.max(1.0) as usize).next_power_of_two().max(4);
    let bin_width_hz = hardware_sample_rate / istft_size as f64;
    if !bin_width_hz.is_finite() || bin_width_hz <= 0.0 {
        return None;
    }

    // Conservative slice: cover the clip band plus four guard bins so the
    // residual mix shift below still fits inside the transform, rounded up to
    // an even width so DC sits on an exact bin.
    let exact_bins = clip_sample_rate / bin_width_hz;
    if !exact_bins.is_finite() || exact_bins < 0.0 {
        return None;
    }
    let conservative = (exact_bins.ceil() as usize).saturating_add(4).max(4);
    let stft_size = (conservative + 1) & !1;
    let stft_size = stft_size.clamp(2, istft_size);

    // Place the slice center at the clip's baseband offset relative to the
    // hardware channel center, clamped inside the large spectrum. The pasted
    // slice center must lie an even number of bins from the large ISTFT's DC
    // bin: an odd offset advances consecutive frame phases by an extra half
    // cycle, so adjacent rows cancel during overlap-add. The residual
    // frequency error is mixed into the clip before its STFT.
    let desired_center_baseband = clip_frequency - hardware_frequency;
    let desired_center_f = istft_size as f64 / 2.0 + desired_center_baseband / bin_width_hz;
    if !desired_center_f.is_finite() || desired_center_f.abs() > 1.0e15 {
        return None;
    }
    let half_stft = (stft_size / 2) as i64;
    let min_start = 0i64;
    let max_start = (istft_size - stft_size) as i64;
    let desired_start_f = desired_center_f - half_stft as f64;
    if !desired_start_f.is_finite() || desired_start_f.abs() > 1.0e15 {
        return None;
    }
    let clamped_start = (desired_start_f.round() as i64).clamp(min_start, max_start);
    let required_parity = half_stft.rem_euclid(2);
    let dest_start_bin = if clamped_start.rem_euclid(2) == required_parity {
        clamped_start
    } else {
        let lower = clamped_start - 1;
        let upper = clamped_start + 1;
        let valid = |candidate: i64| candidate >= min_start && candidate <= max_start;
        match (valid(lower), valid(upper)) {
            (true, true) => {
                if (desired_start_f - lower as f64).abs() <= (desired_start_f - upper as f64).abs()
                {
                    lower
                } else {
                    upper
                }
            }
            (true, false) => lower,
            (false, true) => upper,
            (false, false) => clamped_start,
        }
    } as usize;
    let slice_center_bin = dest_start_bin + stft_size / 2;
    let slice_center_frequency_hz =
        (slice_center_bin as f64 - istft_size as f64 / 2.0) * bin_width_hz;

    let frequency_error_hz = desired_center_baseband - slice_center_frequency_hz;
    let resampled_rate = stft_size as f64 * bin_width_hz;
    if !resampled_rate.is_finite() || resampled_rate <= 0.0 {
        return None;
    }
    let resample_rate = clip_sample_rate / resampled_rate;
    if !resample_rate.is_finite() || resample_rate <= 0.0 {
        return None;
    }
    let mix_omega = std::f64::consts::TAU * frequency_error_hz / resampled_rate;
    if !mix_omega.is_finite() {
        return None;
    }

    Some(TxConversionPlan {
        istft_size,
        bin_width_hz,
        stft_size,
        dest_start_bin,
        slice_center_bin,
        slice_center_frequency_hz,
        resampled_rate,
        resample_rate,
        sample_rate_error_hz: resampled_rate - clip_sample_rate,
        frequency_error_hz,
        mix_omega,
    })
}

fn raw_iq_to_cf32(samples: &RawIqSamples) -> Vec<Complex<f32>> {
    match samples {
        RawIqSamples::CS8(samples) => samples
            .iter()
            .map(|sample| Complex::new(f32::from(sample.re) / 128.0, f32::from(sample.im) / 128.0))
            .collect(),
        RawIqSamples::CF32(samples) => samples.to_vec(),
        RawIqSamples::CS16 {
            samples,
            full_scale,
        } => {
            let scale = f64::from(*full_scale);
            let scale = if scale.is_finite() && scale > 0.0 {
                scale
            } else {
                32768.0
            } as f32;
            samples
                .iter()
                .map(|sample| {
                    Complex::new(f32::from(sample.re) / scale, f32::from(sample.im) / scale)
                })
                .collect()
        }
    }
}

fn read_buffer_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<f32>, String> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let size = bytes.max(4).next_multiple_of(4);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tx readback"),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| error.to_string())?;
    rx.recv()
        .map_err(|_| "tx readback callback dropped".to_string())?
        .map_err(|error| error.to_string())?;
    let data = slice
        .get_mapped_range()
        .map_err(|error| error.to_string())?
        .to_vec();
    staging.unmap();
    Ok(bytemuck::cast_slice(&data[..bytes as usize]).to_vec())
}

/// Streaming per-clip pipeline for steps 1-4 of the transmit chain.
pub(crate) struct TxClipProducer {
    plan: TxConversionPlan,
    source_chunks: Vec<crate::document::Chunk>,
    next_source_chunk: usize,
    resampler: Resampler,
    shift: FrequencyShift,
    stft: Stft<f32>,
    paste: SpectrumPaste,
    pending: VecDeque<Complex<f32>>,
    input_finished: bool,
    tail_pairs_remaining: Option<usize>,
    finished: bool,
}

impl TxClipProducer {
    pub(crate) fn new(
        device: &wgpu::Device,
        clip: &ClipData,
        plan: TxConversionPlan,
    ) -> Result<Self, String> {
        let resampler = Resampler::new(device, plan.resample_rate)
            .map_err(|error| format!("tx resampler: {error}"))?;
        let shift = FrequencyShift::new(device, plan.mix_omega)
            .map_err(|error| format!("tx frequency shift: {error}"))?;
        let stft = Stft::<f32>::new(device, plan.stft_size)
            .map_err(|error| format!("tx stft: {error}"))?;
        let paste = SpectrumPaste::new(
            device,
            plan.stft_size,
            plan.istft_size,
            plan.dest_start_bin,
            true,
        )
        .map_err(|error| format!("tx spectrum paste: {error}"))?;
        Ok(Self {
            plan,
            source_chunks: clip.chunks.iter().cloned().collect(),
            next_source_chunk: 0,
            resampler,
            shift,
            stft,
            paste,
            pending: VecDeque::new(),
            input_finished: false,
            tail_pairs_remaining: None,
            finished: false,
        })
    }

    pub(crate) fn finished(&self) -> bool {
        self.finished
    }

    fn feed_resampler(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        samples: &[Complex<f32>],
    ) -> Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        let n = samples.len() as u64;
        let out_len = self.resampler.output_len(n);
        let input_bytes = n * 8;
        let output_bytes = out_len * 8;
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx clip input"),
            size: input_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
        let resampled = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx resampled"),
            size: output_bytes.max(8),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shifted = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx shifted"),
            size: output_bytes.max(8),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        self.resampler
            .encode(
                device,
                TypedBufferSlice::new(input.slice(..), [n, 1, 1])
                    .map_err(|error| error.to_string())?,
                TypedBufferSlice::new(resampled.slice(0..output_bytes), [out_len, 1, 1])
                    .map_err(|error| error.to_string())?,
                &mut encoder,
            )
            .map_err(|error| error.to_string())?;
        if out_len > 0 {
            self.shift
                .encode(
                    device,
                    TypedBufferSlice::new(resampled.slice(0..output_bytes), [out_len, 1, 1])
                        .map_err(|error| error.to_string())?,
                    TypedBufferSlice::new(shifted.slice(0..output_bytes), [out_len, 1, 1])
                        .map_err(|error| error.to_string())?,
                    &mut encoder,
                )
                .map_err(|error| error.to_string())?;
        }
        queue.submit([encoder.finish()]);
        if out_len > 0 {
            let values = read_buffer_f32(device, queue, &shifted, output_bytes)?;
            self.pending.extend(
                bytemuck::cast_slice::<f32, Complex<f32>>(&values)
                    .iter()
                    .copied(),
            );
        }
        Ok(())
    }

    fn flush_resampler(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        let flush_len = self.resampler.flush_len();
        let output_bytes = flush_len * 8;
        let resampled = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx resampler flush"),
            size: output_bytes.max(8),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let shifted = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx shift flush"),
            size: output_bytes.max(8),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        self.resampler
            .flush(
                device,
                TypedBufferSlice::new(resampled.slice(0..output_bytes), [flush_len, 1, 1])
                    .map_err(|error| error.to_string())?,
                &mut encoder,
            )
            .map_err(|error| error.to_string())?;
        if flush_len > 0 {
            self.shift
                .encode(
                    device,
                    TypedBufferSlice::new(resampled.slice(0..output_bytes), [flush_len, 1, 1])
                        .map_err(|error| error.to_string())?,
                    TypedBufferSlice::new(shifted.slice(0..output_bytes), [flush_len, 1, 1])
                        .map_err(|error| error.to_string())?,
                    &mut encoder,
                )
                .map_err(|error| error.to_string())?;
        }
        queue.submit([encoder.finish()]);
        if flush_len > 0 {
            let values = read_buffer_f32(device, queue, &shifted, output_bytes)?;
            self.pending.extend(
                bytemuck::cast_slice::<f32, Complex<f32>>(&values)
                    .iter()
                    .copied(),
            );
        }
        Ok(())
    }

    fn pull_until(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        needed: usize,
    ) -> Result<(), String> {
        while self.pending.len() < needed && !self.input_finished {
            if self.next_source_chunk < self.source_chunks.len() {
                let chunk = self.source_chunks[self.next_source_chunk].clone();
                self.next_source_chunk += 1;
                let raw = chunk.read_samples()?;
                let samples = raw_iq_to_cf32(&raw);
                self.feed_resampler(device, queue, &samples)?;
            } else {
                self.flush_resampler(device, queue)?;
                self.input_finished = true;
            }
        }
        Ok(())
    }

    /// Produce up to `max_pairs` pairs of small STFT rows. Returns the GPU
    /// spectrum buffer shaped `[2 * pairs, stft_size, 1]` and the pair count.
    pub(crate) fn produce_pairs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_pairs: usize,
    ) -> Result<Option<(wgpu::Buffer, usize)>, String> {
        if max_pairs == 0 || self.finished {
            return Ok(None);
        }
        let n = self.plan.stft_size;
        let mut samples = Vec::with_capacity(max_pairs * n);
        let mut pairs = 0usize;
        while pairs < max_pairs {
            if self.pending.len() < n && !self.input_finished {
                self.pull_until(device, queue, n)?;
            }
            if self.pending.len() >= n {
                samples.extend(self.pending.drain(..n));
                pairs += 1;
                continue;
            }
            if !self.pending.is_empty() && self.input_finished {
                let mut chunk: Vec<Complex<f32>> = self.pending.drain(..).collect();
                chunk.resize(n, Complex::new(0.0, 0.0));
                samples.extend(chunk);
                pairs += 1;
                continue;
            }
            if self.pending.is_empty() && self.input_finished {
                let remaining = *self.tail_pairs_remaining.get_or_insert(2);
                if remaining > 0 {
                    *self.tail_pairs_remaining.as_mut().unwrap() = remaining - 1;
                    samples.extend(std::iter::repeat_n(Complex::new(0.0, 0.0), n));
                    pairs += 1;
                    continue;
                }
                self.finished = true;
                break;
            }
            break;
        }
        if pairs == 0 {
            return Ok(None);
        }
        let input_bytes = (samples.len() * 8) as u64;
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx stft input"),
            size: input_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
        let output_size = 2 * pairs as u64 * n as u64 * 8;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx stft output"),
            size: output_size,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_size = self.stft.scratch_size(pairs as u64).max(4);
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx stft scratch"),
            size: scratch_size,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        self.stft
            .encode(
                device,
                TypedBufferSlice::new(input.slice(..), [pairs as u64, n as u64, 1])
                    .map_err(|error| error.to_string())?,
                TypedBufferSlice::new(output.slice(..), [2 * pairs as u64, n as u64, 1])
                    .map_err(|error| error.to_string())?,
                scratch.slice(..),
                &mut encoder,
            )
            .map_err(|error| error.to_string())?;
        queue.submit([encoder.finish()]);
        Ok(Some((output, pairs)))
    }

    /// Paste a produced small-spectrum buffer into the large spectrum at
    /// `dest_row_start`.
    pub(crate) fn paste_into(
        &mut self,
        device: &wgpu::Device,
        small: &wgpu::Buffer,
        pairs: usize,
        large: &wgpu::Buffer,
        large_rows: usize,
        dest_row_start: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), String> {
        let rows = 2 * pairs;
        self.paste
            .encode(
                device,
                TypedBufferSlice::new(
                    small.slice(..),
                    [rows as u64, self.plan.stft_size as u64, 1],
                )
                .map_err(|error| error.to_string())?,
                TypedBufferSlice::new(
                    large.slice(..),
                    [large_rows as u64, self.plan.istft_size as u64, 1],
                )
                .map_err(|error| error.to_string())?,
                dest_row_start,
                encoder,
            )
            .map_err(|error| error.to_string())
    }
}

/// Reusable per-stream large ISTFT stage and its scratch sizing helper.
pub(crate) struct TxIstftStage {
    pub(crate) stage: Istft,
    pub(crate) size: usize,
}

impl TxIstftStage {
    pub(crate) fn new(device: &wgpu::Device, size: usize) -> Result<Self, String> {
        let stage = Istft::new(device, 0, size, 0, 0, size, 0.0)
            .map_err(|error| format!("tx istft: {error}"))?;
        Ok(Self { stage, size })
    }

    /// Run the large ISTFT over `2 * pairs` rows and return the interleaved
    /// complex output samples.
    pub(crate) fn synthesize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spectrum: &wgpu::Buffer,
        pairs: usize,
    ) -> Result<Vec<Complex<f32>>, String> {
        let rows = 2 * pairs;
        let output_size = pairs as u64 * self.size as u64 * 8;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx istft output"),
            size: output_size,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_size = self.stage.scratch_size(rows as u64).max(4);
        let scratch0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx istft scratch 0"),
            size: scratch_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx istft scratch 1"),
            size: scratch_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        self.stage
            .encode(
                device,
                TypedBufferSlice::new(spectrum.slice(..), [rows as u64, self.size as u64, 1])
                    .map_err(|error| error.to_string())?,
                TypedBufferSlice::new(output.slice(..), [pairs as u64, self.size as u64, 1])
                    .map_err(|error| error.to_string())?,
                [scratch0.slice(..), scratch1.slice(..)],
                &mut encoder,
            )
            .map_err(|error| error.to_string())?;
        queue.submit([encoder.finish()]);
        let values = read_buffer_f32(device, queue, &output, output_size)?;
        Ok(bytemuck::cast_slice::<f32, Complex<f32>>(&values).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_targets_the_requested_bin_width_and_aligns_center() {
        let plan = plan_tx_conversion(
            100_100_000.0,
            2_400_000.0,
            100_000_000.0,
            20_000_000.0,
            2_500.0,
        )
        .expect("plan");
        assert!(plan.istft_size.is_power_of_two());
        assert!(plan.bin_width_hz <= 2_500.0 + 1e-9);
        assert_eq!(plan.stft_size % 2, 0);
        assert!(plan.stft_size >= 962);
        assert_eq!(
            plan.resampled_rate,
            plan.stft_size as f64 * plan.bin_width_hz
        );
        assert!((plan.resample_rate - 2_400_000.0 / plan.resampled_rate).abs() < 1e-12);
        // The mix error plus the slice center places the clip exactly at its
        // requested center.
        let achieved = 100_000_000.0 + plan.slice_center_frequency_hz + plan.frequency_error_hz;
        assert!((achieved - 100_100_000.0).abs() < 1e-6);
        assert!(plan.sample_rate_error_hz > 0.0);
    }

    #[test]
    fn plan_rejects_invalid_inputs() {
        assert!(plan_tx_conversion(100e6, 0.0, 100e6, 2e6, 2500.0).is_none());
        assert!(plan_tx_conversion(100e6, 2e6, 100e6, 2e6, 0.0).is_none());
        assert!(plan_tx_conversion(f64::NAN, 2e6, 100e6, 2e6, 2500.0).is_none());
    }

    #[test]
    fn plan_keeps_the_slice_center_on_an_even_bin_offset() {
        for (clip_frequency, clip_rate, hardware_frequency, hardware_rate, target) in [
            (
                100_010_000.0,
                257_812.5,
                100_000_000.0,
                4_000_000.0,
                2_500.0,
            ),
            (100_001_562.5, 48_000.0, 100_000_000.0, 100_000.0, 2_500.0),
            (99_996_093.75, 48_000.0, 100_000_000.0, 100_000.0, 2_500.0),
            (
                100_100_000.0,
                2_400_000.0,
                100_000_000.0,
                20_000_000.0,
                2_500.0,
            ),
        ] {
            let plan = plan_tx_conversion(
                clip_frequency,
                clip_rate,
                hardware_frequency,
                hardware_rate,
                target,
            )
            .expect("plan");
            assert_eq!(
                plan.slice_center_bin % 2,
                0,
                "odd slice center for {clip_frequency} Hz at {hardware_rate} S/s: {plan:?}"
            );
            assert_eq!(plan.stft_size % 2, 0);
            assert!(plan.stft_size >= 4);
            assert!(
                plan.frequency_error_hz.abs() <= plan.bin_width_hz,
                "mix residual {} exceeds one bin {} for {plan:?}",
                plan.frequency_error_hz,
                plan.bin_width_hz
            );
            let achieved =
                hardware_frequency + plan.slice_center_frequency_hz + plan.frequency_error_hz;
            assert!((achieved - clip_frequency).abs() < 1e-6);
        }
    }
}
