//! Transmit clip conversion planning and GPU pipeline.
//!
//! The coordinator converts transmit clips into hardware-rate baseband samples
//! through five GPU steps:
//!
//! 1. decoding the clip's complex storage samples to normalized complex `f32`
//!    and cubic resampling to the rate implied by the chosen ISTFT bin slice,
//! 2. complex-exponential frequency conversion to align the clip center,
//! 3. a non-power-of-two STFT at the shared target bin width,
//! 4. pasting (and summing) those bins into a large power-of-two ISTFT
//!    spectrum, and
//! 5. the large power-of-two ISTFT at the hardware TX rate.
//!
//! Steps 1-3 run through the streaming [`TxConverter`] stage and [`Stft`];
//! source chunks, resampled and shifted samples, framed STFT input, and the
//! small and large spectra stay in GPU buffers throughout. Host memory is used
//! only for the final ISTFT output packet handoff. This module computes the
//! conversion parameters from a clip and hardware TX stream
//! (`plan_tx_conversion`) and owns the per-clip streaming stages.

use num_complex::Complex;
use wgpu::{BufferUsages, CommandEncoder};

use crate::{
    TypedBufferSlice,
    batch::IqFormat,
    document::{Chunk, ClipData},
    stages::{Istft, SpectrumPaste, Stft, TxConverter},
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

enum TxClipConverter {
    F32(TxConverter<f32>),
    I8(TxConverter<i8>),
    I16(TxConverter<i16>),
}

impl TxClipConverter {
    fn new(
        device: &wgpu::Device,
        format: IqFormat,
        plan: &TxConversionPlan,
    ) -> Result<Self, String> {
        let frame_size = plan.stft_size;
        match format {
            IqFormat::F32 => {
                TxConverter::<f32>::new(device, frame_size, plan.resample_rate, plan.mix_omega)
                    .map(Self::F32)
                    .map_err(|error| format!("tx converter: {error}"))
            }
            IqFormat::Cs8 => {
                TxConverter::<i8>::new(device, frame_size, plan.resample_rate, plan.mix_omega)
                    .map(Self::I8)
                    .map_err(|error| format!("tx converter: {error}"))
            }
            IqFormat::Cs16 { .. } => {
                let scale = format.full_scale();
                let full_scale = if scale.is_finite() && scale > 0.0 {
                    scale
                } else {
                    32768.0
                };
                TxConverter::<i16>::new(
                    device,
                    frame_size,
                    plan.resample_rate,
                    plan.mix_omega,
                    full_scale,
                )
                .map(Self::I16)
                .map_err(|error| format!("tx converter: {error}"))
            }
        }
    }

    fn frame_count(&self, samples: u64) -> u64 {
        match self {
            Self::F32(stage) => stage.frame_count(samples),
            Self::I8(stage) => stage.frame_count(samples),
            Self::I16(stage) => stage.frame_count(samples),
        }
    }

    fn flush_frames(&self) -> u64 {
        match self {
            Self::F32(stage) => stage.flush_frames(),
            Self::I8(stage) => stage.flush_frames(),
            Self::I16(stage) => stage.flush_frames(),
        }
    }

    fn encode_chunk(
        &mut self,
        device: &wgpu::Device,
        chunk: &Chunk,
        sample_offset: usize,
        sample_count: usize,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut CommandEncoder,
    ) -> Result<(), String> {
        let format = chunk.format();
        let bytes_per_sample = format.bytes_per_sample();
        let start_byte = sample_offset
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "tx source sample offset overflow".to_string())?;
        let byte_len = sample_count
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "tx source sample length overflow".to_string())?;
        let end_byte = start_byte
            .checked_add(byte_len)
            .ok_or_else(|| "tx source sample range overflow".to_string())?;
        if end_byte as u64 > chunk.buffer().size() {
            return Err(format!(
                "tx source range {start_byte}..{end_byte} exceeds chunk buffer {}",
                chunk.buffer().size()
            ));
        }
        let slice = chunk.buffer().slice(start_byte as u64..end_byte as u64);
        let shape = [sample_count as u64, 1, 1];
        match (self, format) {
            (Self::F32(stage), IqFormat::F32) => {
                let input = TypedBufferSlice::<Complex<f32>>::new(slice, shape)
                    .map_err(|error| error.to_string())?;
                stage
                    .encode(device, input, output, encoder)
                    .map_err(|error| error.to_string())
            }
            (Self::I8(stage), IqFormat::Cs8) => {
                let input = TypedBufferSlice::<Complex<i8>>::new(slice, shape)
                    .map_err(|error| error.to_string())?;
                stage
                    .encode(device, input, output, encoder)
                    .map_err(|error| error.to_string())
            }
            (Self::I16(stage), IqFormat::Cs16 { .. }) => {
                let input = TypedBufferSlice::<Complex<i16>>::new(slice, shape)
                    .map_err(|error| error.to_string())?;
                stage
                    .encode(device, input, output, encoder)
                    .map_err(|error| error.to_string())
            }
            _ => Err("transmit clip combines different IQ sample formats".to_string()),
        }
    }

    fn flush(
        &mut self,
        device: &wgpu::Device,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut CommandEncoder,
    ) -> Result<(), String> {
        match self {
            Self::F32(stage) => stage.flush(device, output, encoder),
            Self::I8(stage) => stage.flush(device, output, encoder),
            Self::I16(stage) => stage.flush(device, output, encoder),
        }
        .map_err(|error| error.to_string())
    }
}

/// Streaming per-clip pipeline for steps 1-4 of the transmit chain.
///
/// Source clip chunks, the resampled/shifted stream, and the framed STFT rows
/// all stay in GPU memory; the only CPU involvement is recording stages and
/// copying handles.
pub(crate) struct TxClipProducer {
    plan: TxConversionPlan,
    source_chunks: Vec<Chunk>,
    next_source_chunk: usize,
    next_source_sample: usize,
    converter: TxClipConverter,
    stft: Stft<f32>,
    paste: SpectrumPaste,
    input_flushed: bool,
    tail_frames_remaining: usize,
    finished: bool,
}

impl TxClipProducer {
    pub(crate) fn new(
        device: &wgpu::Device,
        clip: &ClipData,
        plan: TxConversionPlan,
    ) -> Result<Self, String> {
        let format = clip
            .chunks
            .iter()
            .next()
            .map(|chunk| chunk.format())
            .unwrap_or(IqFormat::F32);
        let converter = TxClipConverter::new(device, format, &plan)?;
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
            next_source_sample: 0,
            converter,
            stft,
            paste,
            input_flushed: false,
            tail_frames_remaining: 0,
            finished: false,
        })
    }

    pub(crate) fn finished(&self) -> bool {
        self.finished
    }

    fn ensure_frames_capacity(
        device: &wgpu::Device,
        encoder: &mut CommandEncoder,
        frames: &mut wgpu::Buffer,
        capacity_frames: &mut usize,
        frames_so_far: usize,
        needed_frames: usize,
        frame_size: u64,
    ) -> Result<(), String> {
        if needed_frames <= *capacity_frames {
            return Ok(());
        }
        let mut new_capacity = (*capacity_frames).max(1);
        while new_capacity < needed_frames {
            new_capacity = new_capacity
                .checked_mul(2)
                .ok_or_else(|| "tx frame buffer capacity overflow".to_string())?;
        }
        let size = (new_capacity as u64)
            .checked_mul(frame_size)
            .and_then(|samples| samples.checked_mul(8))
            .ok_or_else(|| "tx frame buffer size overflow".to_string())?;
        let new_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx clip frames"),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if frames_so_far > 0 {
            encoder.copy_buffer_to_buffer(
                frames,
                0,
                &new_buffer,
                0,
                frames_so_far as u64 * frame_size * 8,
            );
        }
        *frames = new_buffer;
        *capacity_frames = new_capacity;
        Ok(())
    }

    /// Produce up to `max_pairs` pairs of small STFT rows. All source data,
    /// resampling, shifting, framing, and STFT work stays on the GPU.
    pub(crate) fn produce_pairs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_pairs: usize,
    ) -> Result<Option<(wgpu::Buffer, usize)>, String> {
        if max_pairs == 0 || self.finished {
            return Ok(None);
        }
        let frame_size = self.plan.stft_size as u64;
        let mut capacity_frames = max_pairs;
        let frames_size = (capacity_frames as u64)
            .checked_mul(frame_size)
            .and_then(|samples| samples.checked_mul(8))
            .ok_or_else(|| "tx frame buffer size overflow".to_string())?;
        let mut frames_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx clip frames"),
            size: frames_size.max(8),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("tx clip conversion"),
        });
        let mut frames_so_far = 0usize;

        while frames_so_far < max_pairs && !self.finished {
            if !self.input_flushed {
                let mut consumed_any = false;
                while self.next_source_chunk < self.source_chunks.len() && !consumed_any {
                    let chunk = self.source_chunks[self.next_source_chunk].clone();
                    let remaining = chunk.len().saturating_sub(self.next_source_sample);
                    if remaining == 0 {
                        self.next_source_chunk += 1;
                        self.next_source_sample = 0;
                        continue;
                    }
                    let budget_pairs = (max_pairs - frames_so_far) as u64;
                    let take = if self.converter.frame_count(remaining as u64) <= budget_pairs {
                        remaining
                    } else if self.converter.frame_count(1) > budget_pairs {
                        1
                    } else {
                        let mut lo = 1usize;
                        let mut hi = remaining;
                        while lo < hi {
                            let mid = lo + (hi - lo + 1) / 2;
                            if self.converter.frame_count(mid as u64) <= budget_pairs {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        lo
                    };
                    let frames = self.converter.frame_count(take as u64) as usize;
                    Self::ensure_frames_capacity(
                        device,
                        &mut encoder,
                        &mut frames_buf,
                        &mut capacity_frames,
                        frames_so_far,
                        frames_so_far + frames,
                        frame_size,
                    )?;
                    let base = frames_so_far as u64 * frame_size * 8;
                    let frame_bytes = frames as u64 * frame_size * 8;
                    let output_slice = if frames == 0 {
                        frames_buf.slice(..)
                    } else {
                        frames_buf.slice(base..base + frame_bytes)
                    };
                    let output = TypedBufferSlice::<Complex<f32>>::new(
                        output_slice,
                        [frames as u64, frame_size, 1],
                    )
                    .map_err(|error| error.to_string())?;
                    self.converter.encode_chunk(
                        device,
                        &chunk,
                        self.next_source_sample,
                        take,
                        output,
                        &mut encoder,
                    )?;
                    self.next_source_sample += take;
                    if self.next_source_sample >= chunk.len() {
                        self.next_source_chunk += 1;
                        self.next_source_sample = 0;
                    }
                    frames_so_far += frames;
                    consumed_any = true;
                }
                if consumed_any {
                    continue;
                }
                let flush_frames = self.converter.flush_frames() as usize;
                Self::ensure_frames_capacity(
                    device,
                    &mut encoder,
                    &mut frames_buf,
                    &mut capacity_frames,
                    frames_so_far,
                    frames_so_far + flush_frames,
                    frame_size,
                )?;
                let base = frames_so_far as u64 * frame_size * 8;
                let frame_bytes = flush_frames as u64 * frame_size * 8;
                let output_slice = if flush_frames == 0 {
                    frames_buf.slice(..)
                } else {
                    frames_buf.slice(base..base + frame_bytes)
                };
                let output = TypedBufferSlice::<Complex<f32>>::new(
                    output_slice,
                    [flush_frames as u64, frame_size, 1],
                )
                .map_err(|error| error.to_string())?;
                self.converter.flush(device, output, &mut encoder)?;
                frames_so_far += flush_frames;
                self.input_flushed = true;
                self.tail_frames_remaining = 2;
                continue;
            }
            if self.tail_frames_remaining > 0 {
                let take_tail = self.tail_frames_remaining.min(max_pairs - frames_so_far);
                if take_tail > 0 {
                    Self::ensure_frames_capacity(
                        device,
                        &mut encoder,
                        &mut frames_buf,
                        &mut capacity_frames,
                        frames_so_far,
                        frames_so_far + take_tail,
                        frame_size,
                    )?;
                    let base = frames_so_far as u64 * frame_size * 8;
                    encoder.clear_buffer(
                        &frames_buf,
                        base,
                        Some(take_tail as u64 * frame_size * 8),
                    );
                    frames_so_far += take_tail;
                    self.tail_frames_remaining -= take_tail;
                }
                if self.tail_frames_remaining == 0 {
                    self.finished = true;
                }
                continue;
            }
            self.finished = true;
        }
        let pairs = frames_so_far;
        if pairs == 0 {
            return Ok(None);
        }
        let scratch_size = self.stft.scratch_size(pairs as u64).max(4);
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx stft scratch"),
            size: scratch_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spectrum_size = 2 * pairs as u64 * frame_size * 8;
        let spectrum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx clip spectrum"),
            size: spectrum_size.max(8),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input_slice = frames_buf.slice(0..pairs as u64 * frame_size * 8);
        self.stft
            .encode(
                device,
                TypedBufferSlice::new(input_slice, [pairs as u64, frame_size, 1])
                    .map_err(|error| error.to_string())?,
                TypedBufferSlice::new(spectrum.slice(..), [2 * pairs as u64, frame_size, 1])
                    .map_err(|error| error.to_string())?,
                scratch.slice(..),
                &mut encoder,
            )
            .map_err(|error| error.to_string())?;
        queue.submit([encoder.finish()]);
        Ok(Some((spectrum, pairs)))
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
