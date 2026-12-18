//! Headless spectrogram PNG rendering for a clip.
//!
//! The renderer feeds raw retained IQ chunks through the GPU DSP stages'
//! [`Spectrogram`] and [`SpectrumAverager`] with the clip's baked `fft_size`
//! and `averaging_count`, matching the live pipeline's transforms. Offline
//! export batches whole display rows for simplicity; the live pipeline uses
//! the global processing cadence with a carry buffer for partial rows. The
//! resulting averaged power rows are read back, resampled to the requested
//! image size and painted with the waterfall shader's jet colormap and dB
//! normalization.
//!
//! Rendering is demand-driven: nothing here runs during a core tick. A caller
//! asks for a clip and an output path, and this module computes and writes one
//! PNG.
//!
//! The PNG has time on the horizontal axis and frequency on the vertical axis,
//! matching the waterfall, with MHz and seconds tick labels and a dB colorbar.
//! Text uses a small built-in 5x7 bitmap font so headless rendering needs no
//! font crate.

use crate::document::{Clip, ClipId};
use crate::hardware::RawIqSamples;
use crate::spectrogram_config::{
    ADAPTIVE_DB_CEILING, ADAPTIVE_DB_FLOOR, ADAPTIVE_HIGH_QUANTILE, ADAPTIVE_LOW_QUANTILE,
    ADAPTIVE_QUANTILE_BINS, F32_BYTES, MIN_FFT_SIZE, batch_grouping,
};
use crate::spectrogram_levels::{DEFAULT_MAX_DB, DEFAULT_MIN_DB};
use crate::{Spectrogram, SpectrumAverager, TypedBufferSlice};
use num_complex::Complex;
use std::fmt;
use std::path::{Path, PathBuf};

/// Default output width in pixels when a request omits one.
pub const DEFAULT_WIDTH: u32 = 1024;
/// Default output height in pixels when a request omits one.
pub const DEFAULT_HEIGHT: u32 = 512;

const MAX_DIMENSION: u32 = 16_384;
const MIN_DIMENSION: u32 = 96;
/// Upper bound on the number of spectrogram cells computed for one request.
const MAX_COMPUTED_CELLS: u64 = 1 << 29;
/// Upper bound on samples kept per time-decimated display row set.
const MAX_STORED_ROWS: usize = 4096;

/// A request to render one clip to a PNG.
#[derive(Clone, Debug)]
pub struct PngRenderRequest {
    pub clip_id: ClipId,
    pub output: PathBuf,
    /// Absolute document time range in seconds (`ClipDescriptor::time`).
    pub time_range: Option<(f64, f64)>,
    /// Frequency range in Hz.
    pub frequency_range: Option<(f64, f64)>,
    pub width: u32,
    pub height: u32,
    /// Explicit display range in dB; `None` selects adaptive quantiles.
    pub db_range: Option<(f32, f32)>,
}

/// Metadata describing a completed render.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PngRenderMetadata {
    pub clip_id: ClipId,
    pub clip_name: String,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub time_range: [f64; 2],
    pub frequency_range: [f64; 2],
    pub db_range: [f32; 2],
    pub sample_rate: f64,
    pub center_frequency: f64,
    pub fft_size: usize,
    pub averaging_count: usize,
    /// Number of classic display rows covering the requested time range.
    pub rows: u64,
}

/// Errors from a PNG render.
#[derive(Debug)]
pub enum RenderError {
    EmptyClip,
    InvalidRange(String),
    InvalidSize(String),
    InvalidSettings(String),
    Gpu(String),
    Io(String),
    Png(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RenderError::EmptyClip => write!(f, "clip has no retained samples"),
            RenderError::InvalidRange(message) => write!(f, "invalid range: {message}"),
            RenderError::InvalidSize(message) => write!(f, "invalid output size: {message}"),
            RenderError::InvalidSettings(message) => {
                write!(f, "invalid spectrogram settings: {message}")
            }
            RenderError::Gpu(message) => write!(f, "GPU error: {message}"),
            RenderError::Io(message) => write!(f, "I/O error: {message}"),
            RenderError::Png(message) => write!(f, "PNG encoding error: {message}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// Render `clip` to `request.output` using the classic spectrogram path.
///
/// The caller supplies the headless wgpu device and queue. No window, surface,
/// or egui context is used.
pub fn render_clip_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clip: &Clip,
    request: &PngRenderRequest,
) -> Result<PngRenderMetadata, RenderError> {
    let layout = Layout::new(request.width, request.height)?;
    let descriptor = &clip.descriptor;
    let sample_rate = descriptor.sample_rate;
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(RenderError::InvalidSettings(format!(
            "sample rate {sample_rate} is not positive"
        )));
    }
    let fft_size = descriptor.fft_size;
    let averaging_count = descriptor.averaging_count.max(1);
    if fft_size < MIN_FFT_SIZE || !fft_size.is_power_of_two() {
        return Err(RenderError::InvalidSettings(format!(
            "FFT size {fft_size} must be a power of two and at least {MIN_FFT_SIZE}"
        )));
    }

    let retained_start = descriptor.time(clip.chunks.start_index() as f64);
    let retained_end = descriptor.time(clip.chunks.end_index() as f64);
    if !(retained_end > retained_start) {
        return Err(RenderError::EmptyClip);
    }

    let (t0, t1) = request
        .time_range
        .map(|(a, b)| (a.max(retained_start), b.min(retained_end)))
        .unwrap_or((retained_start, retained_end));
    if !(t0.is_finite() && t1.is_finite()) || !(t1 > t0) {
        return Err(RenderError::InvalidRange(format!(
            "time range {t0}..{t1} does not overlap the retained clip range \
             {retained_start}..{retained_end}"
        )));
    }

    let band_min = descriptor.freq_min();
    let band_max = descriptor.freq_max();
    let epsilon = (band_max - band_min) * 1e-9;
    let (f0, f1) = request.frequency_range.unwrap_or((band_min, band_max));
    if !(f0.is_finite() && f1.is_finite()) || !(f1 > f0) {
        return Err(RenderError::InvalidRange(format!(
            "frequency range {f0}..{f1} must be finite and increasing"
        )));
    }
    if f0 < band_min - epsilon || f1 > band_max + epsilon {
        return Err(RenderError::InvalidRange(format!(
            "frequency range {f0}..{f1} lies outside the clip band \
             {band_min}..{band_max}"
        )));
    }
    let f0 = f0.max(band_min);
    let f1 = f1.min(band_max);

    let hop = fft_size as f64 / 2.0;
    let row_period = averaging_count as f64 * hop / sample_rate;
    if !row_period.is_finite() || row_period <= 0.0 {
        return Err(RenderError::InvalidSettings(
            "display row period is not positive".to_string(),
        ));
    }

    let rel_t0 = t0 - retained_start;
    let rel_t1 = t1 - retained_start;
    let first_row = (rel_t0 / row_period).floor().max(0.0) as u64;
    let last_row = ((rel_t1 / row_period).ceil() as u64).max(first_row + 1);
    let row_count = (last_row - first_row) as usize;
    let frame_count = (row_count as u64)
        .checked_mul(averaging_count as u64)
        .ok_or_else(|| RenderError::InvalidRange("time range is too large".to_string()))?;
    if (row_count as u64).saturating_mul(fft_size as u64) > MAX_COMPUTED_CELLS {
        return Err(RenderError::InvalidRange(format!(
            "time range needs {row_count} display rows at FFT size {fft_size}; \
             narrow the time range or reduce the clip's FFT size"
        )));
    }

    let plot_h = layout.plot_height() as usize;
    let max_rows = (plot_h.saturating_mul(2)).max(64).min(MAX_STORED_ROWS);
    let step = row_count.div_ceil(max_rows).max(1);

    // Raw sample offset of the first requested display row, relative to the
    // retained start. Rows are groups of `averaging_count` STFT frames, and a
    // frame is centered every `fft_size / 2` samples.
    let first_sample = (first_row as i128)
        .checked_mul(averaging_count as i128)
        .and_then(|v| v.checked_mul((fft_size / 2) as i128))
        .ok_or_else(|| RenderError::InvalidRange("time range is too large".to_string()))?;
    let first_sample = i64::try_from(first_sample)
        .map_err(|_| RenderError::InvalidRange("time range is too large".to_string()))?;

    let first_chunk = clip
        .chunks
        .get(clip.chunks.start_index())
        .ok_or(RenderError::EmptyClip)?;
    let format = crate::batch::IqFormat::of(first_chunk.as_ref());
    let source = ClipSampleSource {
        clip,
        chunk_size: descriptor.chunk_size,
        format,
    };

    let (batch_chunks, spectra_per_batch, groups_per_batch) = batch_grouping(averaging_count);
    let batch_chunks_u64 = batch_chunks as u64;
    let chunks_needed = frame_count.div_ceil(2);
    let batch_count = chunks_needed.div_ceil(batch_chunks_u64).max(1);
    if batch_count > u32::MAX as u64 {
        return Err(RenderError::InvalidRange(
            "time range is too large".to_string(),
        ));
    }

    // GPU working buffers, sized for one batch, matching the classic path.
    let fft = fft_size as u64;
    let input_bytes_per_batch = batch_chunks_u64 * fft * format.bytes_per_sample() as u64;
    let spectrum_bytes = spectra_per_batch as u64 * fft * F32_BYTES;
    let averaged_bytes = groups_per_batch as u64 * fft * F32_BYTES;
    let scratch_bytes = spectra_per_batch as u64 * fft * 8;

    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Spectrogram PNG Input"),
        size: input_bytes_per_batch.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let spectrum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Spectrogram PNG Spectrum"),
        size: spectrum_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let averaged_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Spectrogram PNG Averaged"),
        size: averaged_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Spectrogram PNG Readback"),
        size: averaged_bytes.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let scratch: [wgpu::Buffer; 2] = std::array::from_fn(|index| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(match index {
                0 => "Spectrogram PNG Scratch 0",
                _ => "Spectrogram PNG Scratch 1",
            }),
            size: scratch_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    });

    let mut spectrogram = SpectrogramProcessor::new(device, fft_size, format)?;
    let mut averager = SpectrumAverager::new(device, averaging_count)
        .map_err(|error| RenderError::Gpu(error.to_string()))?;

    // Prime the overlap state so the first frame of the main stream is the
    // requested global frame rather than the clip's first frame. One chunk of
    // leading samples is enough: the state keeps its last half.
    if first_sample > 0 {
        let mut bytes = vec![0u8; fft_size * format.bytes_per_sample()];
        source.copy_into(first_sample - fft_size as i64, fft_size, &mut bytes)?;
        queue.write_buffer(&input_buffer, 0, &bytes);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Spectrogram PNG prime"),
        });
        spectrogram.encode(
            device,
            fft_size,
            1,
            &input_buffer,
            &spectrum_buffer,
            [
                scratch[0].slice(0..scratch_size(1, fft_size)),
                scratch[1].slice(0..scratch_size(1, fft_size)),
            ],
            &mut encoder,
        )?;
        queue.submit([encoder.finish()]);
    }

    // Frequency sampling map: image row -> interpolated FFT bin. Bins are
    // DC-centered, with bin 0 at -sample_rate / 2.
    let bin_map = build_bin_map(
        layout.plot_height(),
        f0,
        f1,
        descriptor.frequency,
        sample_rate,
        fft_size,
    );

    let plot_h_usize = layout.plot_height() as usize;
    let mut stored: Vec<Vec<f32>> = Vec::new();
    let mut centers: Vec<f64> = Vec::new();
    let mut pending = vec![0f32; plot_h_usize];
    let mut pending_count = 0usize;
    let mut pending_start_row = 0usize;
    let mut rows_done = 0usize;
    let mut row_buf = vec![0f32; plot_h_usize];

    'batches: for batch in 0..batch_count {
        let batch_offset = (batch as i128)
            .checked_mul(batch_chunks as i128)
            .and_then(|v| v.checked_mul(fft_size as i128))
            .and_then(|v| v.checked_add(first_sample as i128))
            .ok_or_else(|| RenderError::InvalidRange("time range is too large".to_string()))?;
        let batch_offset = i64::try_from(batch_offset)
            .map_err(|_| RenderError::InvalidRange("time range is too large".to_string()))?;
        let mut bytes = vec![0u8; input_bytes_per_batch as usize];
        source.copy_into(batch_offset, batch_chunks * fft_size, &mut bytes)?;
        queue.write_buffer(&input_buffer, 0, &bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Spectrogram PNG chain"),
        });
        spectrogram.encode(
            device,
            fft_size,
            batch_chunks_u64,
            &input_buffer,
            &spectrum_buffer,
            [
                scratch[0].slice(0..scratch_size(batch_chunks_u64, fft_size)),
                scratch[1].slice(0..scratch_size(batch_chunks_u64, fft_size)),
            ],
            &mut encoder,
        )?;
        averager
            .encode(
                device,
                TypedBufferSlice::new(
                    spectrum_buffer.slice(0..spectra_per_batch as u64 * fft * F32_BYTES),
                    [spectra_per_batch as u64, fft, 1],
                )
                .map_err(|error| RenderError::Gpu(error.to_string()))?,
                TypedBufferSlice::new(
                    averaged_buffer.slice(0..averaged_bytes),
                    [groups_per_batch as u64, fft, 1],
                )
                .map_err(|error| RenderError::Gpu(error.to_string()))?,
                &mut encoder,
            )
            .map_err(|error| RenderError::Gpu(error.to_string()))?;
        encoder.copy_buffer_to_buffer(&averaged_buffer, 0, &staging_buffer, 0, averaged_bytes);
        queue.submit([encoder.finish()]);

        let data = read_f32(device, &staging_buffer, averaged_bytes)?;
        for group in 0..groups_per_batch {
            if rows_done >= row_count {
                break 'batches;
            }
            let start = group * fft_size;
            resample_row(&data[start..start + fft_size], &bin_map, &mut row_buf);
            for (slot, value) in pending.iter_mut().zip(&row_buf) {
                *slot += *value;
            }
            pending_count += 1;
            rows_done += 1;

            if pending_count == step {
                push_row(
                    &mut stored,
                    &mut centers,
                    &mut pending,
                    pending_count,
                    pending_start_row,
                    first_row,
                    row_period,
                );
                pending_start_row = rows_done;
                pending_count = 0;
            }
        }
    }

    if pending_count > 0 {
        push_row(
            &mut stored,
            &mut centers,
            &mut pending,
            pending_count,
            pending_start_row,
            first_row,
            row_period,
        );
    }
    if stored.is_empty() {
        return Err(RenderError::EmptyClip);
    }

    let (min_db, max_db) = match request.db_range {
        Some((min, max)) => {
            if !min.is_finite() || !max.is_finite() || max <= min {
                return Err(RenderError::InvalidRange(format!(
                    "dB range {min}..{max} must be finite and increasing"
                )));
            }
            (min, max)
        }
        None => adaptive_db_range(&stored),
    };

    let mut image = vec![0u8; request.width as usize * request.height as usize * 4];
    for pixel in image.chunks_exact_mut(4) {
        pixel.copy_from_slice(&BACKGROUND);
    }
    paint_plot(
        &mut image,
        request.width,
        &layout,
        &stored,
        &centers,
        t0,
        t1,
        rel_t0,
        rel_t1,
        min_db,
        max_db,
    );
    draw_axes(
        &mut image,
        request.width,
        request.height,
        &layout,
        f0,
        f1,
        t0,
        t1,
        min_db,
        max_db,
    );
    write_png(&request.output, request.width, request.height, &image)?;

    Ok(PngRenderMetadata {
        clip_id: request.clip_id,
        clip_name: descriptor.name.clone(),
        path: request.output.display().to_string(),
        width: request.width,
        height: request.height,
        time_range: [t0, t1],
        frequency_range: [f0, f1],
        db_range: [min_db, max_db],
        sample_rate,
        center_frequency: descriptor.frequency,
        fft_size,
        averaging_count,
        rows: row_count as u64,
    })
}

fn push_row(
    stored: &mut Vec<Vec<f32>>,
    centers: &mut Vec<f64>,
    pending: &mut [f32],
    count: usize,
    start_row: usize,
    first_row: u64,
    row_period: f64,
) {
    let scale = 1.0 / count as f32;
    stored.push(pending.iter().map(|value| value * scale).collect());
    let center_row = start_row as f64 + (count.saturating_sub(1)) as f64 / 2.0;
    centers.push((first_row as f64 + center_row) * row_period);
    pending.fill(0.0);
}

/// Bytes for each scratch buffer when encoding `chunks` FFT chunks.
fn scratch_size(chunks: u64, fft_size: usize) -> u64 {
    chunks
        .saturating_mul(2)
        .saturating_mul(fft_size as u64)
        .saturating_mul(8)
}

/// Copies retained complex samples from a clip into byte buffers.
struct ClipSampleSource<'a> {
    clip: &'a Clip,
    chunk_size: usize,
    format: crate::batch::IqFormat,
}

impl ClipSampleSource<'_> {
    /// Copy `count` complex samples beginning at `offset` (relative to the
    /// retained start) into `out`. Samples outside the retained range are
    /// zeros, which matches the zero overlap state a stream starts with.
    fn copy_into(&self, mut offset: i64, count: usize, out: &mut [u8]) -> Result<(), RenderError> {
        let bytes_per_sample = self.format.bytes_per_sample();
        let mut written = 0usize;
        if offset < 0 {
            let skipped = (-offset).min(count as i64) as usize;
            let zero_bytes = skipped * bytes_per_sample;
            if let Some(target) = out.get_mut(..zero_bytes) {
                target.fill(0);
            }
            written += skipped;
            offset += skipped as i64;
        }

        let start_index = self.clip.chunks.start_index() as i64;
        let end_index = self.clip.chunks.end_index() as i64;
        while written < count {
            let chunk_rel = offset.div_euclid(self.chunk_size as i64);
            let intra = offset.rem_euclid(self.chunk_size as i64) as usize;
            let take = (self.chunk_size - intra).min(count - written);
            let dst_start = written * bytes_per_sample;
            let dst_end = dst_start + take * bytes_per_sample;
            let dst = &mut out[dst_start..dst_end];

            let global = start_index + chunk_rel;
            let chunk = if global >= start_index && global < end_index {
                self.clip.chunks.get(global as isize)
            } else {
                None
            };

            match chunk {
                Some(chunk) => match (self.format, chunk.as_ref()) {
                    (crate::batch::IqFormat::Cs8, RawIqSamples::CS8(samples)) => {
                        copy_complex(&samples[..], intra, take, dst);
                    }
                    (crate::batch::IqFormat::F32, RawIqSamples::CF32(samples)) => {
                        copy_complex(&samples[..], intra, take, dst);
                    }
                    (
                        crate::batch::IqFormat::Cs16 { full_scale_bits },
                        RawIqSamples::CS16 {
                            samples,
                            full_scale,
                        },
                    ) if full_scale.to_bits() == full_scale_bits => {
                        copy_complex(&samples[..], intra, take, dst);
                    }
                    _ => {
                        return Err(RenderError::InvalidSettings(
                            "clip combines different IQ sample formats".to_string(),
                        ));
                    }
                },
                None => dst.fill(0),
            }

            written += take;
            offset += take as i64;
        }
        Ok(())
    }
}

fn copy_complex<T: Copy>(samples: &[Complex<T>], intra: usize, take: usize, dst: &mut [u8])
where
    Complex<T>: bytemuck::Pod,
{
    let bytes = bytemuck::cast_slice(samples);
    let element_bytes = dst.len() / take.max(1);
    let source_start = intra.saturating_mul(element_bytes);
    let available = bytes.len().saturating_sub(source_start);
    let copy_bytes = available.min(dst.len());
    if copy_bytes > 0 {
        dst[..copy_bytes].copy_from_slice(&bytes[source_start..source_start + copy_bytes]);
    }
    if copy_bytes < dst.len() {
        dst[copy_bytes..].fill(0);
    }
}

enum SpectrogramProcessor {
    I8(Spectrogram<i8>),
    I16(Spectrogram<i16>),
    F32(Spectrogram<f32>),
}

impl SpectrogramProcessor {
    fn new(
        device: &wgpu::Device,
        fft_size: usize,
        format: crate::batch::IqFormat,
    ) -> Result<SpectrogramProcessor, RenderError> {
        Ok(match format {
            crate::batch::IqFormat::Cs8 => SpectrogramProcessor::I8(
                Spectrogram::<i8>::new(device, fft_size)
                    .map_err(|error| RenderError::Gpu(error.to_string()))?,
            ),
            crate::batch::IqFormat::F32 => SpectrogramProcessor::F32(
                Spectrogram::<f32>::new(device, fft_size)
                    .map_err(|error| RenderError::Gpu(error.to_string()))?,
            ),
            crate::batch::IqFormat::Cs16 { .. } => SpectrogramProcessor::I16(
                Spectrogram::<i16>::new(device, fft_size, format.full_scale())
                    .map_err(|error| RenderError::Gpu(error.to_string()))?,
            ),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        device: &wgpu::Device,
        fft_size: usize,
        chunks: u64,
        input: &wgpu::Buffer,
        spectrum: &wgpu::Buffer,
        scratch: [wgpu::BufferSlice<'_>; 2],
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), RenderError> {
        let fft = fft_size as u64;
        let output_bytes = chunks * 2 * fft * F32_BYTES;
        let shape = [chunks, fft, 1];
        match self {
            SpectrogramProcessor::I8(processor) => {
                let input_bytes = chunks * processor.chunk_bytes();
                processor
                    .encode(
                        device,
                        TypedBufferSlice::new(input.slice(0..input_bytes), shape)
                            .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        TypedBufferSlice::new(
                            spectrum.slice(0..output_bytes),
                            [chunks * 2, fft, 1],
                        )
                        .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        scratch,
                        encoder,
                    )
                    .map_err(|error| RenderError::Gpu(error.to_string()))
            }
            SpectrogramProcessor::I16(processor) => {
                let input_bytes = chunks * processor.chunk_bytes();
                processor
                    .encode(
                        device,
                        TypedBufferSlice::new(input.slice(0..input_bytes), shape)
                            .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        TypedBufferSlice::new(
                            spectrum.slice(0..output_bytes),
                            [chunks * 2, fft, 1],
                        )
                        .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        scratch,
                        encoder,
                    )
                    .map_err(|error| RenderError::Gpu(error.to_string()))
            }
            SpectrogramProcessor::F32(processor) => {
                let input_bytes = chunks * processor.chunk_bytes();
                processor
                    .encode(
                        device,
                        TypedBufferSlice::new(input.slice(0..input_bytes), shape)
                            .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        TypedBufferSlice::new(
                            spectrum.slice(0..output_bytes),
                            [chunks * 2, fft, 1],
                        )
                        .map_err(|error| RenderError::Gpu(error.to_string()))?,
                        scratch,
                        encoder,
                    )
                    .map_err(|error| RenderError::Gpu(error.to_string()))
            }
        }
    }
}

fn read_f32(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<f32>, RenderError> {
    let slice = buffer.slice(0..bytes);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| RenderError::Gpu(error.to_string()))?;
    match receiver.recv() {
        Ok(Ok(())) => {
            let view = slice
                .get_mapped_range()
                .map_err(|error| RenderError::Gpu(error.to_string()))?;
            let values = view
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect();
            drop(view);
            buffer.unmap();
            Ok(values)
        }
        Ok(Err(error)) => Err(RenderError::Gpu(error.to_string())),
        Err(error) => Err(RenderError::Gpu(error.to_string())),
    }
}

/// A row-to-bin sample map for the vertical frequency axis.
#[derive(Clone, Copy)]
struct BinSample {
    low: usize,
    high: usize,
    fraction: f32,
}

fn build_bin_map(
    plot_height: u32,
    freq_low: f64,
    freq_high: f64,
    center: f64,
    sample_rate: f64,
    fft_size: usize,
) -> Vec<BinSample> {
    let plot_height = plot_height.max(1);
    let mut map = Vec::with_capacity(plot_height as usize);
    let baseband_low = center - sample_rate / 2.0;
    for row in 0..plot_height {
        // Row 0 is the top of the image, the highest frequency.
        let fraction = (row as f64 + 0.5) / plot_height as f64;
        let frequency = freq_high - fraction * (freq_high - freq_low);
        let coordinate = ((frequency - baseband_low) / sample_rate * fft_size as f64)
            .clamp(0.0, (fft_size - 1) as f64);
        let low = coordinate.floor() as usize;
        let high = (low + 1).min(fft_size - 1);
        map.push(BinSample {
            low,
            high,
            fraction: (coordinate - low as f64) as f32,
        });
    }
    map
}

fn resample_row(raw: &[f32], map: &[BinSample], out: &mut [f32]) {
    for (slot, sample) in out.iter_mut().zip(map) {
        let low = raw[sample.low];
        let high = raw[sample.high];
        *slot = low + (high - low) * sample.fraction;
    }
}

/// Adaptive dB levels using the same histogram quantiles as the live path's
/// `RowQuantiles` configuration.
fn adaptive_db_range(stored: &[Vec<f32>]) -> (f32, f32) {
    let mut histogram = [0u64; ADAPTIVE_QUANTILE_BINS];
    let span = ADAPTIVE_DB_CEILING - ADAPTIVE_DB_FLOOR;
    let mut total = 0u64;
    for row in stored {
        // Zero-power bins are silent padding or empty bands; excluding them
        // keeps padded time ranges from pulling the display floor down.
        for &power in row {
            if power <= 0.0 {
                continue;
            }
            let db = 10.0 * power.max(1e-30).log10();
            let normalized = ((db - ADAPTIVE_DB_FLOOR) / span).clamp(0.0, 0.999_999_94);
            let bin = (normalized * ADAPTIVE_QUANTILE_BINS as f32) as usize;
            histogram[bin.min(ADAPTIVE_QUANTILE_BINS - 1)] += 1;
            total += 1;
        }
    }

    if total == 0 {
        return (DEFAULT_MIN_DB, DEFAULT_MAX_DB);
    }
    let low_target = ((ADAPTIVE_LOW_QUANTILE * total as f32).ceil() as u64).max(1);
    let high_target = ((ADAPTIVE_HIGH_QUANTILE * total as f32).ceil() as u64).max(1);
    let mut low_bin = ADAPTIVE_QUANTILE_BINS - 1;
    let mut high_bin = ADAPTIVE_QUANTILE_BINS - 1;
    let mut cumulative = 0u64;
    let mut found_low = false;
    for (bin, &count) in histogram.iter().enumerate() {
        cumulative += count;
        if !found_low && cumulative >= low_target {
            low_bin = bin;
            found_low = true;
        }
        if cumulative >= high_target {
            high_bin = bin;
            break;
        }
    }
    let bin_width = span / ADAPTIVE_QUANTILE_BINS as f32;
    let min_db = (ADAPTIVE_DB_FLOOR + (low_bin as f32 + 0.5) * bin_width)
        .clamp(ADAPTIVE_DB_FLOOR, ADAPTIVE_DB_CEILING);
    let max_db = (ADAPTIVE_DB_FLOOR + (high_bin as f32 + 0.5) * bin_width)
        .clamp(ADAPTIVE_DB_FLOOR, ADAPTIVE_DB_CEILING);
    if max_db - min_db < 1.0 {
        (min_db, min_db + 1.0)
    } else {
        (min_db, max_db)
    }
}

/// The waterfall shader's jet colormap, with the same normalization input.
fn jet(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0),
        (1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0),
        (1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0),
    ]
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn colormap_pixel(norm: f32) -> [u8; 3] {
    let [r, g, b] = jet(norm);
    [
        (linear_to_srgb(r) * 255.0).round() as u8,
        (linear_to_srgb(g) * 255.0).round() as u8,
        (linear_to_srgb(b) * 255.0).round() as u8,
    ]
}

const BACKGROUND: [u8; 4] = [14, 14, 18, 255];
const AXIS: [u8; 3] = [140, 140, 150];
const LABEL: [u8; 3] = [210, 210, 215];

#[allow(clippy::too_many_arguments)]
fn paint_plot(
    image: &mut [u8],
    width: u32,
    layout: &Layout,
    stored: &[Vec<f32>],
    centers: &[f64],
    _t0: f64,
    _t1: f64,
    rel_t0: f64,
    rel_t1: f64,
    min_db: f32,
    max_db: f32,
) {
    let plot_w = layout.plot_width() as usize;
    let plot_h = layout.plot_height() as usize;
    let mut low = vec![0usize; plot_w];
    let mut high = vec![0usize; plot_w];
    let mut fraction = vec![0f32; plot_w];
    let last = centers.len().saturating_sub(1);

    for column in 0..plot_w {
        let time = rel_t0 + (column as f64 + 0.5) / plot_w as f64 * (rel_t1 - rel_t0);
        let next = centers.partition_point(|center| *center <= time);
        let below = next.saturating_sub(1).min(last);
        let above = next.min(last);
        low[column] = below;
        high[column] = above;
        if above > below {
            let delta = centers[above] - centers[below];
            fraction[column] = if delta > 0.0 {
                ((time - centers[below]) / delta).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
        }
    }

    let span = (max_db - min_db).max(1e-3);
    for row in 0..plot_h {
        for column in 0..plot_w {
            let a = stored[low[column]][row];
            let b = stored[high[column]][row];
            let power = a + (b - a) * fraction[column];
            let db = 10.0 * power.max(1e-30).log10();
            let norm = ((db - min_db) / span).clamp(0.0, 1.0);
            let [r, g, b] = colormap_pixel(norm);
            let x = layout.plot_x0 as usize + column;
            let y = layout.plot_y0 as usize + row;
            let index = (y * width as usize + x) * 4;
            image[index] = r;
            image[index + 1] = g;
            image[index + 2] = b;
            image[index + 3] = 255;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_axes(
    image: &mut [u8],
    width: u32,
    height: u32,
    layout: &Layout,
    freq_low: f64,
    freq_high: f64,
    time_low: f64,
    time_high: f64,
    min_db: f32,
    max_db: f32,
) {
    let scale = layout.scale;
    // Frame.
    draw_rect_outline(image, width, height, layout, AXIS);

    // Frequency ticks on the left.
    let plot_h = layout.plot_height() as f64;
    for tick in 0..5 {
        let fraction = tick as f64 / 4.0;
        let frequency = freq_low + fraction * (freq_high - freq_low);
        let y = layout.plot_y0
            + ((freq_high - frequency) / (freq_high - freq_low) * (plot_h - 1.0))
                .round()
                .max(0.0) as u32;
        draw_hline(
            image,
            width,
            height,
            layout.plot_x0.saturating_sub(5),
            y,
            layout.plot_x0.saturating_sub(1),
            AXIS,
        );
        let label = format!("{:.3}", frequency / 1e6);
        let text_w = text_width(&label, scale);
        draw_text(
            image,
            width,
            height,
            layout.plot_x0.saturating_sub(8 + text_w),
            y.saturating_sub(3 * scale),
            &label,
            scale,
            LABEL,
        );
    }
    draw_text(image, width, height, 4, 3, "MHz", scale, LABEL);

    // Time ticks along the bottom.
    let plot_w = layout.plot_width() as f64;
    for tick in 0..5 {
        let fraction = tick as f64 / 4.0;
        let time = time_low + fraction * (time_high - time_low);
        let x = layout.plot_x0
            + ((time - time_low) / (time_high - time_low) * (plot_w - 1.0))
                .round()
                .max(0.0) as u32;
        draw_vline(
            image,
            width,
            height,
            x,
            layout.plot_y1.saturating_add(1),
            layout.plot_y1.saturating_add(5),
            AXIS,
        );
        let label = format!("{:.3}", time);
        let text_w = text_width(&label, scale);
        draw_text(
            image,
            width,
            height,
            x.saturating_sub(text_w / 2),
            layout.plot_y1.saturating_add(7),
            &label,
            scale,
            LABEL,
        );
    }
    let title = "Time (s)";
    let title_width = text_width(title, scale);
    draw_text(
        image,
        width,
        height,
        layout.plot_x0 + (layout.plot_width().saturating_sub(title_width)) / 2,
        height.saturating_sub(9 * scale + 1),
        title,
        scale,
        LABEL,
    );

    // Colorbar on the right.
    let bar_h = layout.plot_height();
    for offset in 0..bar_h {
        let norm = 1.0 - offset as f32 / (bar_h.max(1) as f32 - 1.0).max(1.0);
        let [r, g, b] = colormap_pixel(norm);
        let y = layout.plot_y0 + offset;
        for x in layout.cb_x..layout.cb_x + layout.cb_w {
            set_pixel(image, width, height, x, y, [r, g, b]);
        }
    }
    draw_rect(
        image,
        width,
        height,
        layout.cb_x.saturating_sub(1),
        layout.plot_y0.saturating_sub(1),
        layout.cb_w + 2,
        bar_h + 2,
        AXIS,
    );
    draw_text(image, width, height, layout.cb_x, 3, "dB", scale, LABEL);
    let low_label = format!("{min_db:.0}");
    draw_text(
        image,
        width,
        height,
        layout.cb_x + layout.cb_w + 3,
        layout.plot_y1.saturating_sub(7 * scale),
        &low_label,
        scale,
        LABEL,
    );
    let high_label = format!("{max_db:.0}");
    draw_text(
        image,
        width,
        height,
        layout.cb_x + layout.cb_w + 3,
        layout.plot_y0,
        &high_label,
        scale,
        LABEL,
    );
}

#[derive(Clone, Copy, Debug)]
struct Layout {
    plot_x0: u32,
    plot_y0: u32,
    plot_x1: u32,
    plot_y1: u32,
    cb_x: u32,
    cb_w: u32,
    scale: u32,
}

impl Layout {
    fn new(width: u32, height: u32) -> Result<Layout, RenderError> {
        if width < MIN_DIMENSION
            || height < MIN_DIMENSION
            || width > MAX_DIMENSION
            || height > MAX_DIMENSION
        {
            return Err(RenderError::InvalidSize(format!(
                "{width}x{height} is outside the supported {MIN_DIMENSION}..{MAX_DIMENSION} range"
            )));
        }
        let mut scale = if width >= 560 && height >= 360 { 2 } else { 1 };
        loop {
            let left = 9 * 6 * scale + 16;
            let right = 12 + 6 + 6 * 6 * scale + 10;
            let top = 9 * scale + 10;
            let bottom = 4 + 2 + 7 * scale + 4 + 9 * scale;
            let plot_w = width as i64 - left as i64 - right as i64;
            let plot_h = height as i64 - top as i64 - bottom as i64;
            if plot_w >= 32 && plot_h >= 32 {
                let plot_x0 = left;
                let plot_y0 = top;
                let plot_x1 = width - right;
                let plot_y1 = height - bottom;
                return Ok(Layout {
                    plot_x0,
                    plot_y0,
                    plot_x1,
                    plot_y1,
                    cb_x: plot_x1 + 6,
                    cb_w: 12,
                    scale,
                });
            }
            if scale == 1 {
                return Err(RenderError::InvalidSize(format!(
                    "{width}x{height} leaves no room for axes"
                )));
            }
            scale = 1;
        }
    }

    fn plot_width(&self) -> u32 {
        self.plot_x1 - self.plot_x0
    }

    fn plot_height(&self) -> u32 {
        self.plot_y1 - self.plot_y0
    }
}

fn set_pixel(image: &mut [u8], width: u32, height: u32, x: u32, y: u32, color: [u8; 3]) {
    if x >= width || y >= height {
        return;
    }
    let index = (y as usize * width as usize + x as usize) * 4;
    image[index] = color[0];
    image[index + 1] = color[1];
    image[index + 2] = color[2];
    image[index + 3] = 255;
}

fn draw_hline(image: &mut [u8], width: u32, height: u32, x0: u32, y: u32, x1: u32, color: [u8; 3]) {
    for x in x0..=x1 {
        set_pixel(image, width, height, x, y, color);
    }
}

fn draw_vline(image: &mut [u8], width: u32, height: u32, x: u32, y0: u32, y1: u32, color: [u8; 3]) {
    for y in y0..=y1 {
        set_pixel(image, width, height, x, y, color);
    }
}

fn draw_rect(
    image: &mut [u8],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    color: [u8; 3],
) {
    if w == 0 || h == 0 {
        return;
    }
    draw_hline(image, width, height, x, y, x + w - 1, color);
    draw_hline(image, width, height, x, y + h - 1, x + w - 1, color);
    draw_vline(image, width, height, x, y, y + h - 1, color);
    draw_vline(image, width, height, x + w - 1, y, y + h - 1, color);
}

fn draw_rect_outline(image: &mut [u8], width: u32, height: u32, layout: &Layout, color: [u8; 3]) {
    draw_rect(
        image,
        width,
        height,
        layout.plot_x0.saturating_sub(1),
        layout.plot_y0.saturating_sub(1),
        layout.plot_width() + 2,
        layout.plot_height() + 2,
        color,
    );
}

fn text_width(text: &str, scale: u32) -> u32 {
    text.chars().count() as u32 * 6 * scale
}

fn draw_text(
    image: &mut [u8],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    text: &str,
    scale: u32,
    color: [u8; 3],
) {
    let mut cursor = x;
    for character in text.chars() {
        draw_glyph(image, width, height, cursor, y, character, scale, color);
        cursor = cursor.saturating_add(6 * scale);
    }
}

fn draw_glyph(
    image: &mut [u8],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    character: char,
    scale: u32,
    color: [u8; 3],
) {
    let rows = glyph(character);
    for (row, bits) in rows.iter().enumerate() {
        for column in 0..5u32 {
            if bits & (1 << (4 - column)) == 0 {
                continue;
            }
            for dy in 0..scale {
                for dx in 0..scale {
                    set_pixel(
                        image,
                        width,
                        height,
                        x + column * scale + dx,
                        y + row as u32 * scale + dy,
                        color,
                    );
                }
            }
        }
    }
}

/// A minimal 5x7 bitmap font. Unknown characters render blank.
fn glyph(character: char) -> [u8; 7] {
    match character {
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [0, 0, 0, 0, 0, 0b00110, 0b00110],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        ' ' => [0; 7],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'z' => [0, 0, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'i' => [0b00100, 0, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110],
        'm' => [0, 0, 0b11010, 0b10101, 0b10101, 0b10001, 0b10001],
        'e' => [0, 0, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110],
        's' => [0, 0, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110],
        'd' => [
            0b00001, 0b00001, 0b01101, 0b10011, 0b10001, 0b10011, 0b01101,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0; 7],
    }
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), RenderError> {
    let file = std::fs::File::create(path).map_err(|error| RenderError::Io(error.to_string()))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|error| RenderError::Png(error.to_string()))?;
    writer
        .write_image_data(rgba)
        .map_err(|error| RenderError::Png(error.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunked_deque::ChunkedDeque;
    use crate::document::{Chunk, Clip, ClipDescriptor};

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("no GPU adapter, skipping spectrogram PNG render test: {error}");
                return None;
            }
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("spectrogram PNG test device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn tone_clip(tone_hz: f64) -> Clip {
        let sample_rate = 1_000_000.0;
        let chunk_size = 1024;
        let chunk_count = 8;
        let mut chunks = ChunkedDeque::starting_at(0);
        for chunk in 0..chunk_count {
            let mut samples = Vec::with_capacity(chunk_size);
            for index in 0..chunk_size {
                let n = (chunk * chunk_size + index) as f64;
                let phase = std::f64::consts::TAU * tone_hz * n / sample_rate;
                samples.push(Complex::new(phase.cos() as f32, phase.sin() as f32));
            }
            chunks.push_back(Chunk::new(RawIqSamples::CF32(samples.into_boxed_slice())));
        }
        Clip {
            descriptor: ClipDescriptor {
                name: "Tone".to_string(),
                frequency: 100_000_000.0,
                sample_rate,
                reference_time: 0.0,
                chunk_size,
                fft_size: 1024,
                averaging_count: 1,
            },
            chunks,
        }
    }

    fn temp_path(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "sdr-spectrogram-{name}-{}-{stamp}.png",
            std::process::id()
        ))
    }

    #[test]
    fn jet_matches_the_waterfall_formula() {
        // The shader formula `1.5 - |4t + (-3, -2, -1)|` clamped to 0..1.
        assert_eq!(jet(0.875), [1.0, 0.0, 0.0]);
        assert_eq!(colormap_pixel(0.875), [255, 0, 0]);
        assert_eq!(jet(0.0), [0.0, 0.0, 0.5]);
        assert_eq!(colormap_pixel(1.0), [188, 0, 0]);
        // The formula is continuous and bounded.
        for step in 0..=100 {
            let [r, g, b] = jet(step as f32 / 100.0);
            assert!((0.0..=1.0).contains(&r));
            assert!((0.0..=1.0).contains(&g));
            assert!((0.0..=1.0).contains(&b));
        }
    }

    #[test]
    fn layout_reserves_axes_and_colorbar() {
        let layout = Layout::new(400, 300).unwrap();
        assert!(layout.plot_x0 > 0);
        assert!(layout.plot_y0 > 0);
        assert!(layout.plot_x1 < 400);
        assert!(layout.plot_y1 < 300);
        assert!(layout.cb_x + layout.cb_w < 400);
        assert_eq!(layout.scale, 1);
    }

    #[test]
    fn adaptive_range_uses_quantiles() {
        let stored = vec![vec![1e-10, 1e-6, 1e-3, 1.0]];
        let (min, max) = adaptive_db_range(&stored);
        assert!(min >= ADAPTIVE_DB_FLOOR && max <= ADAPTIVE_DB_CEILING);
        assert!(max > min);
    }

    #[test]
    fn adaptive_range_ignores_zero_padding() {
        let mut padded = vec![vec![0.0; 100]];
        padded.push(vec![1e-10, 1e-6, 1e-3, 1.0]);
        let (min, max) = adaptive_db_range(&padded);
        assert!(min > -120.0, "zero padding dragged min to {min}");
        assert!(max > min);
    }

    #[test]
    fn tone_renders_at_expected_frequency_with_requested_size() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let request = PngRenderRequest {
            clip_id: 7,
            output: temp_path("tone"),
            time_range: None,
            frequency_range: None,
            width: 400,
            height: 300,
            db_range: None,
        };
        let clip = tone_clip(100_000.0);
        let metadata = render_clip_png(&device, &queue, &clip, &request).expect("render");
        assert_eq!(metadata.width, 400);
        assert_eq!(metadata.height, 300);
        assert_eq!(metadata.clip_id, 7);
        assert_eq!(metadata.sample_rate, 1_000_000.0);
        assert!(metadata.db_range[1] > metadata.db_range[0]);
        std::mem::drop(device);

        let bytes = std::fs::read(&request.output).unwrap();
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buffer = vec![0u8; reader.output_buffer_size().expect("png output size")];
        let info = reader.next_frame(&mut buffer).unwrap();
        assert_eq!((info.width, info.height), (400, 300));
        let channels = info.color_type.samples();

        let layout = Layout::new(400, 300).unwrap();
        let mut best = (0i32, 0u32);
        for y in layout.plot_y0..layout.plot_y1 {
            for x in layout.plot_x0..layout.plot_x1 {
                let index = (y as usize * info.width as usize + x as usize) * channels;
                // Red dominance peaks where the normalized power is high; the
                // colormap turns yellow lower down, so total brightness is not
                // a reliable indicator of the peak bin.
                let score =
                    buffer[index] as i32 - buffer[index + 1] as i32 - buffer[index + 2] as i32;
                if score > best.0 {
                    best = (score, y);
                }
            }
        }
        let plot_h = layout.plot_height() as f64;
        let low = clip.descriptor.freq_min();
        let high = clip.descriptor.freq_max();
        let peak_frequency =
            high - (best.1 as f64 - layout.plot_y0 as f64 + 0.5) / plot_h * (high - low);
        assert!(
            (peak_frequency - (clip.descriptor.frequency + 100_000.0)).abs() < 10_000.0,
            "tone rendered at {peak_frequency} Hz"
        );

        std::fs::remove_file(&request.output).ok();
    }

    #[test]
    fn explicit_db_range_and_subranges_are_reported() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let clip = tone_clip(50_000.0);
        let request = PngRenderRequest {
            clip_id: 3,
            output: temp_path("subrange"),
            time_range: Some((0.001, 0.006)),
            frequency_range: Some((99_900_000.0, 100_100_000.0)),
            width: 320,
            height: 240,
            db_range: Some((-90.0, -20.0)),
        };
        let metadata = render_clip_png(&device, &queue, &clip, &request).unwrap();
        assert_eq!(metadata.db_range, [-90.0, -20.0]);
        assert!(metadata.time_range[0] >= 0.001);
        assert!(metadata.time_range[1] <= 0.0060001);
        assert_eq!(metadata.frequency_range, [99_900_000.0, 100_100_000.0]);
        std::fs::remove_file(&request.output).ok();
    }
}
