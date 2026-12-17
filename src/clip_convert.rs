//! STFT-based clip conversion.
//!
//! A clip is transformed by running a forward STFT at a chosen size, selecting
//! a contiguous range of frequency bins and a time range, and reconstructing
//! the selected band with an inverse STFT. The selected band becomes the new
//! clip's full band, so the new clip's center frequency is the selected bin
//! center and its sample rate is the selected bandwidth. The new clip's time
//! grid is the STFT hop, and its start time is snapped to that grid.
//!
//! Both time and frequency bounds are optional on either side. A missing bound
//! means the corresponding clip edge. The selected bins and frames resolve the
//! bounds at the STFT resolution (`sample_rate / fft_size` in frequency and
//! `fft_size / (2 * sample_rate)` in time).

use crate::{
    batch::IqFormat,
    chunked_deque::ChunkedDeque,
    document::{Chunk, Clip, ClipDescriptor},
    hardware::RawIqSamples,
    spectrogram_config::{MIN_FFT_SIZE, SpectrogramTargets, resolve_for_device},
};
use num_complex::Complex;
use std::fmt;
use wgpu::BufferUsages;
use wgpu_sdr::{Istft, Stft, TypedBufferSlice};

/// Output storage format for a converted clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConvertOutputFormat {
    I8,
    I16 { full_scale: f32 },
    F32,
}

impl ConvertOutputFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ConvertOutputFormat::I8 => "i8",
            ConvertOutputFormat::I16 { .. } => "i16",
            ConvertOutputFormat::F32 => "f32",
        }
    }

    pub fn full_scale(self) -> Option<f64> {
        match self {
            ConvertOutputFormat::I16 { full_scale } => Some(f64::from(full_scale)),
            _ => None,
        }
    }
}

/// Parameters for one conversion. `None` bounds extend to the clip edges.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertRequest {
    pub time_start: Option<f64>,
    pub time_end: Option<f64>,
    pub frequency_low: Option<f64>,
    pub frequency_high: Option<f64>,
    pub fft_size: usize,
    pub output_format: ConvertOutputFormat,
}

/// Prefilled state for opening the clip conversion dialog from a box drag.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConvertPrefill {
    pub clip_id: crate::document::ClipId,
    pub time_start: Option<f64>,
    pub time_end: Option<f64>,
    pub frequency_low: Option<f64>,
    pub frequency_high: Option<f64>,
}

/// Metadata describing the completed conversion and its snapped bounds.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConvertMetadata {
    pub fft_size: usize,
    pub bin_count: usize,
    pub bin_width_hz: f64,
    pub time_range: [f64; 2],
    pub frequency_range: [f64; 2],
    pub center_frequency: f64,
    pub sample_rate: f64,
    pub chunk_size: usize,
    pub chunk_count: usize,
    pub sample_format: String,
    pub full_scale: Option<f64>,
}

/// Errors raised while converting a clip.
#[derive(Debug)]
pub enum ConvertError {
    EmptyClip,
    InvalidSettings(String),
    Gpu(String),
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConvertError::EmptyClip => write!(f, "clip has no retained samples"),
            ConvertError::InvalidSettings(message) => write!(f, "invalid conversion: {message}"),
            ConvertError::Gpu(message) => write!(f, "GPU error: {message}"),
        }
    }
}

impl std::error::Error for ConvertError {}

/// Convert `clip` using the GPU device and queue, returning the new clip and
/// its metadata. The caller supplies the new clip's display name.
pub fn convert_clip(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clip: &Clip,
    name: String,
    request: &ConvertRequest,
    spectrogram_targets: SpectrogramTargets,
    max_storage_binding_size: u64,
) -> Result<(Clip, ConvertMetadata), ConvertError> {
    let descriptor = &clip.descriptor;
    let sample_rate = descriptor.sample_rate;
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(ConvertError::InvalidSettings(format!(
            "clip sample rate {sample_rate} is not positive"
        )));
    }
    let fft_size = request.fft_size;
    if fft_size < MIN_FFT_SIZE || !fft_size.is_power_of_two() {
        return Err(ConvertError::InvalidSettings(format!(
            "STFT size {fft_size} must be a power of two at least {MIN_FFT_SIZE}"
        )));
    }

    let start_index = clip.chunks.start_index();
    let end_index = clip.chunks.end_index();
    let chunk_size = descriptor.chunk_size;
    if chunk_size == 0 || end_index <= start_index {
        return Err(ConvertError::EmptyClip);
    }
    let first_chunk = clip
        .chunks
        .get(start_index)
        .ok_or(ConvertError::EmptyClip)?;
    let input_format = IqFormat::of(first_chunk.as_ref());
    if input_format.full_scale() <= 0.0 || !input_format.full_scale().is_finite() {
        return Err(ConvertError::InvalidSettings(
            "clip sample full_scale must be finite and positive".to_string(),
        ));
    }
    // Validate every retained chunk uses the same storage format before any
    // GPU work.
    for chunk in clip.chunks.iter() {
        if IqFormat::of(chunk.as_ref()) != input_format {
            return Err(ConvertError::InvalidSettings(
                "clip combines different IQ sample formats".to_string(),
            ));
        }
    }

    match request.output_format {
        ConvertOutputFormat::I16 { full_scale } if !full_scale.is_finite() || full_scale <= 0.0 => {
            return Err(ConvertError::InvalidSettings(
                "i16 full_scale must be finite and positive".to_string(),
            ));
        }
        _ => {}
    }

    let retained_start_time = descriptor.time(start_index as f64);
    let retained_end_time = descriptor.time(end_index as f64);
    for (name, value) in [
        ("time_start", request.time_start),
        ("time_end", request.time_end),
        ("frequency_low", request.frequency_low),
        ("frequency_high", request.frequency_high),
    ] {
        if let Some(value) = value
            && !value.is_finite()
        {
            return Err(ConvertError::InvalidSettings(format!(
                "{name} must be finite"
            )));
        }
    }
    if let (Some(start), Some(end)) = (request.time_start, request.time_end)
        && end <= start
    {
        return Err(ConvertError::InvalidSettings(format!(
            "time range {start}..{end} must be increasing"
        )));
    }
    let t_lo = request
        .time_start
        .unwrap_or(retained_start_time)
        .clamp(retained_start_time, retained_end_time);
    let t_hi = request
        .time_end
        .unwrap_or(retained_end_time)
        .clamp(retained_start_time, retained_end_time);
    if !(t_hi > t_lo) {
        return Err(ConvertError::InvalidSettings(
            "time range does not overlap the retained clip range".to_string(),
        ));
    }

    let band_min = descriptor.freq_min();
    let band_max = descriptor.freq_max();
    if !(band_max > band_min) {
        return Err(ConvertError::InvalidSettings(
            "clip band is not increasing".to_string(),
        ));
    }
    if let (Some(low), Some(high)) = (request.frequency_low, request.frequency_high)
        && high <= low
    {
        return Err(ConvertError::InvalidSettings(format!(
            "frequency range {low}..{high} must be increasing"
        )));
    }
    let f_low = request.frequency_low.unwrap_or(band_min);
    let f_high = request.frequency_high.unwrap_or(band_max);
    let epsilon = (band_max - band_min) * 1e-9;
    if f_low < band_min - epsilon || f_high > band_max + epsilon {
        return Err(ConvertError::InvalidSettings(format!(
            "frequency range {f_low}..{f_high} lies outside the clip band \
             {band_min}..{band_max}"
        )));
    }
    let f_low = f_low.max(band_min);
    let f_high = f_high.min(band_max);
    if !(f_high > f_low) {
        return Err(ConvertError::InvalidSettings(
            "frequency range is empty after clamping to the clip band".to_string(),
        ));
    }

    let bin_width = sample_rate / fft_size as f64;
    let half_bins = fft_size as f64 / 2.0;
    let first_bin_f = ((f_low - descriptor.frequency) / bin_width + half_bins).ceil();
    let last_bin_f = ((f_high - descriptor.frequency) / bin_width + half_bins).floor();
    let max_bin = fft_size as i64 - 1;
    let (first_bin, last_bin) = if first_bin_f <= last_bin_f {
        (
            (first_bin_f as i64).clamp(0, max_bin),
            (last_bin_f as i64).clamp(0, max_bin),
        )
    } else {
        // A range narrower than one bin still selects the bin containing its
        // midpoint.
        let midpoint = 0.5 * (f_low + f_high);
        let bin = (((midpoint - descriptor.frequency) / bin_width + half_bins).round() as i64)
            .clamp(0, max_bin);
        (bin, bin)
    };
    if last_bin < first_bin {
        return Err(ConvertError::InvalidSettings(
            "frequency range selects no STFT bins".to_string(),
        ));
    }
    let start_bin = first_bin as usize;
    let n_bins = (last_bin - first_bin + 1) as usize;

    // The inverse transform length K must be even. An odd bin count adds one
    // zero guard bin on the low-frequency side, keeping DC on the middle
    // selected bin.
    let (synthesis_len, left_pad, right_pad) = if n_bins.is_multiple_of(2) {
        (n_bins, 0usize, 0usize)
    } else {
        (n_bins + 1, 1usize, 0usize)
    };
    let new_chunk_size = synthesis_len / 2;
    let dc_input_bin = start_bin + synthesis_len / 2 - left_pad;
    let new_sample_rate = sample_rate * synthesis_len as f64 / fft_size as f64;
    if !new_sample_rate.is_finite() || new_sample_rate <= 0.0 {
        return Err(ConvertError::InvalidSettings(
            "converted sample rate is not positive".to_string(),
        ));
    }
    let new_center_frequency =
        descriptor.frequency + (dc_input_bin as f64 - fft_size as f64 / 2.0) * bin_width;
    let actual_low_frequency = new_center_frequency - 0.5 * new_sample_rate;
    let actual_high_frequency = new_center_frequency + 0.5 * new_sample_rate;

    let (fft_size_new, averaging_count) = resolve_for_device(
        &spectrogram_targets,
        new_sample_rate,
        max_storage_binding_size,
    )
    .map_err(|error| {
        ConvertError::InvalidSettings(format!(
            "cannot resolve spectrogram settings for converted sample rate: {error}"
        ))
    })?;

    // Time grid of the STFT frames and of the converted clip's chunks.
    let hop_samples = (fft_size / 2) as i64;
    let hop_time = hop_samples as f64 / sample_rate;
    // Pick an even global start frame at least two frames before the requested
    // start so the first needed frames have full overlap context. Even parity
    // matches Istft's odd-row phase correction.
    let u = (t_lo - retained_start_time) / hop_time;
    let mut g0 = u.floor() as i64;
    if g0.rem_euclid(2) != 0 {
        g0 -= 1;
    }
    g0 -= 2;
    let g0 = g0.max(0);
    let g0 = g0 - g0.rem_euclid(2);

    let reference_time = retained_start_time + (g0 - 2) as f64 * hop_time;
    let retained_start_sample = start_index as i128 * chunk_size as i128;
    let stream_start_sample = retained_start_sample + i128::from(g0) * i128::from(hop_samples);

    let start_chunk = ((t_lo - reference_time) / hop_time).ceil() as i64;
    let start_chunk = start_chunk.max(0);
    let mut end_chunk = ((t_hi - reference_time) / hop_time).ceil() as i64;
    if end_chunk <= start_chunk {
        end_chunk = start_chunk + 1;
    }
    let output_chunks_needed = (end_chunk - start_chunk) as usize;
    // Istft emits one K-sample output row per pair of STFT rows. Each output
    // row spans two hop-grid chunks.
    let istft_rows_needed = (end_chunk as usize).div_ceil(2) * 2;
    let stft_input_chunks = istft_rows_needed / 2;

    // Build the processing pipeline on the input format.
    let stft_result = match input_format {
        IqFormat::Cs8 => Stft::<i8>::new(device, fft_size)
            .map(StftKind::I8)
            .map_err(|error| ConvertError::Gpu(error.to_string()))?,
        IqFormat::F32 => Stft::<f32>::new(device, fft_size)
            .map(StftKind::F32)
            .map_err(|error| ConvertError::Gpu(error.to_string()))?,
        IqFormat::Cs16 { .. } => Stft::<i16>::new(device, fft_size, input_format.full_scale())
            .map(StftKind::I16)
            .map_err(|error| ConvertError::Gpu(error.to_string()))?,
    };
    let mut stft = stft_result;
    let mut istft = Istft::new(
        device,
        start_bin,
        n_bins,
        left_pad,
        right_pad,
        synthesis_len,
        0.0,
    )
    .map_err(|error| ConvertError::Gpu(error.to_string()))?;

    // Adaptive batch size so all per-call GPU buffers stay modest.
    let mut batch_chunks = 32usize.min(stft_input_chunks.max(1));
    let buffer_cap = 32u64 * 1024 * 1024;
    loop {
        let rows = (2 * batch_chunks) as u64;
        let stft_output = rows * fft_size as u64 * 8;
        let istft_scratch = istft.scratch_size(rows);
        let istft_output = batch_chunks as u64 * synthesis_len as u64 * 8;
        let input_bytes =
            batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64;
        let too_large = stft_output > buffer_cap
            || istft_scratch > buffer_cap
            || istft_output > buffer_cap
            || input_bytes > buffer_cap
            || rows > 65_535;
        if !too_large || batch_chunks == 1 {
            break;
        }
        batch_chunks /= 2;
    }
    if batch_chunks == 0 {
        batch_chunks = 1;
    }
    let max_rows = 2 * batch_chunks;

    let input_bytes_max =
        batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64;
    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert input"),
        size: input_bytes_max.max(4),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stft_output_bytes = max_rows as u64 * fft_size as u64 * 8;
    let stft_output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert STFT output"),
        size: stft_output_bytes.max(4),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let stft_scratch_bytes = stft.scratch_size(batch_chunks as u64);
    let stft_scratch_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert STFT scratch"),
        size: stft_scratch_bytes.max(4),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let istft_scratch_bytes = istft.scratch_size(max_rows as u64);
    let istft_scratch: [wgpu::Buffer; 2] = std::array::from_fn(|index| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "Clip convert ISTFT scratch 0"
            } else {
                "Clip convert ISTFT scratch 1"
            }),
            size: istft_scratch_bytes.max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let output_bytes_per_chunk = synthesis_len as u64 * 8;
    let max_output_bytes = batch_chunks as u64 * output_bytes_per_chunk;
    let istft_output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert ISTFT output"),
        size: max_output_bytes.max(4),
        usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert readback"),
        size: max_output_bytes.max(4),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut chunks = ChunkedDeque::starting_at(start_chunk as isize);
    let output_format = request.output_format;
    let mut produced_chunks = 0usize;
    let mut input_chunk_position = 0usize;
    let total_input_chunks = stft_input_chunks;
    let mut current_output_chunk = 0usize;

    while input_chunk_position < total_input_chunks {
        let batch = batch_chunks.min(total_input_chunks - input_chunk_position);
        let rows = 2 * batch;
        let sample_count = batch * fft_size;
        let start_sample = stream_start_sample
            + i128::from(input_chunk_position as i64) * i128::from(fft_size as i64);
        let mut input_bytes = vec![0u8; sample_count * input_format.bytes_per_sample()];
        fill_clip_bytes(
            clip,
            input_format,
            start_sample,
            sample_count,
            &mut input_bytes,
        )?;
        queue.write_buffer(&input_buffer, 0, &input_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip convert batch"),
        });
        let stft_input_slice = input_buffer.slice(0..input_bytes.len() as u64);
        let stft_scratch_slice = stft_scratch_buffer.slice(..);
        encode_forward(
            &mut stft,
            device,
            stft_input_slice,
            &stft_output_buffer,
            stft_scratch_slice,
            batch as u64,
            fft_size as u64,
            &mut encoder,
        )?;
        let stft_rows = rows as u64;
        let istft_input_bytes = stft_rows * fft_size as u64 * 8;
        let batch_output_bytes = batch as u64 * output_bytes_per_chunk;
        istft
            .encode(
                device,
                TypedBufferSlice::<Complex<f32>>::new(
                    stft_output_buffer.slice(0..istft_input_bytes),
                    [stft_rows, fft_size as u64, 1],
                )
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
                TypedBufferSlice::<Complex<f32>>::new(
                    istft_output_buffer.slice(0..batch_output_bytes),
                    [batch as u64, synthesis_len as u64, 1],
                )
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
                [
                    istft_scratch[0].slice(..istft_scratch_bytes.max(1)),
                    istft_scratch[1].slice(..istft_scratch_bytes.max(1)),
                ],
                &mut encoder,
            )
            .map_err(|error| ConvertError::Gpu(error.to_string()))?;
        encoder.copy_buffer_to_buffer(
            &istft_output_buffer,
            0,
            &staging_buffer,
            0,
            batch_output_bytes,
        );
        queue.submit([encoder.finish()]);

        let mapped = read_staging(device, &staging_buffer, batch_output_bytes)?;
        let samples = bytemuck_cast_f32(&mapped);
        for local_chunk in 0..batch {
            let output_chunk = current_output_chunk + local_chunk;
            let base = output_chunk_base(local_chunk, synthesis_len);
            let half_a_start = output_chunk * 2;
            let half_b_start = half_a_start + 1;
            for (half_index, offset) in
                [(half_a_start, base), (half_b_start, base + new_chunk_size)]
            {
                if half_index >= start_chunk as usize && half_index < end_chunk as usize {
                    let slice = &samples[offset..offset + new_chunk_size];
                    chunks.push_back(Chunk::new(convert_samples(slice, output_format)));
                    produced_chunks += 1;
                }
            }
        }
        current_output_chunk += batch;
        input_chunk_position += batch;
    }

    if produced_chunks != output_chunks_needed {
        return Err(ConvertError::Gpu(format!(
            "conversion produced {produced_chunks} chunks, expected {output_chunks_needed}"
        )));
    }
    // Ensure sequential push_back wrote exactly the requested chunk range.
    if chunks.start_index() != start_chunk as isize || chunks.end_index() != end_chunk as isize {
        return Err(ConvertError::Gpu(
            "conversion chunk range did not match the requested time range".to_string(),
        ));
    }

    let converted = Clip {
        descriptor: ClipDescriptor {
            name,
            frequency: new_center_frequency,
            sample_rate: new_sample_rate,
            reference_time,
            chunk_size: new_chunk_size,
            fft_size: fft_size_new,
            averaging_count,
        },
        chunks,
    };
    let metadata = ConvertMetadata {
        fft_size,
        bin_count: n_bins,
        bin_width_hz: bin_width,
        time_range: [
            reference_time + start_chunk as f64 * hop_time,
            reference_time + end_chunk as f64 * hop_time,
        ],
        frequency_range: [actual_low_frequency, actual_high_frequency],
        center_frequency: new_center_frequency,
        sample_rate: new_sample_rate,
        chunk_size: new_chunk_size,
        chunk_count: output_chunks_needed,
        sample_format: output_format.as_str().to_string(),
        full_scale: output_format.full_scale(),
    };
    Ok((converted, metadata))
}

enum StftKind {
    I8(Stft<i8>),
    I16(Stft<i16>),
    F32(Stft<f32>),
}

impl StftKind {
    fn scratch_size(&self, chunks: u64) -> u64 {
        match self {
            StftKind::I8(processor) => processor.scratch_size(chunks),
            StftKind::I16(processor) => processor.scratch_size(chunks),
            StftKind::F32(processor) => processor.scratch_size(chunks),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_forward(
    stft: &mut StftKind,
    device: &wgpu::Device,
    input: wgpu::BufferSlice<'_>,
    output: &wgpu::Buffer,
    scratch: wgpu::BufferSlice<'_>,
    chunks: u64,
    fft_size: u64,
    encoder: &mut wgpu::CommandEncoder,
) -> Result<(), ConvertError> {
    let frames = 2 * chunks;
    let output_bytes = frames * fft_size * 8;
    let shape = [chunks, fft_size, 1];
    let out_shape = [frames, fft_size, 1];
    let result = match stft {
        StftKind::I8(processor) => processor.encode(
            device,
            TypedBufferSlice::<Complex<i8>>::new(input, shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            TypedBufferSlice::<Complex<f32>>::new(output.slice(0..output_bytes), out_shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            scratch,
            encoder,
        ),
        StftKind::I16(processor) => processor.encode(
            device,
            TypedBufferSlice::<Complex<i16>>::new(input, shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            TypedBufferSlice::<Complex<f32>>::new(output.slice(0..output_bytes), out_shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            scratch,
            encoder,
        ),
        StftKind::F32(processor) => processor.encode(
            device,
            TypedBufferSlice::<Complex<f32>>::new(input, shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            TypedBufferSlice::<Complex<f32>>::new(output.slice(0..output_bytes), out_shape)
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            scratch,
            encoder,
        ),
    };
    result.map_err(|error| ConvertError::Gpu(error.to_string()))
}

/// Copy `samples` raw input samples starting at `start_sample` (relative to
/// the clip's reference time) into `out`, zero-filling anything outside the
/// retained clip range.
fn fill_clip_bytes(
    clip: &Clip,
    format: IqFormat,
    start_sample: i128,
    samples: usize,
    out: &mut [u8],
) -> Result<(), ConvertError> {
    out.fill(0);
    if samples == 0 {
        return Ok(());
    }
    let descriptor = &clip.descriptor;
    let chunk_size = descriptor.chunk_size as i128;
    if chunk_size <= 0 {
        return Err(ConvertError::EmptyClip);
    }
    let bytes_per_sample = format.bytes_per_sample();
    let retained_start = clip.chunks.start_index() as i128 * chunk_size;
    let retained_end = clip.chunks.end_index() as i128 * chunk_size;
    let range_end = start_sample + samples as i128;
    let mut position = start_sample.max(retained_start);
    let copy_end = range_end.min(retained_end);
    while position < copy_end {
        let chunk_index = position.div_euclid(chunk_size) as isize;
        let chunk_start = chunk_index as i128 * chunk_size;
        let intra = (position - chunk_start) as usize;
        let chunk = clip
            .chunks
            .get(chunk_index)
            .ok_or(ConvertError::EmptyClip)?;
        let data = IqFormat::bytes_of(chunk.as_ref());
        let chunk_span = (chunk_start + chunk_size - position)
            .min(copy_end - position)
            .max(0) as usize;
        let available = data
            .len()
            .saturating_sub(intra.saturating_mul(bytes_per_sample))
            / bytes_per_sample;
        let take = chunk_span.min(available);
        if take > 0 {
            let dst_start = (position - start_sample) as usize * bytes_per_sample;
            let src_start = intra * bytes_per_sample;
            let length = take * bytes_per_sample;
            out[dst_start..dst_start + length]
                .copy_from_slice(&data[src_start..src_start + length]);
        }
        position += chunk_span.max(1) as i128;
    }
    Ok(())
}

fn output_chunk_base(local_chunk: usize, synthesis_len: usize) -> usize {
    local_chunk * synthesis_len
}

fn bytemuck_cast_f32(bytes: &[u8]) -> Vec<Complex<f32>> {
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            Complex::new(re, im)
        })
        .collect()
}

fn convert_samples(samples: &[Complex<f32>], format: ConvertOutputFormat) -> RawIqSamples {
    match format {
        ConvertOutputFormat::F32 => RawIqSamples::CF32(samples.to_vec().into_boxed_slice()),
        ConvertOutputFormat::I8 => {
            let converted = samples
                .iter()
                .map(|sample| {
                    let clamp = |value: f32| {
                        if value.is_finite() {
                            (value * 128.0).round().clamp(-128.0, 127.0) as i8
                        } else {
                            0
                        }
                    };
                    Complex::new(clamp(sample.re), clamp(sample.im))
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            RawIqSamples::CS8(converted)
        }
        ConvertOutputFormat::I16 { full_scale } => {
            let scale = f64::from(full_scale);
            let converted = samples
                .iter()
                .map(|sample| {
                    let clamp = |value: f32| {
                        if value.is_finite() {
                            (f64::from(value) * scale).round().clamp(-32768.0, 32767.0) as i16
                        } else {
                            0
                        }
                    };
                    Complex::new(clamp(sample.re), clamp(sample.im))
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            RawIqSamples::cs16(converted, full_scale)
        }
    }
}

fn read_staging(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<u8>, ConvertError> {
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let slice = buffer.slice(0..bytes);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| ConvertError::Gpu(error.to_string()))?;
    match receiver.recv() {
        Ok(Ok(())) => {
            let view = slice
                .get_mapped_range()
                .map_err(|error| ConvertError::Gpu(error.to_string()))?;
            let data = view.to_vec();
            drop(view);
            buffer.unmap();
            Ok(data)
        }
        Ok(Err(error)) => Err(ConvertError::Gpu(error.to_string())),
        Err(error) => Err(ConvertError::Gpu(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("clip convert test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn tone_clip(sample_rate: f64, chunks: usize, chunk_size: usize) -> Clip {
        let mut deque = ChunkedDeque::new();
        for chunk_index in 0..chunks {
            let samples = (0..chunk_size)
                .map(|index| {
                    let n = (chunk_index * chunk_size + index) as f32;
                    let phase = std::f32::consts::TAU * n * 3.0 / chunk_size as f32;
                    Complex::new(0.25 * phase.cos(), 0.25 * phase.sin())
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            deque.push_back(Chunk::new(RawIqSamples::CF32(samples)));
        }
        Clip {
            descriptor: ClipDescriptor {
                name: "tone".into(),
                frequency: 100e6,
                sample_rate,
                reference_time: 0.0,
                chunk_size,
                fft_size: 128,
                averaging_count: 4,
            },
            chunks: deque,
        }
    }

    #[test]
    fn convert_full_band_round_trips_samples() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip conversion test");
            return;
        };
        let sample_rate = 1024.0;
        let chunk_size = 1024;
        let original = tone_clip(sample_rate, 4, chunk_size);
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: None,
            frequency_high: None,
            fft_size: 128,
            output_format: ConvertOutputFormat::F32,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &original,
            "converted".into(),
            &request,
            SpectrogramTargets::default(),
            128 * 1024 * 1024,
        )
        .unwrap();
        eprintln!("metadata: {metadata:?}");
        assert_eq!(metadata.fft_size, 128);
        assert_eq!(metadata.bin_count, 128);
        assert!((metadata.sample_rate - sample_rate).abs() < 1e-9);
        assert!((metadata.center_frequency - 100e6).abs() < 1e-3);
        // Compare reconstructed samples near the middle of the clip.
        let mut converted_samples = Vec::new();
        for chunk in converted.chunks.iter() {
            match chunk.as_ref() {
                RawIqSamples::CF32(samples) => converted_samples.extend_from_slice(samples),
                _ => panic!("expected f32"),
            }
        }
        let mut original_samples = Vec::new();
        for chunk in original.chunks.iter() {
            if let RawIqSamples::CF32(samples) = chunk.as_ref() {
                original_samples.extend_from_slice(samples);
            }
        }
        let start_time = converted
            .descriptor
            .time(converted.chunks.start_index() as f64);
        assert!((0.0..0.5).contains(&start_time), "start {start_time}");
        let start_sample = (start_time * sample_rate).round() as usize;
        let mut worst = 0.0f32;
        for i in 100..(original_samples
            .len()
            .min(converted_samples.len() + start_sample)
            - 100)
        {
            if i >= start_sample {
                let c = converted_samples[i - start_sample];
                let o = original_samples[i];
                worst = worst.max((c.re - o.re).abs()).max((c.im - o.im).abs());
            }
        }
        eprintln!("worst sample error {worst}");
        assert!(worst < 5e-2, "worst error {worst}");
    }

    fn multi_tone_clip(
        sample_rate: f64,
        chunks: usize,
        chunk_size: usize,
        tones: &[(f64, f32)],
    ) -> Clip {
        let mut deque = ChunkedDeque::new();
        let mut sample_index = 0usize;
        for _ in 0..chunks {
            let samples = (0..chunk_size)
                .map(|i| {
                    let t = (sample_index + i) as f64 / sample_rate;
                    let mut value = Complex::new(0.0f32, 0.0f32);
                    for &(frequency, amplitude) in tones {
                        let phase = std::f64::consts::TAU * frequency * t;
                        value += Complex::new(
                            amplitude * phase.cos() as f32,
                            amplitude * phase.sin() as f32,
                        );
                    }
                    value
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            sample_index += chunk_size;
            deque.push_back(Chunk::new(RawIqSamples::CF32(samples)));
        }
        Clip {
            descriptor: ClipDescriptor {
                name: "tones".into(),
                frequency: 100e6,
                sample_rate,
                reference_time: 0.0,
                chunk_size,
                fft_size: 128,
                averaging_count: 4,
            },
            chunks: deque,
        }
    }

    fn decode_f32(clip: &Clip) -> Vec<Complex<f32>> {
        let mut out = Vec::new();
        for chunk in clip.chunks.iter() {
            match chunk.as_ref() {
                RawIqSamples::CF32(samples) => out.extend_from_slice(samples),
                RawIqSamples::CS16 {
                    samples,
                    full_scale,
                } => {
                    for sample in samples.iter() {
                        out.push(Complex::new(
                            f32::from(sample.re) / *full_scale,
                            f32::from(sample.im) / *full_scale,
                        ));
                    }
                }
                RawIqSamples::CS8(samples) => {
                    for sample in samples.iter() {
                        out.push(Complex::new(
                            f32::from(sample.re) / 128.0,
                            f32::from(sample.im) / 128.0,
                        ));
                    }
                }
            }
        }
        out
    }

    fn default_targets() -> SpectrogramTargets {
        SpectrogramTargets::default()
    }

    #[test]
    fn convert_frequency_range_selects_bins_and_recenters() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(sample_rate, 4, 1024, &[(64.0, 0.25), (-128.0, 0.25)]);
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: Some(100e6 + 40.0),
            frequency_high: Some(100e6 + 88.0),
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "band".into(),
            &request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        // Bins centered at +48, +64, +80 Hz -> odd count -> K=4, rate 64 Hz.
        assert_eq!(metadata.bin_count, 3);
        assert!((metadata.sample_rate - 64.0).abs() < 1e-9);
        assert!((metadata.center_frequency - (100e6 + 64.0)).abs() < 1e-6);
        assert_eq!(metadata.frequency_range, [100e6 + 32.0, 100e6 + 96.0]);
        let samples = decode_f32(&converted);
        // Skip edges where the truncated frame block ramps.
        let interior = &samples[32..samples.len() - 32];
        let power: f32 = interior.iter().map(|s| s.norm_sqr()).sum::<f32>() / interior.len() as f32;
        let rms = power.sqrt();
        eprintln!("band rms {rms}");
        assert!((rms - 0.25).abs() < 0.03, "rms {rms}");
        // The selected tone is at the new center, so the baseband samples are
        // nearly constant.
        let mean = interior
            .iter()
            .fold(Complex::new(0.0f32, 0.0f32), |acc, s| acc + *s)
            / interior.len() as f32;
        assert!(mean.norm() > 0.22, "mean magnitude {}", mean.norm());
        let variance =
            interior.iter().map(|s| (*s - mean).norm_sqr()).sum::<f32>() / interior.len() as f32;
        assert!(variance.sqrt() < 0.05, "ripple {}", variance.sqrt());
    }

    #[test]
    fn convert_time_range_crops_to_snapped_bounds() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(sample_rate, 4, 1024, &[(64.0, 0.25)]);
        let request = ConvertRequest {
            time_start: Some(1.0),
            time_end: Some(2.0),
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "crop".into(),
            &request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        assert!((metadata.time_range[0] - 1.0).abs() < 1e-9);
        assert!((metadata.time_range[1] - 2.0).abs() < 1e-9);
        let samples = decode_f32(&converted);
        assert_eq!(samples.len(), 1024);
        let mut original = Vec::new();
        for chunk in clip.chunks.iter() {
            if let RawIqSamples::CF32(samples) = chunk.as_ref() {
                original.extend_from_slice(samples);
            }
        }
        let mut worst = 0.0f32;
        for (index, actual) in samples.iter().enumerate() {
            let expected = original[1024 + index];
            worst = worst.max((actual.re - expected.re).abs());
            worst = worst.max((actual.im - expected.im).abs());
        }
        eprintln!("crop worst {worst}");
        assert!(worst < 0.01, "worst {worst}");

        // Partial bounds: omitted start means clip start; omitted high frequency
        // means clip upper edge.
        let partial = ConvertRequest {
            time_start: None,
            time_end: Some(2.0),
            frequency_low: Some(100e6),
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "partial".into(),
            &partial,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(metadata.time_range[0], 0.0);
        assert!((metadata.time_range[1] - 2.0).abs() < 1e-9);
        assert_eq!(metadata.bin_count, 32);
        assert!((metadata.sample_rate - 512.0).abs() < 1e-9);
        assert!((metadata.center_frequency - (100e6 + 256.0)).abs() < 1e-6);
        assert!(!converted.chunks.is_empty());
    }

    #[test]
    fn convert_output_formats_encode_with_expected_full_scale() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(sample_rate, 2, 1024, &[(64.0, 0.25)]);
        let base = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
        };
        for (format, tolerance, expected_scale) in [
            (ConvertOutputFormat::I8, 0.02, None),
            (
                ConvertOutputFormat::I16 { full_scale: 2048.0 },
                0.002,
                Some(2048.0),
            ),
            (
                ConvertOutputFormat::I16 { full_scale: 512.0 },
                0.005,
                Some(512.0),
            ),
        ] {
            let request = ConvertRequest {
                output_format: format,
                ..base.clone()
            };
            let (converted, metadata) = convert_clip(
                &device,
                &queue,
                &clip,
                "encoded".into(),
                &request,
                default_targets(),
                128 * 1024 * 1024,
            )
            .unwrap();
            assert_eq!(metadata.full_scale, expected_scale);
            let decoded = decode_f32(&converted);
            let mut original = Vec::new();
            for chunk in clip.chunks.iter() {
                if let RawIqSamples::CF32(samples) = chunk.as_ref() {
                    original.extend_from_slice(samples);
                }
            }
            let mut worst = 0.0f32;
            for (index, actual) in decoded.iter().enumerate() {
                if index >= original.len() {
                    break;
                }
                let expected = original[index];
                worst = worst.max((actual.re - expected.re).abs());
                worst = worst.max((actual.im - expected.im).abs());
            }
            assert!(
                worst < tolerance,
                "format {format:?}: worst {worst} >= {tolerance}"
            );
        }
    }

    #[test]
    fn convert_accepts_cs16_input_with_custom_full_scale_and_errors() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let original = multi_tone_clip(sample_rate, 2, 1024, &[(64.0, 0.25)]);
        // Build a CS16 copy with full_scale 2048.
        let mut cs16_clip = original.clone();
        cs16_clip.descriptor.name = "cs16".into();
        let mut deque = ChunkedDeque::new();
        for chunk in original.chunks.iter() {
            if let RawIqSamples::CF32(samples) = chunk.as_ref() {
                let converted = samples
                    .iter()
                    .map(|s| {
                        Complex::new(
                            (f64::from(s.re) * 2048.0).round() as i16,
                            (f64::from(s.im) * 2048.0).round() as i16,
                        )
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                deque.push_back(Chunk::new(RawIqSamples::cs16(converted, 2048.0)));
            }
        }
        cs16_clip.chunks = deque;
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
        };
        let (converted, _) = convert_clip(
            &device,
            &queue,
            &cs16_clip,
            "out".into(),
            &request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        let decoded = decode_f32(&converted);
        let mut worst = 0.0f32;
        for (index, actual) in decoded.iter().enumerate() {
            let expected = {
                let chunk = original.chunks.get(0).unwrap();
                match chunk.as_ref() {
                    RawIqSamples::CF32(samples) => samples[index % 1024],
                    _ => unreachable!(),
                }
            };
            if index >= 1024 {
                break;
            }
            worst = worst.max((actual.re - expected.re).abs());
            worst = worst.max((actual.im - expected.im).abs());
        }
        assert!(worst < 0.002, "cs16 input error {worst}");

        let bad = ConvertRequest {
            fft_size: 6,
            ..request.clone()
        };
        assert!(matches!(
            convert_clip(
                &device,
                &queue,
                &cs16_clip,
                "bad".into(),
                &bad,
                default_targets(),
                128 * 1024 * 1024,
            ),
            Err(ConvertError::InvalidSettings(_))
        ));
        let out_of_band = ConvertRequest {
            frequency_low: Some(90e6),
            ..request
        };
        assert!(matches!(
            convert_clip(
                &device,
                &queue,
                &cs16_clip,
                "bad".into(),
                &out_of_band,
                default_targets(),
                128 * 1024 * 1024,
            ),
            Err(ConvertError::InvalidSettings(_))
        ));
    }
}
