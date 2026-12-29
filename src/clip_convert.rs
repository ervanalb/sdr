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
//! `fft_size / (2 * sample_rate)` in time). Bounds may extend beyond the clip:
//! samples outside the retained time range and spectral bins outside the source
//! FFT band are zero-filled.
//!
//! Conversion and in-place region edits run entirely on the GPU: input batches
//! are copied from the clip's stored chunk buffers, converted output is
//! written directly into new GPU chunk buffers (or scattered back into edited
//! chunk buffers), and only zero/noise spectrum masking, sample-format
//! conversion, and scatter copies are encoded on the GPU without host
//! readbacks.

use crate::{
    ByteCopy, Istft, SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit, Stft,
    TypedBufferSlice,
};
use crate::{
    batch::IqFormat,
    chunked_deque::ChunkedDeque,
    clip_gpu::{ConvertStage, copy_bytes, copy_clip_samples},
    document::{Chunk, ClipData, ClipDescriptor},
    spectrogram_config::{MIN_FFT_SIZE, SpectrogramTargets, resolve_for_device},
};
use num_complex::Complex;
use std::fmt;
use wgpu::BufferUsages;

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

    /// Storage bytes per complex sample in the converted clip.
    pub fn bytes_per_sample(self) -> usize {
        match self {
            ConvertOutputFormat::I8 => 2,
            ConvertOutputFormat::I16 { .. } => 4,
            ConvertOutputFormat::F32 => 8,
        }
    }

    fn iq_format(self) -> IqFormat {
        match self {
            ConvertOutputFormat::I8 => IqFormat::Cs8,
            ConvertOutputFormat::I16 { full_scale } => IqFormat::cs16(full_scale),
            ConvertOutputFormat::F32 => IqFormat::F32,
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
    /// Time offset in seconds applied to the converted clip's placement.
    pub delta_t: f64,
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

/// In-place region replacement mode for a clip.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum ClipEditKind {
    Zero,
    Noise,
}

impl ClipEditKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ClipEditKind::Zero => "zero",
            ClipEditKind::Noise => "noise",
        }
    }
}

/// Parameters for one in-place clip region edit. `None` bounds extend to the
/// clip edges. The selected time/frequency region is edited through a
/// full-band STFT using `fft_size`; the clip's descriptor and chunk layout do
/// not change.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEditRequest {
    pub time_start: Option<f64>,
    pub time_end: Option<f64>,
    pub frequency_low: Option<f64>,
    pub frequency_high: Option<f64>,
    pub fft_size: usize,
}

/// Metadata describing a completed in-place region edit.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ClipEditMetadata {
    pub kind: ClipEditKind,
    pub fft_size: usize,
    pub bin_count: usize,
    pub bin_width_hz: f64,
    pub time_range: [f64; 2],
    pub frequency_range: [f64; 2],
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

/// Geometry and storage layout of a conversion resolved from a clip and
/// request's bounds and STFT size.
///
/// Output chunk layout depends only on the source clip and request geometry,
/// not on the output datatype, so this also estimates the converted clip size
/// before GPU work runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvertPlan {
    pub input_format: IqFormat,
    pub fft_size: usize,
    pub bin_width: f64,
    pub bin_count: usize,
    pub input_start_bin: usize,
    pub input_bin_count: usize,
    pub synthesis_len: usize,
    pub left_pad: usize,
    pub right_pad: usize,
    pub new_chunk_size: usize,
    pub new_sample_rate: f64,
    pub new_center_frequency: f64,
    pub actual_low_frequency: f64,
    pub actual_high_frequency: f64,
    pub hop_time: f64,
    pub reference_time: f64,
    /// Time offset in seconds applied when placing the converted clip.
    pub delta_t: f64,
    pub stream_start_sample: i128,
    pub start_chunk: i64,
    pub end_chunk: i64,
    pub output_chunks_needed: usize,
    pub stft_input_chunks: usize,
}

impl ConvertPlan {
    /// Reference time of the output clip, including [`Self::delta_t`].
    pub fn output_reference_time(&self) -> f64 {
        self.reference_time + self.delta_t
    }

    /// Document time range spanned by the converted clip's chunks.
    pub fn output_time_range(&self) -> (f64, f64) {
        let reference_time = self.output_reference_time();
        (
            reference_time + self.start_chunk as f64 * self.hop_time,
            reference_time + self.end_chunk as f64 * self.hop_time,
        )
    }

    /// Payload bytes the converted clip will occupy in `output_format`.
    pub fn output_bytes(&self, output_format: ConvertOutputFormat) -> u64 {
        (self.output_chunks_needed as u64)
            .saturating_mul(self.new_chunk_size as u64)
            .saturating_mul(output_format.bytes_per_sample() as u64)
    }
}

/// Resolve the STFT bin selection, synthesis length, and output chunk layout
/// for converting `clip` with `request`'s bounds and STFT size.
pub fn plan_conversion(
    clip: &ClipData,
    request: &ConvertRequest,
) -> Result<ConvertPlan, ConvertError> {
    /// Upper bound on a converted band width, keeping synthesis planning and
    /// GPU buffer allocation bounded for extreme requests.
    const MAX_CONVERT_BAND_BINS: usize = 1 << 20;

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
    let input_format = first_chunk.format();
    if input_format.full_scale() <= 0.0 || !input_format.full_scale().is_finite() {
        return Err(ConvertError::InvalidSettings(
            "clip sample full_scale must be finite and positive".to_string(),
        ));
    }

    let retained_start_time = descriptor.time(start_index as f64);
    let retained_end_time = descriptor.time(end_index as f64);
    if !request.delta_t.is_finite() {
        return Err(ConvertError::InvalidSettings(
            "delta_t must be finite".to_string(),
        ));
    }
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
    let t_lo = request.time_start.unwrap_or(retained_start_time);
    let t_hi = request.time_end.unwrap_or(retained_end_time);
    if !(t_hi > t_lo) {
        return Err(ConvertError::InvalidSettings(format!(
            "time range {t_lo}..{t_hi} must be increasing"
        )));
    }

    let band_min = descriptor.freq_min();
    let band_max = descriptor.freq_max();
    if !(band_max > band_min) {
        return Err(ConvertError::InvalidSettings(
            "clip band is not increasing".to_string(),
        ));
    }
    let f_low = request.frequency_low.unwrap_or(band_min);
    let f_high = request.frequency_high.unwrap_or(band_max);
    if !(f_high > f_low) {
        return Err(ConvertError::InvalidSettings(format!(
            "frequency range {f_low}..{f_high} must be increasing"
        )));
    }

    let bin_width = sample_rate / fft_size as f64;
    let half_bins = fft_size as f64 / 2.0;
    let first_bin_f = ((f_low - descriptor.frequency) / bin_width + half_bins).ceil();
    let last_bin_f = ((f_high - descriptor.frequency) / bin_width + half_bins).floor();
    // Keep float-to-int conversion well inside the exactly representable range
    // and reject bands too wide to synthesize.
    let bin_limit = 9.0e15;
    if !first_bin_f.is_finite()
        || !last_bin_f.is_finite()
        || first_bin_f.abs() > bin_limit
        || last_bin_f.abs() > bin_limit
    {
        return Err(ConvertError::InvalidSettings(
            "frequency range cannot be mapped to STFT bins".to_string(),
        ));
    }
    let max_valid_bin = fft_size as i64 - 1;
    let first_bin_limit = if f_low >= band_min { 0 } else { i64::MIN };
    let last_bin_limit = if f_high <= band_max {
        max_valid_bin
    } else {
        i64::MAX
    };
    let (first_bin, last_bin) = if first_bin_f <= last_bin_f {
        (
            (first_bin_f as i64).max(first_bin_limit),
            (last_bin_f as i64).min(last_bin_limit),
        )
    } else {
        // A range narrower than one bin still selects the bin containing its
        // midpoint.
        let midpoint = 0.5 * (f_low + f_high);
        let bin = ((midpoint - descriptor.frequency) / bin_width + half_bins).round();
        if !bin.is_finite() || bin.abs() > bin_limit {
            return Err(ConvertError::InvalidSettings(
                "frequency range cannot be mapped to STFT bins".to_string(),
            ));
        }
        let bin = (bin as i64).clamp(first_bin_limit, last_bin_limit);
        (bin, bin)
    };
    let bin_count_i64 = last_bin
        .checked_sub(first_bin)
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| {
            ConvertError::InvalidSettings("frequency range selects too many STFT bins".to_string())
        })?;
    let bin_count = usize::try_from(bin_count_i64).map_err(|_| {
        ConvertError::InvalidSettings("frequency range selects too many STFT bins".to_string())
    })?;
    if bin_count == 0 || bin_count > MAX_CONVERT_BAND_BINS {
        return Err(ConvertError::InvalidSettings(format!(
            "frequency range selects {bin_count} STFT bins; at most \
             {MAX_CONVERT_BAND_BINS} are supported"
        )));
    }

    // The inverse transform length K must be even. An odd bin count adds one
    // zero guard bin on the low-frequency side, keeping DC on the middle
    // selected bin.
    let guard = usize::from(!bin_count.is_multiple_of(2));
    let synthesis_len = bin_count + guard;
    let new_chunk_size = synthesis_len / 2;
    let dc_input_bin = first_bin + (synthesis_len / 2) as i64 - guard as i64;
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

    // Only bins inside the source FFT band hold data; requested bins outside
    // it become zero padding around the selected input bins.
    let valid_first = first_bin.max(0);
    let valid_last = last_bin.min(max_valid_bin);
    let (input_start_bin, input_bin_count, left_pad, right_pad) = if valid_first <= valid_last {
        let input_start_bin = valid_first as usize;
        let input_bin_count = (valid_last - valid_first + 1) as usize;
        let left_pad = guard + (valid_first - first_bin) as usize;
        let right_pad = synthesis_len - left_pad - input_bin_count;
        (input_start_bin, input_bin_count, left_pad, right_pad)
    } else {
        // The requested band lies entirely outside the source FFT band.
        (0, 0, 0, synthesis_len)
    };

    // Time grid of the STFT frames and of the converted clip's chunks.
    let hop_samples = (fft_size / 2) as i64;
    let hop_time = hop_samples as f64 / sample_rate;
    // Pick an even global start frame at least two frames before the requested
    // start so the first needed frames have full overlap context. Even parity
    // matches Istft's odd-row phase correction. Negative frames before the
    // retained clip are zero-filled.
    let u = (t_lo - retained_start_time) / hop_time;
    if !u.is_finite() || u.abs() > 9.0e15 {
        return Err(ConvertError::InvalidSettings(
            "time range cannot be mapped to STFT frames".to_string(),
        ));
    }
    let mut g0 = u.floor() as i64;
    if g0.rem_euclid(2) != 0 {
        g0 -= 1;
    }
    g0 -= 2;
    let g0 = g0 - g0.rem_euclid(2);

    let reference_time = retained_start_time + (g0 - 2) as f64 * hop_time;
    let retained_start_sample = start_index as i128 * chunk_size as i128;
    let stream_start_sample = retained_start_sample + i128::from(g0) * i128::from(hop_samples);

    let start_chunk_f = ((t_lo - reference_time) / hop_time).ceil();
    let end_chunk_f = ((t_hi - reference_time) / hop_time).ceil();
    if !start_chunk_f.is_finite()
        || !end_chunk_f.is_finite()
        || start_chunk_f.abs() > 9.0e15
        || end_chunk_f.abs() > 9.0e15
    {
        return Err(ConvertError::InvalidSettings(
            "time range cannot be mapped to STFT frames".to_string(),
        ));
    }
    let start_chunk = (start_chunk_f as i64).max(0);
    let mut end_chunk = end_chunk_f as i64;
    if end_chunk <= start_chunk {
        end_chunk = start_chunk + 1;
    }
    let output_chunks_needed = (end_chunk - start_chunk) as usize;
    let output_reference_time = reference_time + request.delta_t;
    if !output_reference_time.is_finite()
        || !(output_reference_time + start_chunk as f64 * hop_time).is_finite()
        || !(output_reference_time + end_chunk as f64 * hop_time).is_finite()
    {
        return Err(ConvertError::InvalidSettings(
            "delta_t places the converted clip at a non-finite time".to_string(),
        ));
    }
    // Istft emits one K-sample output row per pair of STFT rows. Each output
    // row spans two hop-grid chunks.
    let istft_rows_needed = (end_chunk as usize).div_ceil(2) * 2;
    let stft_input_chunks = istft_rows_needed / 2;

    Ok(ConvertPlan {
        input_format,
        fft_size,
        bin_width,
        bin_count,
        input_start_bin,
        input_bin_count,
        synthesis_len,
        left_pad,
        right_pad,
        new_chunk_size,
        new_sample_rate,
        new_center_frequency,
        actual_low_frequency,
        actual_high_frequency,
        hop_time,
        reference_time,
        delta_t: request.delta_t,
        stream_start_sample,
        start_chunk,
        end_chunk,
        output_chunks_needed,
        stft_input_chunks,
    })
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
    clip: &ClipData,
    name: String,
    request: &ConvertRequest,
    spectrogram_targets: SpectrogramTargets,
    max_storage_binding_size: u64,
) -> Result<(ClipData, ConvertMetadata), ConvertError> {
    let plan = plan_conversion(clip, request)?;
    let input_format = plan.input_format;
    // Validate every retained chunk uses the same storage format before any
    // GPU work.
    for chunk in clip.chunks.iter() {
        if chunk.format() != input_format {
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

    let fft_size = plan.fft_size;
    let bin_width = plan.bin_width;
    let start_bin = plan.input_start_bin;
    let input_bin_count = plan.input_bin_count;
    let bin_count = plan.bin_count;
    let synthesis_len = plan.synthesis_len;
    let left_pad = plan.left_pad;
    let right_pad = plan.right_pad;
    let new_chunk_size = plan.new_chunk_size;
    let new_sample_rate = plan.new_sample_rate;
    let new_center_frequency = plan.new_center_frequency;
    let actual_low_frequency = plan.actual_low_frequency;
    let actual_high_frequency = plan.actual_high_frequency;
    let output_reference_time = plan.output_reference_time();
    let output_time_range = plan.output_time_range();
    let stream_start_sample = plan.stream_start_sample;
    let start_chunk = plan.start_chunk;
    let end_chunk = plan.end_chunk;
    let output_chunks_needed = plan.output_chunks_needed;
    let stft_input_chunks = plan.stft_input_chunks;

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
        input_bin_count,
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
        (batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64)
            .max(4)
            .next_multiple_of(4);
    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert input"),
        size: input_bytes_max,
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
    let output_format = request.output_format;
    let output_iq_format = output_format.iq_format();
    let output_bytes_per_sample = output_format.bytes_per_sample() as u64;
    let output_bytes_per_chunk = synthesis_len as u64 * output_bytes_per_sample;
    let max_output_bytes = batch_chunks as u64 * output_bytes_per_chunk;
    let istft_output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip convert ISTFT output"),
        size: (batch_chunks as u64 * synthesis_len as u64 * 8)
            .max(4)
            .next_multiple_of(4),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let converted_buffer = (output_format != ConvertOutputFormat::F32).then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Clip convert output"),
            size: max_output_bytes.max(4).next_multiple_of(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let mut copy = ByteCopy::new(device).map_err(|error| ConvertError::Gpu(error.to_string()))?;
    let mut convert = (output_format != ConvertOutputFormat::F32)
        .then(|| ConvertStage::new(device, output_iq_format))
        .transpose()
        .map_err(ConvertError::Gpu)?;
    let mut chunks = ChunkedDeque::starting_at(start_chunk as isize);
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

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip convert batch"),
        });
        copy_clip_samples(
            &mut copy,
            device,
            &mut encoder,
            clip,
            input_format,
            start_sample,
            sample_count as u64,
            &input_buffer,
        )
        .map_err(ConvertError::Gpu)?;
        encode_forward(
            &mut stft,
            device,
            input_buffer.slice(0..sample_count as u64 * input_format.bytes_per_sample() as u64),
            &stft_output_buffer,
            stft_scratch_buffer.slice(..),
            batch as u64,
            fft_size as u64,
            &mut encoder,
        )?;
        let stft_rows = rows as u64;
        let istft_input_bytes = stft_rows * fft_size as u64 * 8;
        let batch_output_samples = (batch * synthesis_len) as u64;
        let batch_output_bytes = batch_output_samples * 8;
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

        let source_buffer = match &converted_buffer {
            Some(buffer) => {
                convert
                    .as_mut()
                    .expect("conversion stage built with converted buffer")
                    .encode(
                        device,
                        &istft_output_buffer,
                        batch_output_samples,
                        buffer,
                        &mut encoder,
                    )
                    .map_err(ConvertError::Gpu)?;
                buffer
            }
            None => &istft_output_buffer,
        };

        for local_chunk in 0..batch {
            let output_chunk = current_output_chunk + local_chunk;
            let base = output_chunk_base(local_chunk, synthesis_len);
            let half_a_start = output_chunk * 2;
            let half_b_start = half_a_start + 1;
            for (half_index, offset) in
                [(half_a_start, base), (half_b_start, base + new_chunk_size)]
            {
                if half_index >= start_chunk as usize && half_index < end_chunk as usize {
                    let byte_len = new_chunk_size as u64 * output_bytes_per_sample;
                    let padded = byte_len.max(4).next_multiple_of(4);
                    let chunk_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Converted IQ chunk"),
                        size: padded,
                        usage: BufferUsages::STORAGE
                            | BufferUsages::COPY_SRC
                            | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    if padded > byte_len {
                        encoder.clear_buffer(&chunk_buffer, 0, Some(padded));
                    }
                    copy_bytes(
                        &mut copy,
                        device,
                        &mut encoder,
                        source_buffer,
                        offset as u64 * output_bytes_per_sample,
                        &chunk_buffer,
                        0,
                        byte_len,
                    )
                    .map_err(ConvertError::Gpu)?;
                    chunks.push_back(Chunk::from_gpu_buffer(
                        device,
                        queue,
                        chunk_buffer,
                        output_iq_format,
                        new_chunk_size,
                    ));
                    produced_chunks += 1;
                }
            }
        }
        queue.submit([encoder.finish()]);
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

    let converted = ClipData {
        descriptor: ClipDescriptor {
            name,
            direction: clip.descriptor.direction,
            frequency: new_center_frequency,
            sample_rate: new_sample_rate,
            reference_time: output_reference_time,
            chunk_size: new_chunk_size,
            fft_size: fft_size_new,
            averaging_count,
        },
        chunks,
    };
    let metadata = ConvertMetadata {
        fft_size,
        bin_count,
        bin_width_hz: bin_width,
        time_range: [output_time_range.0, output_time_range.1],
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

/// Target time-domain RMS amplitude for generated white noise.
const EDIT_NOISE_RMS: f32 = 0.2;

/// Resolve the valid STFT bins and snapped frequency range selected by an
/// edit request's frequency bounds.
fn edit_frequency_bin_range(
    descriptor: &ClipDescriptor,
    fft_size: usize,
    request: &ClipEditRequest,
) -> Result<(usize, usize, f64, f64), ConvertError> {
    let sample_rate = descriptor.sample_rate;
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(ConvertError::InvalidSettings(format!(
            "clip sample rate {sample_rate} is not positive"
        )));
    }
    for (name, value) in [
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
    let band_min = descriptor.freq_min();
    let band_max = descriptor.freq_max();
    if !(band_max > band_min) {
        return Err(ConvertError::InvalidSettings(
            "clip band is not increasing".to_string(),
        ));
    }
    let f_low = request.frequency_low.unwrap_or(band_min);
    let f_high = request.frequency_high.unwrap_or(band_max);
    if !(f_high > f_low) {
        return Err(ConvertError::InvalidSettings(format!(
            "frequency range {f_low}..{f_high} must be increasing"
        )));
    }
    let bin_width = sample_rate / fft_size as f64;
    let half_bins = fft_size as f64 / 2.0;
    let first_bin_f = ((f_low - descriptor.frequency) / bin_width + half_bins).ceil();
    let last_bin_f = ((f_high - descriptor.frequency) / bin_width + half_bins).floor();
    let bin_limit = 9.0e15;
    if !first_bin_f.is_finite()
        || !last_bin_f.is_finite()
        || first_bin_f.abs() > bin_limit
        || last_bin_f.abs() > bin_limit
    {
        return Err(ConvertError::InvalidSettings(
            "frequency range cannot be mapped to STFT bins".to_string(),
        ));
    }
    let max_valid_bin = fft_size as i64 - 1;
    let (first_bin, last_bin) = if first_bin_f <= last_bin_f {
        (first_bin_f as i64, last_bin_f as i64)
    } else {
        let midpoint = 0.5 * (f_low + f_high);
        let bin = ((midpoint - descriptor.frequency) / bin_width + half_bins).round();
        if !bin.is_finite() || bin.abs() > bin_limit {
            return Err(ConvertError::InvalidSettings(
                "frequency range cannot be mapped to STFT bins".to_string(),
            ));
        }
        (bin as i64, bin as i64)
    };
    if last_bin < 0 || first_bin > max_valid_bin {
        return Err(ConvertError::InvalidSettings(
            "frequency range does not overlap the clip band".to_string(),
        ));
    }
    let first_bin = first_bin.max(0) as usize;
    let last_bin = last_bin.min(max_valid_bin) as usize;
    let actual_low =
        descriptor.frequency + (first_bin as f64 - half_bins) * bin_width - 0.5 * bin_width;
    let actual_high =
        descriptor.frequency + (last_bin as f64 - half_bins) * bin_width + 0.5 * bin_width;
    Ok((first_bin, last_bin, actual_low, actual_high))
}

/// Replace a selected time-frequency region of `clip` in place with either
/// zeros or white noise.
///
/// The clip is processed with a full-band STFT over the requested time span,
/// selected frames and bins are replaced in the spectrum, and the full-band
/// inverse STFT is written back into the clip's existing chunks. Samples
/// outside the snapped selected time range and bins outside the selected band
/// keep their original values, and the clip descriptor is unchanged.
pub fn edit_clip_region(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clip: &ClipData,
    request: &ClipEditRequest,
    kind: ClipEditKind,
    seed: u64,
) -> Result<(ClipData, ClipEditMetadata), ConvertError> {
    let plan = plan_conversion(
        clip,
        &ConvertRequest {
            time_start: request.time_start,
            time_end: request.time_end,
            frequency_low: None,
            frequency_high: None,
            fft_size: request.fft_size,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
        },
    )?;
    let input_format = plan.input_format;
    for chunk in clip.chunks.iter() {
        if chunk.format() != input_format {
            return Err(ConvertError::InvalidSettings(
                "clip combines different IQ sample formats".to_string(),
            ));
        }
    }
    let (first_bin, last_bin, actual_low, actual_high) =
        edit_frequency_bin_range(&clip.descriptor, plan.fft_size, request)?;
    let bin_count = last_bin - first_bin + 1;

    let fft_size = plan.fft_size;
    let hop_samples = (fft_size / 2) as i128;
    let new_chunk_size = plan.new_chunk_size;
    let stream_start_sample = plan.stream_start_sample;
    let start_chunk = plan.start_chunk;
    let end_chunk = plan.end_chunk;
    let output_chunks_needed = plan.output_chunks_needed;
    let stft_input_chunks = plan.stft_input_chunks;
    let chunk_size = clip.descriptor.chunk_size as i128;
    let retained_start = clip.chunks.start_index() as i128 * chunk_size;
    let retained_end = clip.chunks.end_index() as i128 * chunk_size;
    let sel_start = stream_start_sample + (i128::from(start_chunk) - 2) * hop_samples;
    let sel_end = stream_start_sample + (i128::from(end_chunk) - 2) * hop_samples;
    if sel_start >= retained_end || sel_end <= retained_start {
        return Err(ConvertError::InvalidSettings(
            "time range does not overlap the clip".to_string(),
        ));
    }
    if !(retained_end > retained_start) {
        return Err(ConvertError::InvalidSettings(
            "clip has no retained samples".to_string(),
        ));
    }

    let total_rows = (2 * stft_input_chunks) as i128;
    let row_start = ((sel_start - stream_start_sample).div_euclid(hop_samples))
        .max(0)
        .min(total_rows);
    let row_end_raw = -((-(sel_end - stream_start_sample)).div_euclid(hop_samples)) + 1;
    let row_end = row_end_raw.max(row_start).min(total_rows);

    let mut stft = match input_format {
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
    let mut istft = Istft::new(device, 0, fft_size, 0, 0, fft_size, 0.0)
        .map_err(|error| ConvertError::Gpu(error.to_string()))?;
    let mut copy = ByteCopy::new(device).map_err(|error| ConvertError::Gpu(error.to_string()))?;
    let mut convert = (input_format != IqFormat::F32)
        .then(|| ConvertStage::new(device, input_format))
        .transpose()
        .map_err(ConvertError::Gpu)?;

    let mut batch_chunks = 32usize.min(stft_input_chunks.max(1));
    let buffer_cap = 32u64 * 1024 * 1024;
    loop {
        let rows = (2 * batch_chunks) as u64;
        let spectrum_bytes = rows * fft_size as u64 * 8;
        let istft_scratch = istft.scratch_size(rows);
        let istft_output = batch_chunks as u64 * fft_size as u64 * 8;
        let input_bytes =
            batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64;
        let too_large = spectrum_bytes > buffer_cap
            || istft_scratch > buffer_cap
            || istft_output > buffer_cap
            || input_bytes > buffer_cap
            || rows > 65_535;
        if !too_large || batch_chunks == 1 {
            break;
        }
        batch_chunks /= 2;
    }
    let batch_chunks = batch_chunks.max(1);
    let max_rows = 2 * batch_chunks;

    let input_bytes_max =
        (batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64)
            .max(4)
            .next_multiple_of(4);
    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip edit input"),
        size: input_bytes_max,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let spectrum_bytes_max = max_rows as u64 * fft_size as u64 * 8;
    let stft_output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip edit STFT output"),
        size: spectrum_bytes_max.max(4),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let edited_spectrum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip edit spectrum"),
        size: spectrum_bytes_max.max(4),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let stft_scratch_bytes = stft.scratch_size(batch_chunks as u64);
    let stft_scratch_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip edit STFT scratch"),
        size: stft_scratch_bytes.max(4),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let istft_scratch_bytes = istft.scratch_size(max_rows as u64);
    let istft_scratch: [wgpu::Buffer; 2] = std::array::from_fn(|index| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(if index == 0 {
                "Clip edit ISTFT scratch 0"
            } else {
                "Clip edit ISTFT scratch 1"
            }),
            size: istft_scratch_bytes.max(4),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let max_output_bytes =
        (batch_chunks as u64 * fft_size as u64 * input_format.bytes_per_sample() as u64)
            .max(4)
            .next_multiple_of(4);
    let istft_output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Clip edit ISTFT output"),
        size: (batch_chunks as u64 * fft_size as u64 * 8)
            .max(4)
            .next_multiple_of(4),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let converted_buffer = (input_format != IqFormat::F32).then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Clip edit output"),
            size: max_output_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let noise_amplitude = (3.0 * EDIT_NOISE_RMS * EDIT_NOISE_RMS / (4.0 * bin_count as f32)).sqrt();
    let mut edit = SpectrumRegionEdit::new(
        device,
        SpectrumEditConfig {
            fft_size,
            row_start: row_start as u64,
            row_end: row_end as u64,
            first_bin,
            last_bin,
            kind: match kind {
                ClipEditKind::Zero => SpectrumEditKind::Zero,
                ClipEditKind::Noise => SpectrumEditKind::Noise,
            },
            noise_amplitude,
            seed: seed as u32,
        },
    )
    .map_err(|error| ConvertError::Gpu(error.to_string()))?;

    let mut edited = clip.clone();
    let mut edited_chunks: std::collections::HashMap<isize, Chunk> =
        std::collections::HashMap::new();
    let edit_start = sel_start.max(retained_start);
    let edit_end = sel_end.min(retained_end);
    if edit_start < edit_end && chunk_size > 0 {
        let first_chunk = edit_start.div_euclid(chunk_size) as isize;
        let last_chunk = (edit_end - 1).div_euclid(chunk_size) as isize;
        let mut pre_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip edit chunk copy"),
        });
        let mut copied_any = false;
        for chunk_index in first_chunk..=last_chunk {
            let Some(original) = clip.chunks.get(chunk_index) else {
                continue;
            };
            let buffer_size = original.buffer().size().max(4);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Edited IQ chunk"),
                size: buffer_size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            pre_encoder.copy_buffer_to_buffer(original.buffer(), 0, &buffer, 0, buffer_size);
            let chunk = Chunk::from_gpu_buffer(device, queue, buffer, input_format, original.len());
            edited_chunks.insert(chunk_index, chunk);
            copied_any = true;
        }
        if copied_any {
            queue.submit([pre_encoder.finish()]);
        }
    }
    for (chunk_index, chunk) in &edited_chunks {
        edited.chunks.set(*chunk_index, chunk.clone());
    }

    let input_bps = input_format.bytes_per_sample() as u64;
    let mut produced_chunks = 0usize;
    let mut input_chunk_position = 0usize;
    let mut current_output_chunk = 0usize;

    while input_chunk_position < stft_input_chunks {
        let batch = batch_chunks.min(stft_input_chunks - input_chunk_position);
        let rows = 2 * batch;
        let sample_count = batch * fft_size;
        let start_sample = stream_start_sample
            + i128::from(input_chunk_position as i64) * i128::from(fft_size as i64);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip edit batch"),
        });
        copy_clip_samples(
            &mut copy,
            device,
            &mut encoder,
            clip,
            input_format,
            start_sample,
            sample_count as u64,
            &input_buffer,
        )
        .map_err(ConvertError::Gpu)?;
        encode_forward(
            &mut stft,
            device,
            input_buffer.slice(0..sample_count as u64 * input_bps),
            &stft_output_buffer,
            stft_scratch_buffer.slice(..),
            batch as u64,
            fft_size as u64,
            &mut encoder,
        )?;
        let spectrum_bytes = rows as u64 * fft_size as u64 * 8;
        edit.encode(
            device,
            TypedBufferSlice::<Complex<f32>>::new(
                stft_output_buffer.slice(0..spectrum_bytes),
                [rows as u64, fft_size as u64, 1],
            )
            .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            TypedBufferSlice::<Complex<f32>>::new(
                edited_spectrum_buffer.slice(0..spectrum_bytes),
                [rows as u64, fft_size as u64, 1],
            )
            .map_err(|error| ConvertError::Gpu(error.to_string()))?,
            &mut encoder,
        )
        .map_err(|error| ConvertError::Gpu(error.to_string()))?;

        let batch_output_samples = batch as u64 * fft_size as u64;
        let batch_output_bytes = batch_output_samples * 8;
        istft
            .encode(
                device,
                TypedBufferSlice::<Complex<f32>>::new(
                    edited_spectrum_buffer.slice(0..spectrum_bytes),
                    [rows as u64, fft_size as u64, 1],
                )
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
                TypedBufferSlice::<Complex<f32>>::new(
                    istft_output_buffer.slice(0..batch_output_bytes),
                    [batch as u64, fft_size as u64, 1],
                )
                .map_err(|error| ConvertError::Gpu(error.to_string()))?,
                [
                    istft_scratch[0].slice(..istft_scratch_bytes.max(1)),
                    istft_scratch[1].slice(..istft_scratch_bytes.max(1)),
                ],
                &mut encoder,
            )
            .map_err(|error| ConvertError::Gpu(error.to_string()))?;

        let source_buffer = match &converted_buffer {
            Some(buffer) => {
                convert
                    .as_mut()
                    .expect("conversion stage built with converted buffer")
                    .encode(
                        device,
                        &istft_output_buffer,
                        batch_output_samples,
                        buffer,
                        &mut encoder,
                    )
                    .map_err(ConvertError::Gpu)?;
                buffer
            }
            None => &istft_output_buffer,
        };

        for local_chunk in 0..batch {
            let output_row = current_output_chunk + local_chunk;
            let base = output_chunk_base(local_chunk, fft_size);
            let half_a = output_row * 2;
            let half_b = half_a + 1;
            for (half_index, offset) in [(half_a, base), (half_b, base + new_chunk_size)] {
                if half_index >= start_chunk as usize && half_index < end_chunk as usize {
                    produced_chunks += 1;
                    if edited_chunks.is_empty() {
                        continue;
                    }
                    let sample_base = stream_start_sample + (half_index as i128 - 2) * hop_samples;
                    let half_end = sample_base + new_chunk_size as i128;
                    let write_start = sample_base.max(retained_start);
                    let write_end = half_end.min(retained_end);
                    if write_start >= write_end {
                        continue;
                    }
                    let first_chunk = write_start.div_euclid(chunk_size) as isize;
                    let last_chunk = (write_end - 1).div_euclid(chunk_size) as isize;
                    for chunk_index in first_chunk..=last_chunk {
                        let Some(edited_chunk) = edited_chunks.get(&chunk_index) else {
                            continue;
                        };
                        let chunk_start = chunk_index as i128 * chunk_size;
                        let chunk_len = (edited_chunk.len() as i128).min(chunk_size);
                        let overlap_start = write_start.max(chunk_start);
                        let overlap_end = write_end.min(chunk_start + chunk_len);
                        if overlap_start >= overlap_end {
                            continue;
                        }
                        let src_sample = offset as i128 + (overlap_start - sample_base);
                        let dst_sample = overlap_start - chunk_start;
                        let src_byte = (src_sample as u64) * input_bps;
                        let dst_byte = (dst_sample as u64) * input_bps;
                        let byte_len = ((overlap_end - overlap_start) as u64) * input_bps;
                        copy_bytes(
                            &mut copy,
                            device,
                            &mut encoder,
                            source_buffer,
                            src_byte,
                            edited_chunk.buffer(),
                            dst_byte,
                            byte_len,
                        )
                        .map_err(ConvertError::Gpu)?;
                    }
                }
            }
        }
        queue.submit([encoder.finish()]);
        current_output_chunk += batch;
        input_chunk_position += batch;
    }

    if produced_chunks != output_chunks_needed {
        return Err(ConvertError::Gpu(format!(
            "region edit produced {produced_chunks} chunks, expected {output_chunks_needed}"
        )));
    }

    let metadata = ClipEditMetadata {
        kind,
        fft_size,
        bin_count,
        bin_width_hz: plan.bin_width,
        time_range: [
            plan.reference_time + start_chunk as f64 * plan.hop_time,
            plan.reference_time + end_chunk as f64 * plan.hop_time,
        ],
        frequency_range: [actual_low, actual_high],
    };
    Ok((edited, metadata))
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

fn output_chunk_base(local_chunk: usize, synthesis_len: usize) -> usize {
    local_chunk * synthesis_len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::ClipDirection;
    use crate::hardware::RawIqSamples;

    fn chunk_samples(chunk: &Chunk) -> RawIqSamples {
        chunk.read_samples().expect("chunk readback")
    }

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

    fn tone_clip(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_rate: f64,
        chunks: usize,
        chunk_size: usize,
    ) -> ClipData {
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
            deque.push_back(Chunk::upload(device, queue, &RawIqSamples::CF32(samples)));
        }
        ClipData {
            descriptor: ClipDescriptor {
                name: "tone".into(),
                direction: crate::document::ClipDirection::Receive,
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
        let original = tone_clip(&device, &queue, sample_rate, 4, chunk_size);
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: None,
            frequency_high: None,
            fft_size: 128,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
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
        assert_eq!(converted.descriptor.direction, ClipDirection::Receive);
        assert_eq!(metadata.fft_size, 128);
        assert_eq!(metadata.bin_count, 128);
        assert!((metadata.sample_rate - sample_rate).abs() < 1e-9);
        assert!((metadata.center_frequency - 100e6).abs() < 1e-3);
        // Compare reconstructed samples near the middle of the clip.
        let mut converted_samples = Vec::new();
        for chunk in converted.chunks.iter() {
            match chunk_samples(chunk) {
                RawIqSamples::CF32(samples) => converted_samples.extend_from_slice(&samples),
                _ => panic!("expected f32"),
            }
        }
        let mut original_samples = Vec::new();
        for chunk in original.chunks.iter() {
            if let RawIqSamples::CF32(samples) = chunk_samples(chunk) {
                original_samples.extend_from_slice(&samples);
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

    #[test]
    fn convert_delta_t_shifts_output_clip_placement() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = tone_clip(&device, &queue, sample_rate, 4, 1024);
        let base = ConvertRequest {
            time_start: Some(0.5),
            time_end: Some(1.5),
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
        };
        let (unshifted, unshifted_metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "unshifted".into(),
            &base,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        let delta_t = 2.5;
        let shifted_request = ConvertRequest { delta_t, ..base };
        let (shifted, shifted_metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "shifted".into(),
            &shifted_request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        let unshifted_start = unshifted
            .descriptor
            .time(unshifted.chunks.start_index() as f64);
        let shifted_start = shifted.descriptor.time(shifted.chunks.start_index() as f64);
        assert!((shifted_start - (unshifted_start + delta_t)).abs() < 1e-9);
        assert!(
            (shifted_metadata.time_range[0] - (unshifted_metadata.time_range[0] + delta_t)).abs()
                < 1e-9
        );
        assert!(
            (shifted_metadata.time_range[1] - (unshifted_metadata.time_range[1] + delta_t)).abs()
                < 1e-9
        );
    }

    fn multi_tone_clip(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_rate: f64,
        chunks: usize,
        chunk_size: usize,
        tones: &[(f64, f32)],
    ) -> ClipData {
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
            deque.push_back(Chunk::upload(device, queue, &RawIqSamples::CF32(samples)));
        }
        ClipData {
            descriptor: ClipDescriptor {
                name: "tones".into(),
                direction: crate::document::ClipDirection::Receive,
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

    fn decode_f32(clip: &ClipData) -> Vec<Complex<f32>> {
        let mut out = Vec::new();
        for chunk in clip.chunks.iter() {
            match chunk_samples(chunk) {
                RawIqSamples::CF32(samples) => out.extend_from_slice(&samples),
                RawIqSamples::CS16 {
                    samples,
                    full_scale,
                } => {
                    for sample in samples.iter() {
                        out.push(Complex::new(
                            f32::from(sample.re) / full_scale,
                            f32::from(sample.im) / full_scale,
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
        let clip = multi_tone_clip(
            &device,
            &queue,
            sample_rate,
            4,
            1024,
            &[(64.0, 0.25), (-128.0, 0.25)],
        );
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: Some(100e6 + 40.0),
            frequency_high: Some(100e6 + 88.0),
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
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
        let clip = multi_tone_clip(&device, &queue, sample_rate, 4, 1024, &[(64.0, 0.25)]);
        let request = ConvertRequest {
            time_start: Some(1.0),
            time_end: Some(2.0),
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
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
            if let RawIqSamples::CF32(samples) = chunk_samples(chunk) {
                original.extend_from_slice(&samples);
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
            delta_t: 0.0,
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
        let clip = multi_tone_clip(&device, &queue, sample_rate, 2, 1024, &[(64.0, 0.25)]);
        let base = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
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
                if let RawIqSamples::CF32(samples) = chunk_samples(chunk) {
                    original.extend_from_slice(&samples);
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
        let original = multi_tone_clip(&device, &queue, sample_rate, 2, 1024, &[(64.0, 0.25)]);
        // Build a CS16 copy with full_scale 2048.
        let mut cs16_clip = original.clone();
        cs16_clip.descriptor.name = "cs16".into();
        let mut deque = ChunkedDeque::new();
        for chunk in original.chunks.iter() {
            if let RawIqSamples::CF32(samples) = chunk_samples(chunk) {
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
                deque.push_back(Chunk::upload(
                    &device,
                    &queue,
                    &RawIqSamples::cs16(converted, 2048.0),
                ));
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
            delta_t: 0.0,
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
                match chunk_samples(chunk) {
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
        let reversed_range = ConvertRequest {
            frequency_low: Some(100e6 + 200.0),
            frequency_high: Some(100e6 + 100.0),
            ..request
        };
        assert!(matches!(
            convert_clip(
                &device,
                &queue,
                &cs16_clip,
                "bad".into(),
                &reversed_range,
                default_targets(),
                128 * 1024 * 1024,
            ),
            Err(ConvertError::InvalidSettings(_))
        ));
    }
    #[test]
    fn convert_time_range_beyond_clip_is_zero_filled() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(&device, &queue, sample_rate, 4, 1024, &[(64.0, 0.25)]);
        let request = ConvertRequest {
            time_start: Some(-1.0),
            time_end: Some(5.0),
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "padded".into(),
            &request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(metadata.time_range, [-1.0, 5.0]);
        let samples = decode_f32(&converted);
        assert_eq!(samples.len(), 6 * 1024);
        let leading = &samples[64..1024 - 64];
        let trailing = &samples[5 * 1024 + 64..6 * 1024 - 64];
        let outside_max = leading
            .iter()
            .chain(trailing)
            .map(|sample| sample.norm())
            .fold(0.0f32, f32::max);
        assert!(
            outside_max < 1e-3,
            "outside samples not zero: {outside_max}"
        );
        let interior = &samples[2 * 1024..3 * 1024];
        let rms = (interior.iter().map(|sample| sample.norm_sqr()).sum::<f32>()
            / interior.len() as f32)
            .sqrt();
        assert!((rms - 0.25).abs() < 0.03, "interior rms {rms}");
    }

    #[test]
    fn convert_frequency_range_beyond_band_pads_spectrum() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(&device, &queue, sample_rate, 2, 1024, &[(64.0, 0.25)]);
        let request = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: Some(100e6 - 1024.0),
            frequency_high: Some(100e6 + 1008.0),
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
        };
        let (converted, metadata) = convert_clip(
            &device,
            &queue,
            &clip,
            "padded".into(),
            &request,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(metadata.bin_count, 128);
        assert!((metadata.sample_rate - 2048.0).abs() < 1e-9);
        assert!((metadata.frequency_range[0] - (100e6 - 1024.0)).abs() < 1e-6);
        assert!((metadata.frequency_range[1] - (100e6 + 1024.0)).abs() < 1e-6);
        let samples = decode_f32(&converted);
        let interior = &samples[256..samples.len() - 256];
        let rms = (interior.iter().map(|sample| sample.norm_sqr()).sum::<f32>()
            / interior.len() as f32)
            .sqrt();
        assert!((rms - 0.25).abs() < 0.03, "padded band rms {rms}");

        let outside = ConvertRequest {
            time_start: None,
            time_end: None,
            frequency_low: Some(100e6 + 2000.0),
            frequency_high: Some(100e6 + 3000.0),
            fft_size: 64,
            output_format: ConvertOutputFormat::F32,
            delta_t: 0.0,
        };
        let (outside_clip, _) = convert_clip(
            &device,
            &queue,
            &clip,
            "outside".into(),
            &outside,
            default_targets(),
            128 * 1024 * 1024,
        )
        .unwrap();
        let max = decode_f32(&outside_clip)
            .iter()
            .map(|sample| sample.norm())
            .fold(0.0f32, f32::max);
        assert!(max < 1e-4, "outside band not zero: {max}");
    }

    fn tone_amplitude(samples: &[Complex<f32>], sample_rate: f64, frequency: f64) -> f32 {
        let trim = 64.min(samples.len() / 4);
        let interior = &samples[trim..samples.len() - trim];
        let mut sum = Complex::new(0.0f64, 0.0f64);
        for (index, sample) in interior.iter().enumerate() {
            let n = (index + trim) as f64;
            let phase = std::f64::consts::TAU * frequency * n / sample_rate;
            let sample = Complex::new(f64::from(sample.re), f64::from(sample.im));
            sum += sample * Complex::from_polar(1.0, -phase);
        }
        (sum.norm() / interior.len() as f64) as f32
    }

    #[test]
    fn edit_clip_region_zero_masks_selected_band() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip zero-region test");
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(
            &device,
            &queue,
            sample_rate,
            8,
            256,
            &[(64.0, 0.25), (-128.0, 0.25)],
        );
        let before = decode_f32(&clip);
        assert!((tone_amplitude(&before, sample_rate, 64.0) - 0.25).abs() < 0.05);
        assert!((tone_amplitude(&before, sample_rate, -128.0) - 0.25).abs() < 0.05);

        let request = ClipEditRequest {
            time_start: None,
            time_end: None,
            frequency_low: Some(100e6 + 40.0),
            frequency_high: Some(100e6 + 88.0),
            fft_size: 64,
        };
        let (edited, metadata) =
            edit_clip_region(&device, &queue, &clip, &request, ClipEditKind::Zero, 7).unwrap();
        assert_eq!(metadata.kind, ClipEditKind::Zero);
        assert_eq!(metadata.bin_count, 3);
        assert_eq!(metadata.frequency_range, [100e6 + 40.0, 100e6 + 88.0]);
        assert_eq!(edited.descriptor, clip.descriptor);
        assert_eq!(edited.chunks.len(), clip.chunks.len());
        let after = decode_f32(&edited);
        assert_eq!(after.len(), before.len());
        let selected = tone_amplitude(&after, sample_rate, 64.0);
        let other = tone_amplitude(&after, sample_rate, -128.0);
        assert!(
            selected < 0.03,
            "selected tone remained at amplitude {selected}"
        );
        assert!(
            (other - 0.25).abs() < 0.05,
            "unselected tone changed to amplitude {other}"
        );
    }

    #[test]
    fn edit_clip_region_noise_fills_only_selected_time_range() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping clip noise-region test");
            return;
        };
        let sample_rate = 1024.0;
        let clip = multi_tone_clip(&device, &queue, sample_rate, 8, 256, &[]);
        let request = ClipEditRequest {
            time_start: Some(0.5),
            time_end: Some(1.0),
            frequency_low: None,
            frequency_high: None,
            fft_size: 64,
        };
        let (edited, metadata) =
            edit_clip_region(&device, &queue, &clip, &request, ClipEditKind::Noise, 12345).unwrap();
        assert_eq!(metadata.kind, ClipEditKind::Noise);
        assert_eq!(metadata.bin_count, 64);
        assert_eq!(edited.descriptor, clip.descriptor);
        assert_eq!(edited.chunks.len(), clip.chunks.len());
        let samples = decode_f32(&edited);
        assert_eq!(samples.len(), 8 * 256);

        // Outside the snapped selected range the zero clip stays exactly zero.
        let leading = &samples[..128];
        let trailing = &samples[6 * 256..];
        let outside_max = leading
            .iter()
            .chain(trailing)
            .map(|sample| sample.norm())
            .fold(0.0f32, f32::max);
        assert!(outside_max == 0.0, "outside samples changed: {outside_max}");

        let interior = &samples[640..896];
        let rms = (interior.iter().map(|sample| sample.norm_sqr()).sum::<f32>()
            / interior.len() as f32)
            .sqrt();
        assert!(
            (rms - EDIT_NOISE_RMS).abs() < 0.07,
            "noise region rms {rms} is not near {}",
            EDIT_NOISE_RMS
        );
    }
}
