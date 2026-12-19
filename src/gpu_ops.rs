//! GPU data-movement and IQ-format operations for clip storage.
//!
//! Clip IQ samples live in wgpu storage buffers. This module provides the
//! small compute kernels that assemble and transform those buffers entirely
//! on the GPU so sample data is never staged through host memory except when a
//! document is loaded from or saved to a file.
//!
//! [`GpuOps`] owns the shared copy and format-conversion pipelines for one
//! device. [`SpectrumRegionEdit`] owns the single-use pipeline that masks a
//! selected spectrum region with zeros or pseudorandom noise for an in-place
//! clip edit. [`copy_clip_samples`] assembles an arbitrary absolute sample
//! range from a clip's chunks into one contiguous buffer, zero-filling
//! anything outside the retained samples.

use crate::{batch::IqFormat, document::Clip};
use std::num::NonZeroU64;
use wgpu::{Buffer, BufferUsages, CommandEncoder, ComputePipeline, Device, Queue};

const WORKGROUP_SIZE: u32 = 64;

const COPY_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let word_index = (wid.x + wid.y * count.x) * 64u + lid.x;
    let word_count = params[3];
    if (word_index >= word_count) {
        return;
    }
    let dst_byte_start = params[0];
    let copy_bytes = params[1];
    let src_byte_start = params[2];
    let first_word = dst_byte_start / 4u;
    let abs_word = first_word + word_index;
    let dst_byte_end = dst_byte_start + copy_bytes;
    let old = dst[abs_word];
    var result: u32 = 0u;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
        let dest_byte = abs_word * 4u + p;
        var byte_value = (old >> (p * 8u)) & 0xffu;
        if (dest_byte >= dst_byte_start && dest_byte < dst_byte_end) {
            let src_byte = src_byte_start + (dest_byte - dst_byte_start);
            let src_word = src[src_byte >> 2u];
            let shift = (src_byte & 3u) * 8u;
            byte_value = (src_word >> shift) & 0xffu;
        }
        result = result | (byte_value << (p * 8u));
    }
    dst[abs_word] = result;
}
"#;

const CONVERT_COMMON_WGSL: &str = r#"
fn round_half_away(x: f32) -> f32 {
    if (x >= 0.0) {
        return floor(x + 0.5);
    }
    return ceil(x - 0.5);
}
fn finite_component(x: f32) -> bool {
    return (x == x) && (abs(x) <= 3.0e38);
}
"#;

const CONVERT_I8_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

fn to_i8_byte(x: f32, scale: f32) -> u32 {
    if (!finite_component(x)) {
        return 0u;
    }
    let v = clamp(round_half_away(x * scale), -128.0, 127.0);
    return bitcast<u32>(i32(v)) & 0xffu;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let index = (wid.x + wid.y * count.x) * 64u + lid.x;
    let words = arrayLength(&dst);
    if (index >= words) {
        return;
    }
    let samples = arrayLength(&src) / 2u;
    let scale = bitcast<f32>(params[0]);
    let sample0 = index * 2u;
    var word: u32 = 0u;
    if (sample0 < samples) {
        let re = to_i8_byte(src[sample0 * 2u], scale);
        let im = to_i8_byte(src[sample0 * 2u + 1u], scale);
        word = word | re | (im << 8u);
    }
    let sample1 = sample0 + 1u;
    if (sample1 < samples) {
        let re = to_i8_byte(src[sample1 * 2u], scale);
        let im = to_i8_byte(src[sample1 * 2u + 1u], scale);
        word = word | (re << 16u) | (im << 24u);
    }
    dst[index] = word;
}
"#;

const CONVERT_I16_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

fn to_i16_component(x: f32, scale: f32) -> u32 {
    if (!finite_component(x)) {
        return 0u;
    }
    let v = clamp(round_half_away(x * scale), -32768.0, 32767.0);
    return bitcast<u32>(i32(v)) & 0xffffu;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let index = (wid.x + wid.y * count.x) * 64u + lid.x;
    let samples = arrayLength(&src) / 2u;
    if (index >= samples) {
        return;
    }
    let scale = bitcast<f32>(params[0]);
    let re = to_i16_component(src[index * 2u], scale);
    let im = to_i16_component(src[index * 2u + 1u], scale);
    dst[index] = re | (im << 16u);
}
"#;

const SPECTRUM_EDIT_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> spectrum: array<f32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;

const FFT_SIZE: u32 = {fft_size};
const BIN_FIRST: u32 = {first_bin};
const BIN_LAST: u32 = {last_bin};
const ROW_START: u32 = {row_start};
const ROW_END: u32 = {row_end};
const IS_NOISE: bool = {is_noise};
const AMPLITUDE: f32 = {amplitude};
const SEED: u32 = {seed};

fn hash_u32(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn unit_signed(x: u32) -> f32 {
    return (f32(hash_u32(x) >> 8u) / 16777216.0) * 2.0 - 1.0;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let index = (wid.x + wid.y * count.x) * 64u + lid.x;
    let fft2 = FFT_SIZE * 2u;
    let rows = arrayLength(&spectrum) / fft2;
    let bin_count = BIN_LAST - BIN_FIRST + 1u;
    let total = rows * bin_count;
    if (index >= total) {
        return;
    }
    let local_row = index / bin_count;
    let bin = BIN_FIRST + (index % bin_count);
    let global_row = params[0] + local_row;
    if (global_row < ROW_START || global_row >= ROW_END) {
        return;
    }
    let base = (local_row * FFT_SIZE + bin) * 2u;
    if (IS_NOISE) {
        let key = SEED ^ (global_row * 0x9e3779b9u) ^ (bin * 0x85ebca77u);
        spectrum[base] = unit_signed(key) * AMPLITUDE;
        spectrum[base + 1u] = unit_signed(key ^ 0x68e31da4u) * AMPLITUDE;
    } else {
        spectrum[base] = 0.0;
        spectrum[base + 1u] = 0.0;
    }
}
"#;

/// Shared GPU pipelines for copying and converting IQ storage buffers.
pub(crate) struct GpuOps {
    device: Device,
    copy_layout: wgpu::BindGroupLayout,
    copy_pipeline: ComputePipeline,
    convert_i8_layout: wgpu::BindGroupLayout,
    convert_i8_pipeline: ComputePipeline,
    convert_i16_layout: wgpu::BindGroupLayout,
    convert_i16_pipeline: ComputePipeline,
}

impl GpuOps {
    /// Build the copy and conversion pipelines on `device`.
    pub(crate) fn new(device: &Device) -> Self {
        let copy_layout =
            create_bind_group_layout(device, "gpu ops copy layout", &[read(), write(), read()]);
        let copy_pipeline =
            create_pipeline(device, "gpu ops copy", &copy_layout, COPY_WGSL, "main");

        let convert_i8_source = format!("{CONVERT_COMMON_WGSL}{CONVERT_I8_WGSL}");
        let convert_i8_layout = create_bind_group_layout(
            device,
            "gpu ops convert i8 layout",
            &[read(), write(), read()],
        );
        let convert_i8_pipeline = create_pipeline(
            device,
            "gpu ops convert i8",
            &convert_i8_layout,
            &convert_i8_source,
            "main",
        );

        let convert_i16_source = format!("{CONVERT_COMMON_WGSL}{CONVERT_I16_WGSL}");
        let convert_i16_layout = create_bind_group_layout(
            device,
            "gpu ops convert i16 layout",
            &[read(), write(), read()],
        );
        let convert_i16_pipeline = create_pipeline(
            device,
            "gpu ops convert i16",
            &convert_i16_layout,
            &convert_i16_source,
            "main",
        );

        GpuOps {
            device: device.clone(),
            copy_layout,
            copy_pipeline,
            convert_i8_layout,
            convert_i8_pipeline,
            convert_i16_layout,
            convert_i16_pipeline,
        }
    }

    /// Record a byte copy of `byte_len` bytes from `src` at `src_byte_offset`
    /// into `dst` at `dst_byte_offset`.
    ///
    /// Uses a direct buffer-to-buffer copy when every offset and length is a
    /// multiple of four; otherwise a compute kernel copies the bytes so
    /// two-byte-aligned complex `i8` ranges are supported. Both buffers must
    /// have `COPY_SRC`/`COPY_DST` respectively; the kernel fallback also
    /// requires `STORAGE` usage.
    pub(crate) fn copy_bytes(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        src_byte_offset: u64,
        dst: &Buffer,
        dst_byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), String> {
        if byte_len == 0 {
            return Ok(());
        }
        let src_end = src_byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "GPU copy range overflow".to_string())?;
        let dst_end = dst_byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "GPU copy range overflow".to_string())?;
        if src_end > src.size() {
            return Err(format!(
                "GPU copy source range {src_byte_offset}..{src_end} exceeds buffer size {}",
                src.size()
            ));
        }
        if dst_end > dst.size() {
            return Err(format!(
                "GPU copy destination range {dst_byte_offset}..{dst_end} exceeds buffer size {}",
                dst.size()
            ));
        }
        if src_byte_offset.is_multiple_of(4)
            && dst_byte_offset.is_multiple_of(4)
            && byte_len.is_multiple_of(4)
        {
            encoder.copy_buffer_to_buffer(src, src_byte_offset, dst, dst_byte_offset, byte_len);
            return Ok(());
        }
        require_storage(src, "copy source")?;
        require_storage(dst, "copy destination")?;

        let first_word = dst_byte_offset / 4;
        let word_count = dst_end.div_ceil(4) - first_word;
        if word_count > u64::from(u32::MAX) {
            return Err("GPU copy range is too large".to_string());
        }
        let params = create_params_buffer(
            &self.device,
            "gpu ops copy params",
            &[
                u32::try_from(dst_byte_offset)
                    .map_err(|_| "GPU copy offset overflow".to_string())?,
                u32::try_from(byte_len).map_err(|_| "GPU copy length overflow".to_string())?,
                u32::try_from(src_byte_offset)
                    .map_err(|_| "GPU copy offset overflow".to_string())?,
                word_count as u32,
            ],
        );
        let bind_group = create_bind_group(
            &self.device,
            &self.copy_layout,
            "gpu ops copy bind group",
            &[
                src.as_entire_binding(),
                dst.as_entire_binding(),
                params.as_entire_binding(),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu ops copy"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.copy_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        dispatch_linear(&mut pass, word_count, &self.device)?;
        Ok(())
    }

    /// Record conversion of `sample_count` complex `f32` samples from the start
    /// of `src` into `dst` in the target storage format.
    ///
    /// Returns the padded byte length written (a multiple of four). `format`
    /// must be [`IqFormat::Cs8`] or [`IqFormat::Cs16`]; `F32` output is a
    /// direct copy and is handled by the caller.
    pub(crate) fn convert_samples(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        sample_count: u64,
        format: IqFormat,
        dst: &Buffer,
    ) -> Result<u64, String> {
        let src_bytes = sample_count
            .checked_mul(8)
            .ok_or_else(|| "IQ conversion input size overflow".to_string())?;
        if src_bytes > src.size() {
            return Err(format!(
                "IQ conversion input needs {src_bytes} bytes but buffer is {} bytes",
                src.size()
            ));
        }
        let output_bytes = match format {
            IqFormat::Cs8 => sample_count
                .checked_mul(2)
                .ok_or_else(|| "IQ conversion output size overflow".to_string())?,
            IqFormat::Cs16 { .. } => sample_count
                .checked_mul(4)
                .ok_or_else(|| "IQ conversion output size overflow".to_string())?,
            IqFormat::F32 => {
                return Err("f32 conversion is not a GPU format conversion".to_string());
            }
        };
        let padded = output_bytes.max(4).next_multiple_of(4);
        if padded > dst.size() {
            return Err(format!(
                "IQ conversion output needs {padded} bytes but buffer is {} bytes",
                dst.size()
            ));
        }
        require_storage(src, "conversion source")?;
        require_storage(dst, "conversion destination")?;

        let scale = format.full_scale();
        let params = create_params_buffer(
            &self.device,
            "gpu ops convert params",
            &[scale.to_bits(), 0, 0, 0],
        );
        let (layout, pipeline, threads) = match format {
            IqFormat::Cs8 => (
                &self.convert_i8_layout,
                &self.convert_i8_pipeline,
                padded / 4,
            ),
            IqFormat::Cs16 { .. } => (
                &self.convert_i16_layout,
                &self.convert_i16_pipeline,
                sample_count,
            ),
            IqFormat::F32 => unreachable!(),
        };
        let src_binding = wgpu::BufferBinding {
            buffer: src,
            offset: 0,
            size: NonZeroU64::new(src_bytes.max(8)),
        };
        let dst_binding = wgpu::BufferBinding {
            buffer: dst,
            offset: 0,
            size: NonZeroU64::new(padded),
        };
        let bind_group = create_bind_group(
            &self.device,
            layout,
            "gpu ops convert bind group",
            &[
                wgpu::BindingResource::Buffer(src_binding),
                wgpu::BindingResource::Buffer(dst_binding),
                params.as_entire_binding(),
            ],
        );
        if threads > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu ops convert"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            dispatch_linear(&mut pass, threads, &self.device)?;
        }
        Ok(padded)
    }
}

/// Parameters for [`SpectrumRegionEdit`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpectrumRegionEditSpec {
    pub(crate) fft_size: usize,
    pub(crate) row_start: u64,
    pub(crate) row_end: u64,
    pub(crate) first_bin: usize,
    pub(crate) last_bin: usize,
    pub(crate) noise: bool,
    pub(crate) amplitude: f32,
    pub(crate) seed: u32,
}

/// Single-use GPU kernel replacing a time/frequency region of a complex
/// spectrum buffer with zeros or pseudorandom noise.
pub(crate) struct SpectrumRegionEdit {
    device: Device,
    layout: wgpu::BindGroupLayout,
    pipeline: ComputePipeline,
    params: Buffer,
    fft_size: usize,
    dispatch_threads_per_row: u64,
}

impl SpectrumRegionEdit {
    /// Build the edit pipeline for one clip edit operation.
    pub(crate) fn new(device: &Device, spec: SpectrumRegionEditSpec) -> Result<Self, String> {
        let fft_size = u32::try_from(spec.fft_size)
            .map_err(|_| "spectrum edit FFT size overflow".to_string())?;
        let first_bin =
            u32::try_from(spec.first_bin).map_err(|_| "spectrum edit bin overflow".to_string())?;
        let last_bin =
            u32::try_from(spec.last_bin).map_err(|_| "spectrum edit bin overflow".to_string())?;
        if last_bin < first_bin || spec.last_bin >= spec.fft_size {
            return Err("spectrum edit bin range is invalid".to_string());
        }
        let row_start =
            u32::try_from(spec.row_start).map_err(|_| "spectrum edit row overflow".to_string())?;
        let row_end =
            u32::try_from(spec.row_end).map_err(|_| "spectrum edit row overflow".to_string())?;
        let source = SPECTRUM_EDIT_WGSL
            .replace("{fft_size}", &fft_size.to_string())
            .replace("{first_bin}", &first_bin.to_string())
            .replace("{last_bin}", &last_bin.to_string())
            .replace("{row_start}", &row_start.to_string())
            .replace("{row_end}", &row_end.to_string())
            .replace("{is_noise}", if spec.noise { "true" } else { "false" })
            .replace("{amplitude}", &format!("{:.9e}", spec.amplitude))
            .replace("{seed}", &spec.seed.to_string());
        let layout = create_bind_group_layout(device, "spectrum edit layout", &[write(), read()]);
        let pipeline = create_pipeline(device, "spectrum edit", &layout, &source, "main");
        let params = create_params_buffer(device, "spectrum edit params", &[0, 0, 0, 0]);
        let bin_count = (spec.last_bin - spec.first_bin + 1) as u64;
        Ok(Self {
            device: device.clone(),
            layout,
            pipeline,
            params,
            fft_size: spec.fft_size,
            dispatch_threads_per_row: bin_count,
        })
    }

    /// Record the edit for `rows` spectrum rows starting at global row
    /// `row_base`.
    pub(crate) fn encode(
        &self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        spectrum: &Buffer,
        rows: u64,
        row_base: u64,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let row_base =
            u32::try_from(row_base).map_err(|_| "spectrum edit row overflow".to_string())?;
        let required_bytes = rows
            .checked_mul(self.fft_size as u64)
            .and_then(|cells| cells.checked_mul(8))
            .ok_or_else(|| "spectrum edit buffer size overflow".to_string())?;
        if required_bytes > spectrum.size() {
            return Err(format!(
                "spectrum edit needs {required_bytes} bytes but buffer is {} bytes",
                spectrum.size()
            ));
        }
        require_storage(spectrum, "spectrum edit buffer")?;
        queue.write_buffer(&self.params, 0, &row_base.to_le_bytes());
        let spectrum_binding = wgpu::BufferBinding {
            buffer: spectrum,
            offset: 0,
            size: NonZeroU64::new(required_bytes),
        };
        let bind_group = create_bind_group(
            &self.device,
            &self.layout,
            "spectrum edit bind group",
            &[
                wgpu::BindingResource::Buffer(spectrum_binding),
                self.params.as_entire_binding(),
            ],
        );
        let threads = rows
            .checked_mul(self.dispatch_threads_per_row)
            .ok_or_else(|| "spectrum edit dispatch overflow".to_string())?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("spectrum edit"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        dispatch_linear(&mut pass, threads, &self.device)
    }
}

/// Record clearing `dst` and copying `sample_count` samples beginning at
/// `start_sample` (relative to the clip's reference time) into `dst` starting
/// at byte zero.
///
/// Samples outside the clip's retained range are zero-filled. `dst` must have
/// `COPY_DST` (for the clear) and enough space for the padded byte length.
pub(crate) fn copy_clip_samples(
    ops: &GpuOps,
    encoder: &mut CommandEncoder,
    clip: &Clip,
    format: IqFormat,
    start_sample: i128,
    sample_count: u64,
    dst: &Buffer,
) -> Result<(), String> {
    let bytes_per_sample = format.bytes_per_sample() as u128;
    let total_bytes = (sample_count as u128)
        .checked_mul(bytes_per_sample)
        .filter(|bytes| *bytes <= u64::MAX as u128)
        .ok_or_else(|| "clip sample range is too large".to_string())? as u64;
    if total_bytes == 0 {
        return Ok(());
    }
    let padded = total_bytes.next_multiple_of(4);
    if padded > dst.size() {
        return Err(format!(
            "clip sample range needs {padded} bytes but destination buffer is {} bytes",
            dst.size()
        ));
    }
    if !dst.usage().contains(BufferUsages::COPY_DST) {
        return Err("clip sample destination buffer is missing COPY_DST usage".to_string());
    }
    encoder.clear_buffer(dst, 0, Some(padded));

    let chunk_size = clip.descriptor.chunk_size as i128;
    if chunk_size <= 0 {
        return Ok(());
    }
    let retained_start_index = clip.chunks.start_index() as i128;
    let retained_end_index = clip.chunks.end_index() as i128;
    let retained_start_sample = retained_start_index * chunk_size;
    let retained_end_sample = retained_end_index * chunk_size;
    let range_start = start_sample;
    let range_end = start_sample + sample_count as i128;
    let copy_start = range_start.max(retained_start_sample);
    let copy_end = range_end.min(retained_end_sample);
    if copy_start >= copy_end {
        return Ok(());
    }
    let first_chunk = copy_start.div_euclid(chunk_size) as isize;
    let last_chunk = (copy_end - 1).div_euclid(chunk_size) as isize;
    let bytes_per_sample = bytes_per_sample as u64;
    for index in first_chunk..=last_chunk {
        let Some(chunk) = clip.chunks.get(index) else {
            continue;
        };
        if chunk.format() != format {
            return Err("clip combines different IQ sample formats".to_string());
        }
        let chunk_start = index as i128 * chunk_size;
        let chunk_length = (chunk.len() as i128).min(chunk_size);
        let chunk_end = chunk_start + chunk_length;
        let overlap_start = copy_start.max(chunk_start);
        let overlap_end = copy_end.min(chunk_end);
        if overlap_start >= overlap_end {
            continue;
        }
        let src_byte = ((overlap_start - chunk_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample offset overflow".to_string())?;
        let dst_byte = ((overlap_start - range_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample offset overflow".to_string())?;
        let byte_len = ((overlap_end - overlap_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample length overflow".to_string())?;
        ops.copy_bytes(encoder, chunk.buffer(), src_byte, dst, dst_byte, byte_len)?;
    }
    Ok(())
}

fn create_params_buffer(device: &Device, label: &str, words: &[u32]) -> Buffer {
    let size = (words.len().max(1) as u64) * 4;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    let mut bytes = vec![0u8; size as usize];
    for (index, word) in words.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    {
        let mut view = buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("newly created params buffer is mapped");
        view.copy_from_slice(&bytes);
    }
    buffer.unmap();
    buffer
}

fn require_storage(buffer: &Buffer, what: &str) -> Result<(), String> {
    if !buffer.usage().contains(BufferUsages::STORAGE) {
        return Err(format!("{what} buffer is missing STORAGE usage"));
    }
    Ok(())
}

fn read() -> wgpu::BufferBindingType {
    wgpu::BufferBindingType::Storage { read_only: true }
}

fn write() -> wgpu::BufferBindingType {
    wgpu::BufferBindingType::Storage { read_only: false }
}

fn create_bind_group_layout(
    device: &Device,
    label: &str,
    bindings: &[wgpu::BufferBindingType],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
        .iter()
        .enumerate()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: *ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn create_pipeline(
    device: &Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    source: &str,
    entry_point: &str,
) -> ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn create_bind_group(
    device: &Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn dispatch_linear(
    pass: &mut wgpu::ComputePass<'_>,
    threads: u64,
    device: &Device,
) -> Result<(), String> {
    if threads == 0 {
        return Ok(());
    }
    let workgroups = threads.div_ceil(u64::from(WORKGROUP_SIZE));
    let maximum = u64::from(device.limits().max_compute_workgroups_per_dimension);
    let x = workgroups.min(maximum).max(1);
    let y = workgroups.div_ceil(x);
    if y > maximum {
        return Err("GPU dispatch exceeds device workgroup limits".to_string());
    }
    pass.dispatch_workgroups(x as u32, y as u32, 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::{Chunk, Clip, ClipDescriptor},
        hardware::RawIqSamples,
    };
    use num_complex::Complex;

    fn gpu() -> Option<(Device, Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu ops test device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    fn upload(device: &Device, bytes: &[u8]) -> Buffer {
        let padded = bytes.len().max(4).next_multiple_of(4);
        let mut content = vec![0u8; padded];
        content[..bytes.len()].copy_from_slice(bytes);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu ops test buffer"),
            size: padded as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped buffer");
            view.copy_from_slice(&content);
        }
        buffer.unmap();
        buffer
    }

    fn read_back(device: &Device, queue: &Queue, buffer: &Buffer) -> Vec<u8> {
        let size = buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu ops test readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        rx.recv().expect("map callback").expect("map");
        let data = slice.get_mapped_range().expect("mapped").to_vec();
        staging.unmap();
        data
    }

    #[test]
    fn copy_bytes_handles_unaligned_offsets_and_preserves_surrounding_bytes() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping GPU copy test");
            return;
        };
        let ops = GpuOps::new(&device);
        let src_data: Vec<u8> = (0..64u8)
            .map(|index| index.wrapping_mul(7).wrapping_add(3))
            .collect();
        let src = upload(&device, &src_data);
        for (src_offset, dst_offset, len) in
            [(2usize, 3usize, 7usize), (0, 2, 2), (6, 0, 11), (4, 4, 12)]
        {
            let dst = upload(&device, &[0xAAu8; 64]);
            let mut encoder = device.create_command_encoder(&Default::default());
            ops.copy_bytes(
                &mut encoder,
                &src,
                src_offset as u64,
                &dst,
                dst_offset as u64,
                len as u64,
            )
            .unwrap();
            queue.submit([encoder.finish()]);
            let actual = read_back(&device, &queue, &dst);
            let mut expected = [0xAAu8; 64];
            expected[dst_offset..dst_offset + len]
                .copy_from_slice(&src_data[src_offset..src_offset + len]);
            assert_eq!(
                &actual[..64],
                &expected[..],
                "src {src_offset} dst {dst_offset} len {len}"
            );
        }
    }

    fn round_away(value: f32) -> f32 {
        if value >= 0.0 {
            (value + 0.5).floor()
        } else {
            (value - 0.5).ceil()
        }
    }

    fn cpu_i8_component(value: f32) -> u8 {
        if !value.is_finite() {
            return 0;
        }
        (round_away(value * 128.0).clamp(-128.0, 127.0) as i8) as u8
    }

    fn cpu_i16_component(value: f32, scale: f32) -> u16 {
        if !value.is_finite() {
            return 0;
        }
        (round_away(value * scale).clamp(-32768.0, 32767.0) as i16) as u16
    }

    #[test]
    fn convert_samples_matches_cpu_rounding_and_packing() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping GPU conversion test");
            return;
        };
        let ops = GpuOps::new(&device);
        let samples = [
            Complex::new(0.0f32, 0.5),
            Complex::new(-1.0, 1.5),
            Complex::new(0.00390625, -0.50390625),
            Complex::new(f32::NAN, f32::INFINITY),
            Complex::new(-0.25, 0.75),
        ];
        let mut input_bytes = Vec::new();
        for sample in samples {
            input_bytes.extend_from_slice(&sample.re.to_le_bytes());
            input_bytes.extend_from_slice(&sample.im.to_le_bytes());
        }
        let input = upload(&device, &input_bytes);

        // Complex i8: 5 samples pack into 3 words (12 bytes), last word's
        // upper half zero.
        let i8_output = upload(&device, &[0u8; 12]);
        let mut encoder = device.create_command_encoder(&Default::default());
        ops.convert_samples(
            &mut encoder,
            &input,
            samples.len() as u64,
            IqFormat::Cs8,
            &i8_output,
        )
        .unwrap();
        queue.submit([encoder.finish()]);
        let actual = read_back(&device, &queue, &i8_output);
        let mut expected = [0u8; 12];
        for (index, sample) in samples.iter().enumerate() {
            expected[index * 2] = cpu_i8_component(sample.re);
            expected[index * 2 + 1] = cpu_i8_component(sample.im);
        }
        assert_eq!(&actual[..12], &expected[..]);

        for scale in [2048.0f32, 512.0] {
            let i16_output = upload(&device, &[0u8; 20]);
            let mut encoder = device.create_command_encoder(&Default::default());
            ops.convert_samples(
                &mut encoder,
                &input,
                samples.len() as u64,
                IqFormat::cs16(scale),
                &i16_output,
            )
            .unwrap();
            queue.submit([encoder.finish()]);
            let actual = read_back(&device, &queue, &i16_output);
            let mut expected = Vec::new();
            for sample in samples {
                expected.extend_from_slice(&cpu_i16_component(sample.re, scale).to_le_bytes());
                expected.extend_from_slice(&cpu_i16_component(sample.im, scale).to_le_bytes());
            }
            assert_eq!(&actual[..20], &expected[..], "scale {scale}");
        }
    }

    #[test]
    fn copy_clip_samples_zero_fills_outside_retained_range_with_odd_cs8_chunk() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping GPU clip copy test");
            return;
        };
        let ops = GpuOps::new(&device);
        let samples = RawIqSamples::CS8(
            vec![Complex::new(1i8, 2), Complex::new(3, 4), Complex::new(5, 6)].into_boxed_slice(),
        );
        let mut chunks = ChunkedDeque::new();
        chunks.push_back(Chunk::upload(&device, &queue, &samples));
        let clip = Clip {
            descriptor: ClipDescriptor {
                name: "odd".into(),
                frequency: 0.0,
                sample_rate: 3.0,
                reference_time: 0.0,
                chunk_size: 3,
                fft_size: 4,
                averaging_count: 1,
            },
            chunks,
        };
        let out = upload(&device, &[0u8; 12]);
        let mut encoder = device.create_command_encoder(&Default::default());
        copy_clip_samples(&ops, &mut encoder, &clip, IqFormat::Cs8, -1, 5, &out).unwrap();
        queue.submit([encoder.finish()]);
        let actual = read_back(&device, &queue, &out);
        assert_eq!(
            &actual[..10],
            &[0, 0, 1, 2, 3, 4, 5, 6, 0, 0],
            "one leading zero sample, three clip samples, one trailing zero"
        );
    }
}
