//! Building blocks shared by the processors.
//!
//! These are plain functions and small value types, not a trait hierarchy:
//! each processor owns its own GPU resources and `encode` logic, but the
//! FFT-stage rendering, overlap-state plumbing, window construction, and
//! buffer validation are identical, so they live here once.

use std::num::NonZeroU64;

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::fft::{FftPlan, FftStage};
use crate::kernels::{
    CMUL_WGSL, IoFusion, PLAIN_LOAD, PLAIN_LOAD_FN, PLAIN_STORE, PLAIN_STORE_FN, SRC_TYPE_F32,
    SRC_TYPE_I8, SRC_TYPE_I16, StageOptions, StateUpdateOptions, render_plain_stage, render_stage,
    render_state_update,
};
use crate::slice::TypedElement;

/// Bytes per real `f32` element.
pub(crate) const F32_BYTES: u64 = core::mem::size_of::<f32>() as u64;

/// Bytes per complex `f32` sample.
pub(crate) const COMPLEX_F32_BYTES: u64 = <Complex<f32> as TypedElement>::BYTE_SIZE;

/// Default compute workgroup size.
pub(crate) const WORKGROUP_SIZE: u32 = 64;

/// How the generated reader widens and normalizes input samples to
/// complex `f32`.
#[derive(Debug, Clone, Copy)]
enum InputFormat {
    F32,
    I8,
    I16 { full_scale: f32 },
}

/// WGSL and layout details for one input sample format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InputKind {
    /// Bytes per complex sample.
    pub(crate) sample_bytes: u64,
    /// WGSL type of the read-only source binding.
    pub(crate) src_wgsl_type: &'static str,
    /// WGSL expression for the number of complex samples in the binding.
    pub(crate) total_samples_wgsl: &'static str,
    /// Sample conversion performed by the reader.
    format: InputFormat,
}

impl InputKind {
    /// WGSL functions defining `read_input_sample(sample: u32) -> vec2<f32>`.
    pub(crate) fn reader_wgsl(self) -> String {
        match self.format {
            InputFormat::F32 => F32_READER_WGSL.to_owned(),
            InputFormat::I8 => I8_READER_WGSL.to_owned(),
            InputFormat::I16 { full_scale } => i16_reader_wgsl(full_scale),
        }
    }
}

const F32_READER_WGSL: &str = r#"
fn read_input_sample(sample: u32) -> vec2<f32> {
    let base = sample * 2u;
    return vec2<f32>(src[base], src[base + 1u]);
}
"#;

const I8_READER_WGSL: &str = r#"
fn read_input_byte(byte: u32) -> f32 {
    let word = src[byte >> 2u];
    let shift = (byte & 3u) * 8u;
    let raw = (word >> shift) & 0xffu;
    return f32(bitcast<i32>(raw << 24u) >> 24u) * (1.0 / 128.0);
}

fn read_input_sample(sample: u32) -> vec2<f32> {
    let byte = sample << 1u;
    return vec2<f32>(read_input_byte(byte), read_input_byte(byte + 1u));
}
"#;

/// Complex `f32` input.
pub(crate) const F32_INPUT: InputKind = InputKind {
    sample_bytes: <Complex<f32> as TypedElement>::BYTE_SIZE,
    src_wgsl_type: SRC_TYPE_F32,
    total_samples_wgsl: "arrayLength(&src) / 2u",
    format: InputFormat::F32,
};

/// Complex `i8` input.
pub(crate) const I8_INPUT: InputKind = InputKind {
    sample_bytes: <Complex<i8> as TypedElement>::BYTE_SIZE,
    src_wgsl_type: SRC_TYPE_I8,
    total_samples_wgsl: "arrayLength(&src) * 2u",
    format: InputFormat::I8,
};

/// WGSL reader for complex `i16` input divided by `full_scale`.
///
/// Each complex sample is one little-endian 32-bit word holding the real
/// component in the low 16 bits and the imaginary component in the high 16
/// bits. Sign extension uses a 16-bit left shift followed by an arithmetic
/// right shift.
fn i16_reader_wgsl(full_scale: f32) -> String {
    format!(
        r#"
const FULL_SCALE: f32 = {full_scale:.9e};

fn read_input_component(component: u32) -> f32 {{
    let signed = bitcast<i32>(component << 16u) >> 16u;
    return f32(signed) / FULL_SCALE;
}}

fn read_input_sample(sample: u32) -> vec2<f32> {{
    let word = src[sample];
    return vec2<f32>(
        read_input_component(word & 0xffffu),
        read_input_component(word >> 16u),
    );
}}
"#
    )
}

/// Validate a complex `i16` full-scale normalization and describe its input
/// reader.
pub(crate) fn i16_input(full_scale: f32) -> Result<InputKind> {
    if !full_scale.is_finite() || full_scale <= 0.0 {
        return Err(Error::InvalidParameter {
            name: "full_scale",
            reason: "must be finite and greater than zero",
        });
    }
    Ok(InputKind {
        sample_bytes: <Complex<i16> as TypedElement>::BYTE_SIZE,
        src_wgsl_type: SRC_TYPE_I16,
        total_samples_wgsl: "arrayLength(&src)",
        format: InputFormat::I16 { full_scale },
    })
}

/// WGSL fragment that assembles one windowed sample of an output frame.
///
/// Indices are relative to the bound input slice. `state` holds the second
/// half of the previous call's last chunk; `window` holds the window that the
/// stage applies.
pub(crate) const FRAME_LOAD_DEFINITION: &str = r#"
fn load_frame(frame: u32, index: u32) -> vec2<f32> {
    let half = N >> 1u;
    let chunk = frame >> 1u;
    var value: vec2<f32>;
    if ((frame & 1u) == 1u) {
        value = read_input_sample(chunk * N + index);
    } else if (index < half) {
        if (chunk == 0u) {
            value = state[index];
        } else {
            value = read_input_sample(chunk * N - half + index);
        }
    } else {
        value = read_input_sample(chunk * N + index - half);
    }
    return value * window[index];
}
"#;

/// WGSL fragment that writes one FFT output sample with the DC shift and the
/// `1 / N` scale fused into the store.
pub(crate) const SHIFTED_STORE_DEFINITION: &str = r#"
fn store_shifted(frame: u32, index: u32, value: vec2<f32>) {
    let shifted = (index + (N >> 1u)) & (N - 1u);
    let base = frame * N * 2u + shifted * 2u;
    dst[base] = value.x / f32(N);
    dst[base + 1u] = value.y / f32(N);
}
"#;

/// Validate a requested chunk size and build its FFT plan.
pub(crate) fn plan(chunk_size: usize) -> Result<(u32, FftPlan)> {
    let chunk_size = u32::try_from(chunk_size).map_err(|_| Error::InvalidChunkSize {
        chunk_size,
        minimum: 2,
    })?;
    let plan = FftPlan::new(chunk_size)?;
    Ok((chunk_size, plan))
}

/// Device limits applied when validating caller buffer slices.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindLimits {
    /// Required alignment of caller slice offsets for storage bindings.
    pub(crate) buffer_alignment: u64,
    /// Largest storage-buffer binding the device accepts.
    pub(crate) max_binding_size: u64,
}

impl BindLimits {
    /// Build slice binding limits from raw alignment and binding-size limits.
    pub(crate) fn new(buffer_alignment: u64, max_binding_size: u64) -> Self {
        Self {
            buffer_alignment,
            max_binding_size,
        }
    }

    /// Validate a slice's alignment, usage, and binding size.
    pub(crate) fn check(
        &self,
        name: &'static str,
        slice: &wgpu::BufferSlice<'_>,
        bound_size: u64,
    ) -> Result<()> {
        if slice.offset() % self.buffer_alignment != 0 {
            return Err(Error::MisalignedBufferSlice {
                name,
                offset: slice.offset(),
                alignment: self.buffer_alignment,
            });
        }
        let usage = slice.buffer().usage();
        if !usage.contains(wgpu::BufferUsages::STORAGE) {
            return Err(Error::MissingBufferUsage {
                name,
                required: wgpu::BufferUsages::STORAGE,
                actual: usage,
            });
        }
        if bound_size > self.max_binding_size {
            return Err(Error::BufferTooLarge {
                name,
                size: bound_size,
                maximum: self.max_binding_size,
            });
        }
        Ok(())
    }
}

/// Device limits a processor needs at construction time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeviceLimits {
    /// Validation limits for caller buffer slices.
    pub(crate) bind: BindLimits,
    /// Largest number of frames a single dispatch may address.
    pub(crate) max_frames: u32,
    /// Workgroups in the overlap-state update dispatch.
    pub(crate) state_workgroups: u32,
}

/// Workgroups in the overlap-state update dispatch for a complex chunk.
fn state_workgroups(chunk_size: u32) -> u32 {
    (chunk_size / 2).div_ceil(WORKGROUP_SIZE)
}

/// Validate that the widest FFT stage and the overlap-state update both fit
/// within one dispatch dimension, returning the state-update workgroups.
fn check_dispatch_limits(plan: &FftPlan, chunk_size: u32, maximum: u32) -> Result<u32> {
    let widest_groups = plan
        .stages()
        .iter()
        .map(|stage| stage.groups(chunk_size))
        .max()
        .unwrap_or(0);
    let widest_workgroups = widest_groups.div_ceil(WORKGROUP_SIZE);
    if widest_workgroups > maximum {
        return Err(Error::ChunkTooLarge {
            chunk_size,
            workgroups: widest_workgroups,
            workgroup_size: WORKGROUP_SIZE,
            maximum,
        });
    }

    let state_workgroups = state_workgroups(chunk_size);
    if state_workgroups > maximum {
        return Err(Error::ChunkTooLarge {
            chunk_size,
            workgroups: state_workgroups,
            workgroup_size: WORKGROUP_SIZE,
            maximum,
        });
    }
    Ok(state_workgroups)
}

/// Check the device's dispatch limits and return the limits processors store.
pub(crate) fn device_limits(
    device: &wgpu::Device,
    plan: &FftPlan,
    chunk_size: u32,
) -> Result<DeviceLimits> {
    let limits = device.limits();
    let max_workgroup_size = limits
        .max_compute_invocations_per_workgroup
        .min(limits.max_compute_workgroup_size_x);
    if WORKGROUP_SIZE > max_workgroup_size {
        return Err(Error::InvalidWorkgroupSize {
            workgroup_size: WORKGROUP_SIZE,
            maximum: max_workgroup_size,
        });
    }

    let state_workgroups = check_dispatch_limits(
        plan,
        chunk_size,
        limits.max_compute_workgroups_per_dimension,
    )?;

    Ok(DeviceLimits {
        bind: BindLimits::new(
            u64::from(limits.min_storage_buffer_offset_alignment),
            limits.max_storage_buffer_binding_size,
        ),
        max_frames: limits.max_compute_workgroups_per_dimension,
        state_workgroups,
    })
}

/// The periodic Hann window `w[n] = 0.5 - 0.5 cos(2 pi n / N)`.
pub(crate) fn hann_window(chunk_size: u32) -> Vec<f32> {
    (0..chunk_size)
        .map(|n| {
            let phase = std::f64::consts::TAU * f64::from(n) / f64::from(chunk_size);
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect()
}

/// Device limits needed by processors that do not plan an FFT.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelLimits {
    /// Validation limits for caller buffer slices.
    pub(crate) bind: BindLimits,
    /// Largest number of workgroups a single dispatch dimension accepts.
    pub(crate) max_workgroups: u32,
}

/// Check the device's fixed workgroup size and return the limits a simple
/// (non-FFT) processor stores.
pub(crate) fn kernel_limits(device: &wgpu::Device) -> Result<KernelLimits> {
    let limits = device.limits();
    let max_workgroup_size = limits
        .max_compute_invocations_per_workgroup
        .min(limits.max_compute_workgroup_size_x);
    if WORKGROUP_SIZE > max_workgroup_size {
        return Err(Error::InvalidWorkgroupSize {
            workgroup_size: WORKGROUP_SIZE,
            maximum: max_workgroup_size,
        });
    }
    Ok(KernelLimits {
        bind: BindLimits::new(
            u64::from(limits.min_storage_buffer_offset_alignment),
            limits.max_storage_buffer_binding_size,
        ),
        max_workgroups: limits.max_compute_workgroups_per_dimension,
    })
}

/// Lay `workgroups` workgroups out across the `x` and `y` dispatch
/// dimensions.
///
/// Each dimension can address at most `maximum` workgroups, so large
/// dispatches are split into several `y` rows. The shaders linearize with
/// `workgroup_id.y * num_workgroups.x + workgroup_id.x`.
pub(crate) fn split_dispatch(workgroups: u64, maximum: u32) -> Result<(u32, u32)> {
    let maximum = u64::from(maximum);
    let x = workgroups.min(maximum).max(1);
    let y = workgroups.div_ceil(x);
    if y > maximum || x * y > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "dispatch size",
        });
    }
    Ok((x as u32, y as u32))
}

/// Create a bind group whose bindings are numbered `0..` from `resources`.
pub(crate) fn create_bind_group(
    device: &wgpu::Device,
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

/// Copy `bytes` between buffers, skipping empty copies.
pub(crate) fn copy_bytes(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_offset: u64,
    destination: &wgpu::Buffer,
    destination_offset: u64,
    bytes: u64,
) {
    if bytes == 0 {
        return;
    }
    debug_assert_eq!(source_offset % 4, 0);
    debug_assert_eq!(destination_offset % 4, 0);
    debug_assert_eq!(bytes % 4, 0);
    encoder.copy_buffer_to_buffer(
        source,
        source_offset,
        destination,
        destination_offset,
        bytes,
    );
}

/// Repack a produced stream into fixed-size output rows.
///
/// The old remainder is prepended to the stream; full rows are written to the
/// output, and the trailing partial row replaces the remainder. Returns the new
/// remainder length in samples.
#[allow(clippy::too_many_arguments)]
pub(crate) fn repack_stream(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_offset: u64,
    element_bytes: u64,
    remainder: &wgpu::Buffer,
    output: &wgpu::Buffer,
    output_offset: u64,
    carried: u64,
    produced: u64,
    output_chunk: u64,
) -> u32 {
    let total = carried + produced;
    let split = (total / output_chunk) * output_chunk;
    let remainder_len = total - split;

    if split == 0 {
        copy_bytes(
            encoder,
            source,
            source_offset,
            remainder,
            carried * element_bytes,
            produced * element_bytes,
        );
    } else {
        copy_bytes(
            encoder,
            remainder,
            0,
            output,
            output_offset,
            carried * element_bytes,
        );
        let into_output = split - carried;
        copy_bytes(
            encoder,
            source,
            source_offset,
            output,
            output_offset + carried * element_bytes,
            into_output * element_bytes,
        );
        copy_bytes(
            encoder,
            source,
            source_offset + into_output * element_bytes,
            remainder,
            0,
            (produced - into_output) * element_bytes,
        );
    }

    remainder_len as u32
}

/// Dispatch every stage of a two-buffer FFT chain starting in `start`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_fft_chain(
    pass: &mut wgpu::ComputePass<'_>,
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    twiddles: &wgpu::Buffer,
    stages: &[StagePipeline],
    buffers: &[wgpu::BufferBinding<'_>; 2],
    start: usize,
    rows: u32,
) {
    let mut source = start;
    for stage in stages {
        let destination = 1 - source;
        let bind_group = create_bind_group(
            device,
            layout,
            "wgpu-sdr fft stage",
            &[
                wgpu::BindingResource::Buffer(buffers[source].clone()),
                wgpu::BindingResource::Buffer(buffers[destination].clone()),
                twiddles.as_entire_binding(),
            ],
        );
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(stage.workgroups, rows, 1);
        source = destination;
    }
}

/// Create a buffer initialized from raw bytes.
pub(crate) fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage,
    })
}

/// Create a bind-group layout whose bindings are numbered `0..` with the given
/// storage-buffer types.
pub(crate) fn create_bind_group_layout(
    device: &wgpu::Device,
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

/// Create a pipeline layout with a single bind group.
pub(crate) fn create_pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    })
}

/// Compile one WGSL compute pipeline.
pub(crate) fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
    label: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Bind a caller slice's exact region, with an explicit length.
pub(crate) fn bind_slice<'a>(slice: &wgpu::BufferSlice<'a>, size: u64) -> wgpu::BufferBinding<'a> {
    wgpu::BufferBinding {
        buffer: slice.buffer(),
        offset: slice.offset(),
        size: NonZeroU64::new(size),
    }
}

/// One compiled FFT stage and its dispatch geometry.
#[derive(Debug, Clone)]
pub(crate) struct StagePipeline {
    /// Compiled compute pipeline.
    pub(crate) pipeline: wgpu::ComputePipeline,
    /// Workgroups in the `x` dimension.
    pub(crate) workgroups: u32,
}

/// Render the WGSL for one FFT stage.
///
/// The first stage fuses overlap assembly, input conversion, and windowing
/// into its loader; the last stage uses `store_definition` / `store_function`
/// as its store, and intermediate stages use plain buffered I/O.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_shader(
    chunk_size: u32,
    workgroup_size: u32,
    index: usize,
    stage_count: usize,
    stage: &FftStage,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
) -> String {
    let first = index == 0;
    let last = index + 1 == stage_count;

    let mut definitions = String::new();
    let (load_fn, src_type) = if first {
        let reader = input.reader_wgsl();
        definitions.push_str(&reader);
        definitions.push('\n');
        definitions.push_str(FRAME_LOAD_DEFINITION);
        ("load_frame", input.src_wgsl_type)
    } else {
        definitions.push_str(PLAIN_LOAD);
        (PLAIN_LOAD_FN, SRC_TYPE_F32)
    };
    definitions.push('\n');

    let store_fn = if last {
        definitions.push_str(store_definition);
        store_function
    } else {
        definitions.push_str(PLAIN_STORE);
        PLAIN_STORE_FN
    };

    let fusion = IoFusion {
        definitions,
        load: load_fn.to_owned(),
        store: store_fn.to_owned(),
        prologue: String::new(),
        epilogue: String::new(),
    };
    render_stage(
        stage.radix,
        &StageOptions {
            chunk_size,
            workgroup_size,
            p: stage.p,
            src_type,
            fusion: &fusion,
        },
    )
}

/// Compile one stage of an FFT plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    chunk_size: u32,
    index: usize,
    stage_count: usize,
    stage: &FftStage,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
    label: &str,
) -> StagePipeline {
    let source = stage_shader(
        chunk_size,
        WORKGROUP_SIZE,
        index,
        stage_count,
        stage,
        input,
        store_definition,
        store_function,
    );
    StagePipeline {
        pipeline: create_pipeline(device, layout, &source, &format!("{label} stage {index}")),
        workgroups: stage.groups(chunk_size).div_ceil(WORKGROUP_SIZE),
    }
}

/// Compile every stage of an FFT plan with the given last-stage store.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    plan: &FftPlan,
    chunk_size: u32,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
    label: &str,
) -> Vec<StagePipeline> {
    let stage_count = plan.stages().len();
    plan.stages()
        .iter()
        .enumerate()
        .map(|(index, stage)| {
            build_stage_pipeline(
                device,
                layout,
                chunk_size,
                index,
                stage_count,
                stage,
                input,
                store_definition,
                store_function,
                label,
            )
        })
        .collect()
}

/// Compile plain buffered FFT stages for a plan.
///
/// The input is expected to be laid out as contiguous `chunk_size`-sample
/// frames, with the frame index in `gid.y`.
pub(crate) fn build_plain_stage_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    plan: &FftPlan,
    chunk_size: u32,
    label: &str,
) -> Vec<StagePipeline> {
    plan.stages()
        .iter()
        .enumerate()
        .map(|(index, stage)| StagePipeline {
            pipeline: create_pipeline(
                device,
                layout,
                &render_plain_stage(stage.radix, chunk_size, WORKGROUP_SIZE, stage.p),
                &format!("{label} stage {index}"),
            ),
            workgroups: stage.groups(chunk_size).div_ceil(WORKGROUP_SIZE),
        })
        .collect()
}

/// WGSL for the pointwise conjugate multiply of a Bluestein convolution.
///
/// Bindings are `[spectrum, kernel, result]`, all complex `vec2<f32>` arrays;
/// the kernel is shared by [`super::Istft`] and [`super::RealIstft`].
pub(crate) fn bluestein_multiply_shader(padded: u32, workgroup_size: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> kernel: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<f32>>;

const PADDED: u32 = {padded}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= PADDED) {{ return; }}

    let position = row * PADDED + index;
    let product = cmul(spectrum[position], kernel[index]);
    result[position] = vec2<f32>(product.x, -product.y);
}}
"#,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = workgroup_size,
    )
}

/// Render the kernel that copies the second half of the last real input chunk
/// into the real overlap-state buffer.
///
/// The source binding is the caller's real input slice and the state binding is
/// the processor's persistent buffer. `frame_size` is the full real frame
/// length, so the half-chunk is `frame_size / 2` samples.
pub(crate) fn real_state_shader(frame_size: u32, workgroup_size: u32) -> String {
    let half = frame_size / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;

const HALF: u32 = {half}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let total = arrayLength(&src);
    if (total < HALF) {{ return; }}
    let start = total - HALF;
    let index = gid.x;
    if (index >= HALF) {{ return; }}
    state[index] = src[start + index];
}}
"#,
        half = half,
        workgroup_size = workgroup_size,
    )
}

/// Render the kernel that copies the second half-chunk for the complex STFT.
pub(crate) fn state_shader(chunk_size: u32, workgroup_size: u32, input: InputKind) -> String {
    let reader = input.reader_wgsl();
    render_state_update(&StateUpdateOptions {
        chunk_size,
        workgroup_size,
        src_type: input.src_wgsl_type,
        read_definition: &reader,
        read_fn: "read_input_sample",
        total_samples_expression: input.total_samples_wgsl,
        prologue: "",
        epilogue: "",
    })
}

/// Parse and validate one generated WGSL shader with naga, panicking with the
/// shader source when parsing or validation fails.
#[cfg(test)]
pub(crate) fn validate_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
        panic!(
            "shader failed to parse:\n{}\n--- source ---\n{source}",
            err.emit_to_string(source)
        )
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator.validate(&module).unwrap_or_else(|err| {
        panic!(
            "shader failed validation:\n{}\n--- source ---\n{source}",
            err.emit_to_string(source)
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i16_input_validates_full_scale_and_renders_reader() {
        for scale in [32768.0f32, 2048.0, 3.3, 1.0e-6, 1.0e20] {
            let input = i16_input(scale).expect("valid full scale");
            assert_eq!(input.sample_bytes, 4);
            assert_eq!(input.src_wgsl_type, SRC_TYPE_I16);
            assert_eq!(input.total_samples_wgsl, "arrayLength(&src)");
            let reader = input.reader_wgsl();
            assert!(reader.contains("FULL_SCALE"));
            assert!(reader.contains("read_input_sample"));
        }
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = i16_input(bad).unwrap_err();
            assert!(
                matches!(
                    error,
                    Error::InvalidParameter {
                        name: "full_scale",
                        ..
                    }
                ),
                "unexpected error for {bad}: {error}"
            );
        }
    }

    #[test]
    fn accepts_dispatches_that_fit_both_limits() {
        let chunk_size = 1 << 20;
        let plan = FftPlan::new(chunk_size).expect("plan");
        assert_eq!(
            check_dispatch_limits(&plan, chunk_size, 65_535).unwrap(),
            state_workgroups(chunk_size),
        );
    }

    #[test]
    fn rejects_state_dispatch_that_exceeds_the_dimension_limit() {
        // Choose a per-dimension limit between the widest FFT stage's needs
        // and the state update's needs, so only the state check rejects it:
        // a 2^22-point chunk needs 16,384 workgroups for the FFT but 32,768
        // for the state update.
        let chunk_size = 1 << 22;
        let plan = FftPlan::new(chunk_size).expect("plan");
        let maximum = state_workgroups(chunk_size) - 1;

        let widest = plan
            .stages()
            .iter()
            .map(|stage| stage.groups(chunk_size))
            .max()
            .unwrap();
        assert!(widest.div_ceil(WORKGROUP_SIZE) <= maximum, "FFT stage fits");
        assert!(
            state_workgroups(chunk_size) > maximum,
            "state update does not fit"
        );

        match check_dispatch_limits(&plan, chunk_size, maximum) {
            Err(Error::ChunkTooLarge {
                workgroups,
                maximum: reported,
                ..
            }) => {
                assert_eq!(workgroups, state_workgroups(chunk_size));
                assert_eq!(reported, maximum);
            }
            other => panic!("expected ChunkTooLarge, got {other:?}"),
        }
    }
}
