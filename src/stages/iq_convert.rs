//! Complex sample format conversion stage.
//!
//! [`IqConvert<T>`] converts complex `f32` samples into the complex storage
//! formats used by the rest of the library. Each component is multiplied by
//! the output format's scale (`128` for `i8`, a construction-time `full_scale`
//! for `i16`, or `1` for `f32`), rounded half away from zero, and clamped to
//! the output component range; non-finite components become zero. `f32` output
//! copies the samples unchanged.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{IqConvert, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let samples = 4096u64;
//! let mut convert = IqConvert::<i16>::new(device, 32768.0)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("converted iq"),
//!     size: convert.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! convert.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [samples, 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! `i8` output uses the fixed `128` normalization used by the input stages:
//!
//! ```rust,no_run
//! use sdr::{IqConvert, TypedBufferSlice};
//!
//! # fn run_i8(device: &wgpu::Device, input: wgpu::Buffer) -> sdr::Result<()> {
//! let samples = 4096u64;
//! let mut convert = IqConvert::<i8>::new(device)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("converted iq"),
//!     size: convert.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! convert.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [samples, 1, 1])?,
//!     &mut encoder,
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! The input and output may have any three-dimensional shape as long as both
//! shapes are equal; both are processed as raveled (row-major) data, so the
//! shape is only a length contract. `T` is the output scalar type and may be
//! `i8`, `i16`, or `f32`. The stage is stateless and keeps no scratch memory.
//!
//! Complex `i8` samples occupy two bytes per sample; the shader packs two
//! consecutive output samples into one 32-bit word, so an `i8` output must
//! contain an even total number of samples.
//!
//! # Buffer contract
//!
//! For `n` complex samples, both slices need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage. `sample_bytes` is `2` for
//! `i8`, `4` for `i16`, and `8` for `f32`.
//!
//! | buffer | shape             | bytes           |
//! |--------|-------------------|-----------------|
//! | input  | any shape (n)     | `n * 8`         |
//! | output | same as input (n) | `n * sample_bytes` |
//!
//! For `i8` output, `n` must be even. Slice byte offsets must be aligned to the
//! device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
//! and each used region must fit within the device's maximum storage-buffer
//! binding size. Input and output must not alias.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// A complex `f32` to complex storage sample conversion stage.
///
/// `T` is the output scalar type: `i8`, `i16`, or `f32`. Input buffers hold
/// [`Complex<f32>`] samples; output buffers hold [`Complex<T>`] samples with
/// the same shape. Use `IqConvert::<i8>::new`, `IqConvert::<i16>::new` (which
/// takes a `full_scale` normalization divisor), or `IqConvert::<f32>::new`.
///
/// See the [module documentation](self) for the conversion rules, an example,
/// and the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct IqConvert<T> {
    kind: ConvertKind,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
    _output: PhantomData<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ConvertKind {
    I8,
    I16 { full_scale: f32 },
    F32,
}

impl ConvertKind {
    fn output_bytes_per_sample(self) -> u64 {
        match self {
            ConvertKind::I8 => 2,
            ConvertKind::I16 { .. } => 4,
            ConvertKind::F32 => 8,
        }
    }

    fn output_is_i8(self) -> bool {
        matches!(self, ConvertKind::I8)
    }
}

impl<T> IqConvert<T> {
    fn build(device: &wgpu::Device, kind: ConvertKind) -> Result<Self> {
        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "iq convert bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "iq convert pipeline layout",
            &bind_group_layout,
        );
        let source = match kind {
            ConvertKind::I8 => i8_shader(),
            ConvertKind::I16 { full_scale } => i16_shader(full_scale),
            ConvertKind::F32 => F32_SHADER.to_owned(),
        };
        let pipeline = shared::create_pipeline(device, &pipeline_layout, &source, "iq convert");
        Ok(Self {
            kind,
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
            _output: PhantomData,
        })
    }

    /// Bytes produced for `samples` complex samples.
    pub fn output_size(&self, samples: u64) -> u64 {
        samples.saturating_mul(self.kind.output_bytes_per_sample())
    }

    /// Record conversion of complex `f32` samples into `output`.
    ///
    /// `input` and `output` are typed slices of the same shape; the input
    /// holds [`Complex<f32>`] samples and the output receives [`Complex<T>`]
    /// samples. Both backing buffers must have
    /// [`wgpu::BufferUsages::STORAGE`] usage, and the slices must not alias.
    ///
    /// For `i8` output, the shape must contain an even total number of
    /// samples. Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum
    /// storage-buffer binding size. Nothing is submitted; the caller finishes
    /// and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<T>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        let input_shape = input.shape();
        let output_shape = output.shape();
        if output_shape != input_shape {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[same as input]",
                actual: output_shape,
            });
        }
        let elements = input_shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::AddressOverflow {
                what: "input sample count",
            })?;
        if elements == 0 {
            return Ok(());
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }
        if elements > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input sample count",
            });
        }
        if self.kind.output_is_i8() && !elements.is_multiple_of(2) {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "an even total sample count for i8 output",
                actual: output_shape,
            });
        }

        let input_bytes =
            elements
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "input byte length",
                })?;
        let output_bytes = elements
            .checked_mul(<Complex<T> as TypedElement>::BYTE_SIZE)
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;
        self.bind.check("input", &input, input_bytes)?;
        self.bind.check("output", &output, output_bytes)?;

        let threads = if self.kind.output_is_i8() {
            elements / 2
        } else {
            elements
        };
        let workgroups = threads.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input sample count",
            });
        }

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "iq convert bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iq convert"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        Ok(())
    }
}

impl IqConvert<f32> {
    /// Build a complex `f32` copy stage.
    ///
    /// Output samples are copied unchanged.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::build(device, ConvertKind::F32)
    }
}

impl IqConvert<i8> {
    /// Build a complex `f32` to complex `i8` conversion stage.
    ///
    /// Each component is multiplied by `128`, rounded half away from zero, and
    /// clamped to `[-128, 127]`.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::build(device, ConvertKind::I8)
    }
}

impl IqConvert<i16> {
    /// Build a complex `f32` to complex `i16` conversion stage.
    ///
    /// Each component is multiplied by `full_scale`, rounded half away from
    /// zero, and clamped to `[-32768, 32767]`. `full_scale` must be finite and
    /// greater than zero.
    pub fn new(device: &wgpu::Device, full_scale: f32) -> Result<Self> {
        if !full_scale.is_finite() || full_scale <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "full_scale",
                reason: "must be finite and greater than zero",
            });
        }
        Self::build(device, ConvertKind::I16 { full_scale })
    }
}

const ROUNDING_WGSL: &str = r#"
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

/// WGSL for complex `f32` to complex `i8` conversion.
fn i8_shader() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

{rounding}

fn to_i8_byte(x: f32) -> u32 {{
    if (!finite_component(x)) {{
        return 0u;
    }}
    let v = clamp(round_half_away(x * 128.0), -128.0, 127.0);
    return bitcast<u32>(i32(v)) & 0xffu;
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    if (index >= arrayLength(&output)) {{
        return;
    }}
    let sample0 = index * 2u;
    let first = input[sample0];
    let second = input[sample0 + 1u];
    output[index] = to_i8_byte(first.x)
        | (to_i8_byte(first.y) << 8u)
        | (to_i8_byte(second.x) << 16u)
        | (to_i8_byte(second.y) << 24u);
}}
"#,
        rounding = ROUNDING_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

const F32_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let index = gid.y * (groups.x * 64u) + gid.x;
    if (index >= arrayLength(&input)) {
        return;
    }
    output[index] = input[index];
}
"#;

/// WGSL for complex `f32` to complex `i16` conversion with `FULL_SCALE`.
fn i16_shader(full_scale: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

const FULL_SCALE: f32 = {full_scale:?};

{rounding}

fn to_i16_component(x: f32) -> u32 {{
    if (!finite_component(x)) {{
        return 0u;
    }}
    let v = clamp(round_half_away(x * FULL_SCALE), -32768.0, 32767.0);
    return bitcast<u32>(i32(v)) & 0xffffu;
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    if (index >= arrayLength(&input)) {{
        return;
    }}
    let sample = input[index];
    output[index] = to_i16_component(sample.x) | (to_i16_component(sample.y) << 16u);
}}
"#,
        full_scale = full_scale,
        rounding = ROUNDING_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        crate::stages::shared::validate_wgsl(&i8_shader());
        crate::stages::shared::validate_wgsl(F32_SHADER);
        for scale in [32768.0f32, 2048.0, 3.25, 1.0e-6, 1.0e20] {
            crate::stages::shared::validate_wgsl(&i16_shader(scale));
        }
    }
}
