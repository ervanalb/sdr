//! Complex power stage.
//!
//! [`ComplexPower`] converts a stream of complex `f32` samples into the real
//! squared magnitude of each sample:
//!
//! ```text
//! y[n] = |x[n]|^2 = re(x[n])^2 + im(x[n])^2
//! ```
//!
//! The stage is stateless and processes its inputs as a flat stream, so the
//! shape of the input and output is only a length contract.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{ComplexPower, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let samples = 4096u64;
//! let mut power = ComplexPower::new(device)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("power output"),
//!     size: power.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! power.encode(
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
//! # Buffer contract
//!
//! Input holds complex `f32` samples and output holds real `f32` samples of
//! the same total element count; both need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage.
//!
//! | buffer | shape         | bytes   |
//! |--------|---------------|---------|
//! | input  | any           | `n * 8` |
//! | output | same as input | `n * 4` |
//!
//! Both are processed as raveled data, so the shape is only a length contract.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, F32_BYTES, WORKGROUP_SIZE};

/// A complex squared-magnitude stage.
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct ComplexPower {
    bind_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl ComplexPower {
    /// Build a complex power stage.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        let limits = shared::kernel_limits(device)?;

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_layout = shared::create_bind_group_layout(
            device,
            "complex power bind group layout",
            &[read, write],
        );
        let pipeline_layout =
            shared::create_pipeline_layout(device, "complex power pipeline layout", &bind_layout);
        let pipeline =
            shared::create_pipeline(device, &pipeline_layout, &power_shader(), "complex power");

        Ok(Self {
            bind_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Bytes produced for an input of `elements` complex samples.
    pub fn output_size(&self, elements: u64) -> u64 {
        elements.saturating_mul(F32_BYTES)
    }

    /// Record the power conversion into `encoder`.
    ///
    /// `input` holds complex `f32` samples of any shape and `output` holds
    /// `f32` samples with the same total element count. Elements are processed
    /// in raveled order. Both backing buffers must have
    /// [`wgpu::BufferUsages::STORAGE`] usage, and input and output must not
    /// alias.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let shape = input.shape();
        if output.shape() != shape {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[same as input]",
                actual: output.shape(),
            });
        }

        let elements = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::AddressOverflow {
                what: "input element count",
            })?;
        if elements == 0 {
            return Ok(());
        }
        if elements > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }

        let input_bytes =
            elements
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "input byte length",
                })?;
        let output_bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.bind.check("input", &input, input_bytes)?;
        self.bind.check("output", &output, output_bytes)?;

        let workgroups = elements.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_layout,
            "complex power bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("complex power"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }
}

/// WGSL for the complex squared magnitude.
fn power_shader() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let total = arrayLength(&input);
    if (index >= total) {{
        return;
    }}

    let value = input[index];
    output[index] = value.x * value.x + value.y * value.y;
}}
"#,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shader_validates() {
        crate::stages::shared::validate_wgsl(&power_shader());
    }
}
