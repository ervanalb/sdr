//! AM demodulator processor.
//!
//! [`AmDemodulator`] converts a stream of complex `f32` baseband samples into
//! real `f32` samples by taking the complex magnitude:
//!
//! ```text
//! y[n] = |x[n]| = sqrt(re(x[n])^2 + im(x[n])^2)
//! ```
//!
//! Unlike an FM discriminator, magnitude demodulation does not differentiate
//! phase, so the processor is stateless and every output depends only on its
//! matching input sample. Apply any desired amplitude scaling with a separate
//! gain stage.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{AmDemodulator, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! let samples = 4096u64;
//! let mut demod = AmDemodulator::new(device)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("am output"),
//!     size: demod.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! demod.encode(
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
//! # Shapes and streaming
//!
//! The input may have any three-dimensional shape and the output must have the
//! same shape; both are processed as plain raveled (row-major) data, so the
//! shape is only a length contract. There is no retained state, so successive
//! calls are independent and need no reset.
//!
//! # Buffer contract
//!
//! Input holds complex `f32` samples and output holds real `f32` samples;
//! both need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage.
//!
//! | buffer | shape           | bytes          |
//! |--------|-----------------|----------------|
//! | input  | any             | `n * 8`        |
//! | output | same as input   | `n * 4`        |
//!
//! Both are processed as raveled data, so the shape is only a length contract.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Bytes per `f32` output element.
const F32_BYTES: u64 = 4;

/// A complex-magnitude AM demodulator.
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct AmDemodulator {
    bind_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
}

impl AmDemodulator {
    /// Build an AM demodulator.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        let limits = shared::kernel_limits(device)?;

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr am demod bind group layout",
            &[read, write],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr am demod pipeline layout",
            &bind_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &demod_shader(),
            "wgpu-sdr am demod",
        );

        Ok(Self {
            bind_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Bytes produced for an input of `elements` complex samples.
    pub fn output_size(&self, elements: u64) -> u64 {
        elements.saturating_mul(F32_BYTES)
    }

    /// Record the demodulation into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` samples of any shape and
    /// `output` is a typed slice of `f32` with the same shape. Elements are
    /// processed in raveled order; see the [module documentation](self). Both
    /// backing buffers must be created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Input and output must not alias. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within the
    /// device's maximum storage-buffer binding size.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this processor was constructed with; it is
    /// used only to create the per-call bind group.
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

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let workgroups = elements.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        // The shader linearizes invocations across the two dispatch dimensions
        // in 32 bits; reject the (very large) inputs where that could wrap.
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }

        let input_binding = shared::bind_slice(&input, input_bytes);
        let output_binding = shared::bind_slice(&output, output_bytes);
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_layout,
            "wgpu-sdr am demod bind group",
            &[
                wgpu::BindingResource::Buffer(input_binding),
                wgpu::BindingResource::Buffer(output_binding),
            ],
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr am demod"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }

    fn check_bindable(
        &self,
        name: &'static str,
        slice: &wgpu::BufferSlice<'_>,
        bound_size: u64,
    ) -> Result<()> {
        shared::check_bindable(
            name,
            slice,
            bound_size,
            self.buffer_alignment,
            self.max_binding_size,
        )
    }
}

/// WGSL for complex magnitude.
///
/// The linearization of the invocation id matches [`shared::split_dispatch`]:
/// the `y` index counts `x`-rows of workgroups.
fn demod_shader() -> String {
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

    output[index] = length(input[index]);
}}
"#,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "am shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "am shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        validate(&demod_shader());
    }
}
