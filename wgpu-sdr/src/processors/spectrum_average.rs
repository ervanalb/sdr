//! Spectrum-averaging processor.
//!
//! [`SpectrumAverager`] collapses every fixed-size group of consecutive rows
//! into one row by taking the arithmetic mean of each column:
//!
//! ```text
//! output[g, c] = (1 / group_size) * sum_{k=0}^{group_size-1} input[g * group_size + k, c]
//! ```
//!
//! It is intended for power spectra: a spectrogram produces one spectrum per
//! FFT hop, and averaging a group of hops yields one display row per coarser
//! time interval without any CPU work.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{SpectrumAverager, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, rows: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // Average every 4 spectra into one.
//! let mut averager = SpectrumAverager::new(device, 4)?;
//! let input_rows = 16u64;
//! let width = 1024u64;
//! let groups = input_rows / 4;
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("averaged spectra"),
//!     size: groups * width * 4,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! averager.encode(
//!     device,
//!     TypedBufferSlice::new(rows.slice(..), [input_rows, width, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [groups, width, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Buffer contract
//!
//! Both slices hold real `f32` values and need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage. The input row count must be
//! a multiple of `group_size`.
//!
//! | buffer | shape                        | bytes              |
//! |--------|------------------------------|--------------------|
//! | input  | `[rows, width, 1]`           | `rows * width * 4` |
//! | output | `[rows / group_size, width, 1]` | `rows * width * 4 / group_size` |
//!
//! The input is never modified, so it can feed other processors at the same
//! time. The processor is stateless.

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, WORKGROUP_SIZE};

/// Bytes per `f32` element.
const F32_BYTES: u64 = 4;

/// A fixed-group-size row averager.
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug, Clone)]
pub struct SpectrumAverager {
    group_size: u32,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
}

impl SpectrumAverager {
    /// Build an averager that collapses each run of `group_size` rows into one.
    ///
    /// `group_size` must be at least one.
    pub fn new(device: &wgpu::Device, group_size: usize) -> Result<Self> {
        let group_size = u32::try_from(group_size).map_err(|_| Error::InvalidParameter {
            name: "group_size",
            reason: "must fit in 32 bits",
        })?;
        if group_size == 0 {
            return Err(Error::InvalidParameter {
                name: "group_size",
                reason: "must be at least one",
            });
        }

        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr spectrum averager bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr spectrum averager pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &average_shader(group_size),
            "wgpu-sdr spectrum averager",
        );

        Ok(Self {
            group_size,
            bind_group_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// The number of input rows collapsed into each output row.
    pub fn group_size(&self) -> u32 {
        self.group_size
    }

    /// Record the averaging into `encoder`.
    ///
    /// `input` is a typed slice of `f32` shaped `[rows, width, 1]` and
    /// `output` is a typed slice of `f32` shaped
    /// `[rows / group_size, width, 1]`. Both backing buffers must be created
    /// with [`wgpu::BufferUsages::STORAGE`], and the slices must not alias.
    ///
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum
    /// storage-buffer binding size. Nothing is submitted; the caller finishes
    /// and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let output_shape = output.shape();
        let rows = input_shape[0];
        let width = input_shape[1];
        if input_shape[2] != 1 || width == 0 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, width >= 1, 1]",
                actual: input_shape,
            });
        }
        let group_size = u64::from(self.group_size);
        if !rows.is_multiple_of(group_size) {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows divisible by group_size, width, 1]",
                actual: input_shape,
            });
        }
        let groups = rows / group_size;
        if output_shape != [groups, width, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[rows / group_size, width, 1]",
                actual: output_shape,
            });
        }
        if rows == 0 {
            return Ok(());
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }

        let samples = rows.checked_mul(width).ok_or(Error::AddressOverflow {
            what: "input sample count",
        })?;
        if samples > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input sample count",
            });
        }
        let input_bytes = samples
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let output_bytes = groups
            .checked_mul(width)
            .and_then(|count| count.checked_mul(F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let x_workgroups = width.div_ceil(u64::from(WORKGROUP_SIZE));
        if x_workgroups > u64::from(self.max_workgroups) {
            return Err(Error::ChunkTooLarge {
                chunk_size: u32::try_from(width).unwrap_or(u32::MAX),
                workgroups: u32::try_from(x_workgroups).unwrap_or(u32::MAX),
                workgroup_size: WORKGROUP_SIZE,
                maximum: self.max_workgroups,
            });
        }
        if groups > u64::from(self.max_workgroups) {
            return Err(Error::ChunkTooLarge {
                chunk_size: u32::try_from(groups).unwrap_or(u32::MAX),
                workgroups: u32::try_from(groups).unwrap_or(u32::MAX),
                workgroup_size: WORKGROUP_SIZE,
                maximum: self.max_workgroups,
            });
        }

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "wgpu-sdr spectrum averager bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgpu-sdr spectrum averager"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x_workgroups as u32, groups as u32, 1);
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

/// WGSL for the grouped arithmetic mean.
///
/// The dispatch is `(width / workgroup_size, groups, 1)`, so `num_workgroups.y`
/// is the group count and the column width follows from the bound lengths.
fn average_shader(group_size: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

const GROUP_SIZE: u32 = {group_size}u;
const INV_GROUP_SIZE: f32 = {inv_group_size:?};

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {{
    let group_count = groups.y;
    let width = arrayLength(&output) / group_count;
    let column = workgroup.x * {workgroup_size}u + local_index;
    if (column >= width) {{
        return;
    }}

    let group = workgroup.y;
    let first_row = group * GROUP_SIZE;
    var sum = 0.0;
    for (var row_offset = 0u; row_offset < GROUP_SIZE; row_offset = row_offset + 1u) {{
        sum = sum + input[(first_row + row_offset) * width + column];
    }}
    output[group * width + column] = sum * INV_GROUP_SIZE;
}}
"#,
        group_size = group_size,
        inv_group_size = 1.0 / group_size as f32,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "spectrum averager shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "spectrum averager shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for group_size in [1u32, 2, 3, 4, 8, 17, 64] {
            validate(&average_shader(group_size));
        }
    }
}
