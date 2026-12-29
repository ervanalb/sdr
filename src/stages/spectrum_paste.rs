//! Spectrum slice paste/accumulate stage.
//!
//! [`SpectrumPaste`] copies rows of a narrow complex spectrum into a wider
//! destination spectrum at a fixed bin offset. Each destination row is either
//! overwritten (zeros outside the pasted slice) or accumulated onto, which
//! allows several narrow spectra to be summed into one wide spectrum before an
//! inverse transform.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{SpectrumPaste, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, narrow: wgpu::Buffer) -> sdr::Result<()> {
//! let rows = 4u64;
//! let mut paste = SpectrumPaste::new(device, 100, 512, 200, false)?;
//! let wide = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("wide spectrum"),
//!     size: rows * 512 * 8,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! paste.encode(
//!     device,
//!     TypedBufferSlice::new(narrow.slice(..), [rows, 100, 1])?,
//!     TypedBufferSlice::new(wide.slice(..), [rows, 512, 1])?,
//!     0,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! `dest_start_bin` is the destination bin index of input bin zero, and
//! `input_width + dest_start_bin <= output_width` is required. `dest_row_start`
//! selects the first destination row written at encode time; the output slice
//! must hold at least `dest_row_start + rows` rows. With `accumulate = false`
//! every cell of each destination row is written: pasted cells get the input
//! value and cells outside the bin slice become zero. With `accumulate = true`,
//! pasted cells add the input value to the destination and cells outside the
//! slice are left untouched. The stage is stateless and keeps no scratch.
//!
//! # Buffer contract
//!
//! For `r` rows, both slices need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage, must not alias, and their
//! row counts must match:
//!
//! | buffer | shape                     | bytes                  |
//! |--------|---------------------------|------------------------|
//! | input  | `[r, input_width, 1]`     | `r * input_width * 8`  |
//! | output | `[r, output_width, 1]`    | `r * output_width * 8` |

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;
use wgpu::util::DeviceExt;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// A spectrum slice paste/accumulate stage.
#[derive(Debug)]
pub struct SpectrumPaste {
    input_width: u64,
    output_width: u64,
    accumulate: bool,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl SpectrumPaste {
    /// Build a paste stage placing `input_width` bins at `dest_start_bin` in a
    /// destination spectrum of `output_width` bins.
    pub fn new(
        device: &wgpu::Device,
        input_width: usize,
        output_width: usize,
        dest_start_bin: usize,
        accumulate: bool,
    ) -> Result<Self> {
        let input_width_u32 = u32::try_from(input_width).map_err(|_| Error::InvalidParameter {
            name: "input_width",
            reason: "must fit in 32 bits",
        })?;
        let output_width_u32 =
            u32::try_from(output_width).map_err(|_| Error::InvalidParameter {
                name: "output_width",
                reason: "must fit in 32 bits",
            })?;
        let dest_u32 = u32::try_from(dest_start_bin).map_err(|_| Error::InvalidParameter {
            name: "dest_start_bin",
            reason: "must fit in 32 bits",
        })?;
        if input_width_u32 == 0 {
            return Err(Error::InvalidParameter {
                name: "input_width",
                reason: "must be at least one",
            });
        }
        if output_width_u32 == 0 {
            return Err(Error::InvalidParameter {
                name: "output_width",
                reason: "must be at least one",
            });
        }
        let end = dest_u32
            .checked_add(input_width_u32)
            .ok_or(Error::AddressOverflow {
                what: "destination bin range",
            })?;
        if end > output_width_u32 {
            return Err(Error::InvalidParameter {
                name: "dest_start_bin",
                reason: "input_width must fit within output_width",
            });
        }
        let limits = shared::kernel_limits(device)?;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "spectrum paste bind group layout",
            &[read, write, read],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "spectrum paste pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &paste_shader(input_width_u32, output_width_u32, dest_u32, accumulate),
            "spectrum paste",
        );
        Ok(Self {
            input_width: u64::from(input_width_u32),
            output_width: u64::from(output_width_u32),
            accumulate,
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Record a paste into `encoder`.
    ///
    /// `input` is shaped `[rows, input_width, 1]` and `output` is shaped
    /// `[output_rows, output_width, 1]` with
    /// `output_rows >= dest_row_start + rows`. Their backing buffers need
    /// [`STORAGE`](wgpu::BufferUsages::STORAGE) usage and must not alias.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        dest_row_start: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let output_shape = output.shape();
        if input_shape[1] != self.input_width || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, input_width, 1]",
                actual: input_shape,
            });
        }
        let rows = input_shape[0];
        let dest_row_start_u64 =
            u64::try_from(dest_row_start).map_err(|_| Error::AddressOverflow {
                what: "destination row offset",
            })?;
        let destination_end =
            dest_row_start_u64
                .checked_add(rows)
                .ok_or(Error::AddressOverflow {
                    what: "destination row range",
                })?;
        if output_shape[1] != self.output_width
            || output_shape[2] != 1
            || output_shape[0] < destination_end
        {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[>= dest_row_start + rows, output_width, 1]",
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
        let input_bytes = rows
            .checked_mul(self.input_width)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let output_bytes = rows
            .checked_mul(self.output_width)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;
        self.bind.check("input", &input, input_bytes)?;
        self.bind.check("output", &output, output_bytes)?;
        if !self.accumulate
            && !output
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(Error::MissingBufferUsage {
                name: "output",
                required: wgpu::BufferUsages::STORAGE,
                actual: output.buffer().usage(),
            });
        }

        let dest_row_u32 = u32::try_from(dest_row_start).map_err(|_| Error::InvalidParameter {
            name: "dest_row_start",
            reason: "must fit in 32 bits",
        })?;
        let total_cells = rows
            .checked_mul(self.output_width)
            .ok_or(Error::AddressOverflow {
                what: "output element count",
            })?;
        if total_cells > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "output element count",
            });
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spectrum paste params"),
            contents: bytemuck::bytes_of(&dest_row_u32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let workgroups = total_cells.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "spectrum paste",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
                params.as_entire_binding(),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spectrum paste"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }
}

fn paste_shader(input_width: u32, output_width: u32, dest_start: u32, accumulate: bool) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input_spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_spectrum: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

const INPUT_WIDTH: u32 = {input_width}u;
const OUTPUT_WIDTH: u32 = {output_width}u;
const DEST_START: u32 = {dest_start}u;
const ACCUMULATE: bool = {accumulate};

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let input_cells = arrayLength(&input_spectrum);
    let row = index / OUTPUT_WIDTH;
    let column = index % OUTPUT_WIDTH;
    if (row * INPUT_WIDTH >= input_cells) {{
        return;
    }}
    let dest_row = row + params[0];
    let dest_index = dest_row * OUTPUT_WIDTH + column;
    if (dest_index >= arrayLength(&output_spectrum)) {{
        return;
    }}
    if (column >= DEST_START && column < DEST_START + INPUT_WIDTH) {{
        let value = input_spectrum[row * INPUT_WIDTH + (column - DEST_START)];
        if (ACCUMULATE) {{
            output_spectrum[dest_index] = output_spectrum[dest_index] + value;
        }} else {{
            output_spectrum[dest_index] = value;
        }}
    }} else if (!ACCUMULATE) {{
        output_spectrum[dest_index] = vec2<f32>(0.0, 0.0);
    }}
}}
"#,
        input_width = input_width,
        output_width = output_width,
        dest_start = dest_start,
        accumulate = accumulate,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn generated_shader_validates() {
        for (input, output, dest, accumulate) in [
            (100usize, 512usize, 200usize, false),
            (17, 64, 40, true),
            (8, 8, 0, false),
        ] {
            crate::stages::shared::validate_wgsl(&super::paste_shader(
                input as u32,
                output as u32,
                dest as u32,
                accumulate,
            ));
        }
    }
}
