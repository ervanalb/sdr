//! GPU-to-GPU byte copy stage.
//!
//! [`ByteCopy`] copies a byte range between two storage buffers. The source
//! and destination ranges are described by byte-typed [`TypedBufferSlice`]s:
//! the slice offsets select the starting byte and the shape product is the
//! number of bytes to copy. Unlike [`wgpu::CommandEncoder::copy_buffer_to_buffer`],
//! which requires four-byte-aligned offsets and lengths, this stage supports
//! arbitrary byte offsets such as the two-byte alignment of complex `i8`
//! sample ranges. Destination bytes that share a 32-bit word with the copied
//! range are preserved.
//!
//! When the ranges and offsets are four-byte aligned and the backing buffers
//! carry the copy usages, the stage records a direct
//! [`wgpu::CommandEncoder::copy_buffer_to_buffer`] instead of a compute
//! dispatch. Otherwise a single compute kernel copies the bytes through 32-bit
//! words.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{ByteCopy, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, src: wgpu::Buffer, dst: wgpu::Buffer) -> sdr::Result<()> {
//! let mut copy = ByteCopy::new(device)?;
//! let mut encoder = device.create_command_encoder(&Default::default());
//! // Copy 16 bytes from byte offset 2 of `src` to byte offset 3 of `dst`.
//! copy.encode(
//!     device,
//!     TypedBufferSlice::new(src.slice(2..18), [16, 1, 1])?,
//!     TypedBufferSlice::new(dst.slice(3..19), [16, 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! Both slices are bound from the start of their backing buffers; the shader
//! uses the slices' byte offsets as the source and destination positions, so
//! the backing buffers must cover each range rounded up to a four-byte
//! boundary. The kernel copies bytes a 32-bit word at a time, reading source
//! bytes with the proper shift and read-modify-writing destination edge words
//! so bytes outside the destination range keep their values. The stage is
//! stateless and keeps no scratch memory.
//!
//! # Buffer contract
//!
//! For a copy of `n` bytes, both slices need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage on their backing buffers:
//!
//! | buffer | shape       | bytes |
//! |--------|-------------|-------|
//! | input  | `[n, 1, 1]` | `n`   |
//! | output | `[n, 1, 1]` | `n`   |
//!
//! The input and output backing buffers must be distinct and large enough to
//! cover each range rounded up to a multiple of four bytes. Byte offsets and
//! lengths must fit in 32 bits. The stage binds the backing buffers from offset
//! zero, so each bound buffer must fit within the device's maximum
//! storage-buffer binding size. When both offsets and the length are multiples
//! of four and the input has `COPY_SRC` and the output has `COPY_DST`, the
//! stage records a direct buffer copy instead of a dispatch.

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, WORKGROUP_SIZE};

/// A byte-granular GPU-to-GPU copy stage.
///
/// See the [module documentation](self) for the operation, an example, and the
/// buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct ByteCopy {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl ByteCopy {
    /// Build a byte copy stage.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "byte copy bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
            ],
        );
        let pipeline_layout =
            shared::create_pipeline_layout(device, "byte copy pipeline layout", &bind_group_layout);
        let pipeline =
            shared::create_pipeline(device, &pipeline_layout, &copy_shader(), "byte copy");
        Ok(Self {
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Record copying the byte range described by `input` into the byte range
    /// described by `output`.
    ///
    /// `input` and `output` are byte-typed slices with the same shape; the
    /// shape product is the number of bytes to copy and each slice's offset is
    /// the starting byte in its backing buffer. The backing buffers must have
    /// [`wgpu::BufferUsages::STORAGE`] usage and must cover each range rounded
    /// up to four bytes. The ranges must not overlap in the same buffer.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this stage was constructed with; it is
    /// used only to create the per-call bind group and, when the compute path
    /// is needed, a small parameter buffer.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, u8>,
        output: TypedBufferSlice<'_, u8>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let output_shape = output.shape();
        if output_shape != input_shape {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[same as input]",
                actual: output_shape,
            });
        }
        let bytes = input_shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .and_then(|elements| elements.checked_mul(<u8 as TypedElement>::BYTE_SIZE))
            .ok_or(Error::AddressOverflow {
                what: "copy byte count",
            })?;
        if bytes == 0 {
            return Ok(());
        }
        if bytes > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "copy byte count",
            });
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }
        let input_offset = input.offset();
        let output_offset = output.offset();
        let input_end = input_offset
            .checked_add(bytes)
            .ok_or(Error::AddressOverflow {
                what: "copy input range",
            })?;
        let output_end = output_offset
            .checked_add(bytes)
            .ok_or(Error::AddressOverflow {
                what: "copy output range",
            })?;
        if input_end > u64::from(u32::MAX) || output_end > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "copy byte offset",
            });
        }
        if input_offset > input.buffer().size() || input_end > input.buffer().size() {
            return Err(Error::BufferSliceTooSmall {
                name: "input",
                required: input_end,
                actual: input.buffer().size(),
            });
        }
        if output_offset > output.buffer().size() || output_end > output.buffer().size() {
            return Err(Error::BufferSliceTooSmall {
                name: "output",
                required: output_end,
                actual: output.buffer().size(),
            });
        }

        let input_padded_end = input_end.next_multiple_of(4);
        let output_padded_end = output_end.next_multiple_of(4);
        if input_padded_end > input.buffer().size() {
            return Err(Error::BufferSliceTooSmall {
                name: "input",
                required: input_padded_end,
                actual: input.buffer().size(),
            });
        }
        if output_padded_end > output.buffer().size() {
            return Err(Error::BufferSliceTooSmall {
                name: "output",
                required: output_padded_end,
                actual: output.buffer().size(),
            });
        }
        let input_slice = input.buffer().slice(0..input_padded_end);
        let output_slice = output.buffer().slice(0..output_padded_end);
        self.bind.check("input", &input_slice, input_padded_end)?;
        self.bind
            .check("output", &output_slice, output_padded_end)?;

        let aligned = input_offset.is_multiple_of(4)
            && output_offset.is_multiple_of(4)
            && bytes.is_multiple_of(4);
        let direct = aligned
            && input
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_SRC)
            && output
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST);
        if direct {
            encoder.copy_buffer_to_buffer(
                input.buffer(),
                input_offset,
                output.buffer(),
                output_offset,
                bytes,
            );
            return Ok(());
        }

        let first_word = output_offset / 4;
        let last_word_exclusive = output_end.div_ceil(4);
        let word_count = last_word_exclusive - first_word;
        if word_count > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "copy word count",
            });
        }
        let params = create_params_buffer(
            device,
            &[
                output_offset as u32,
                bytes as u32,
                input_offset as u32,
                word_count as u32,
            ],
        );
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "byte copy bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input_slice, input_padded_end)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output_slice, output_padded_end)),
                params.as_entire_binding(),
            ],
        );

        let workgroups = word_count.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "copy word count",
            });
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("byte copy"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        Ok(())
    }
}

fn create_params_buffer(device: &wgpu::Device, words: &[u32; 4]) -> wgpu::Buffer {
    let mut bytes = [0u8; 16];
    for (index, word) in words.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("byte copy params"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("byte copy params buffer is mapped")
        .copy_from_slice(&bytes);
    buffer.unmap();
    buffer
}

/// WGSL for the byte copy kernel.
fn copy_shader() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let word_index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let word_count = params[3];
    if (word_index >= word_count) {{
        return;
    }}
    let dst_byte_start = params[0];
    let copy_bytes = params[1];
    let src_byte_start = params[2];
    let first_word = dst_byte_start / 4u;
    let abs_word = first_word + word_index;
    let dst_byte_end = dst_byte_start + copy_bytes;
    let old = dst[abs_word];
    var result: u32 = 0u;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {{
        let dest_byte = abs_word * 4u + p;
        var byte_value = (old >> (p * 8u)) & 0xffu;
        if (dest_byte >= dst_byte_start && dest_byte < dst_byte_end) {{
            let src_byte = src_byte_start + (dest_byte - dst_byte_start);
            let src_word = src[src_byte >> 2u];
            let shift = (src_byte & 3u) * 8u;
            byte_value = (src_word >> shift) & 0xffu;
        }}
        result = result | (byte_value << (p * 8u));
    }}
    dst[abs_word] = result;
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
        crate::stages::shared::validate_wgsl(&copy_shader());
    }
}
