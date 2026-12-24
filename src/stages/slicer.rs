//! Streaming offset slicer stage.
//!
//! [`Slicer`] copies fixed-length slices out of a real `f32` stream. It takes
//! an array of signed offsets, where each offset is relative to the first
//! sample of the current input chunk, and emits one slice per offset:
//!
//! ```text
//! slice = data[offset + slice_start .. offset + slice_end]
//! ```
//!
//! Offsets outside the constructor's `offset_range` are ignored, and the
//! reserved value `i32::MIN` terminates the offset array (the peak detector
//! uses it to pad unused output slots).
//!
//! # Streaming
//!
//! Slices may reach before or after the current input chunk:
//!
//! - Positions below zero read retained history from previous calls. The
//!   stage retains enough history to cover `offset_range.start + slice_start`,
//!   and at least one full slice length so a deferred slice keeps all of its
//!   samples until it completes.
//! - Slices that end after the current chunk are queued with an offset
//!   relative to the next call's first sample and retried on later calls. A
//!   slice can span any number of calls.
//!
//! Offsets are processed in order through a persistent pending queue, so
//! slices complete and appear in request order. Completed slices are packed
//! into the output rows; if more slices complete than the output capacity,
//! the extras are discarded and the `count` output reports the number written.
//! [`Slicer::reset_state`] clears the history and pending queue.
//!
//! `slice_start < slice_end` is required, and `offset_range` must be non-empty
//! and keep both `offset_range.start + slice_start` and
//! `(offset_range.end - 1) + slice_end` within signed 32-bit range.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{Slicer, TypedBufferSlice};
//!
//! # async fn run(
//! #     device: &wgpu::Device,
//! #     queue: &wgpu::Queue,
//! #     data: wgpu::Buffer,
//! #     offsets: wgpu::Buffer,
//! # ) -> sdr::Result<()> {
//! let mut slicer = Slicer::new(device, -8..64, 0..16)?;
//! let samples = data.size() / 4;
//! let offset_count = offsets.size() / 4;
//! let capacity = 4u64;
//! let slice_len = slicer.slice_len();
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("slices"),
//!     size: slicer.output_size(capacity),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let count = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("slice count"),
//!     size: 4,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! slicer.encode(
//!     device,
//!     TypedBufferSlice::new(data.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(offsets.slice(..), [offset_count, 1, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [capacity, slice_len, 1])?,
//!     TypedBufferSlice::new(count.slice(..), [1, 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Buffer contract
//!
//! | buffer   | type  | shape                      | bytes                   |
//! |----------|-------|----------------------------|-------------------------|
//! | `data`   | `f32` | any                        | `n * 4`                 |
//! | `offsets`| `i32` | `[offset_count, 1, 1]`     | `offset_count * 4`      |
//! | `output` | `f32` | `[capacity, slice_len, 1]` | `capacity * slice_len * 4` |
//! | `count`  | `u32` | `[1, 1, 1]`                | `4`                     |
//!
//! All buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage. Input,
//! offsets, output, and count must not alias. The stage owns its history and
//! pending-offset buffers.

use std::ops::Range;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, F32_BYTES, WORKGROUP_SIZE};

/// Minimum number of pending slices the stage can retain across calls.
const INITIAL_PENDING_CAPACITY: usize = 64;

/// A streaming fixed-length offset slicer.
///
/// See the [module documentation](self) for the slicing rule, streaming
/// behavior, an example, and the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct Slicer {
    slice_len: u32,
    history_len: u32,

    /// Ping-pong history of the previous `history_len` samples.
    history: [wgpu::Buffer; 2],
    history_active: usize,
    /// Ping-pong pending-offset queues.
    pending: [wgpu::Buffer; 2],
    pending_active: usize,
    pending_capacity: usize,
    /// Number of valid entries in the active pending queue.
    pending_count: wgpu::Buffer,
    /// Destination used when the caller provides zero output capacity.
    dummy_output: wgpu::Buffer,
    /// Sentinel offset used when the caller provides an empty offset array.
    dummy_offsets: wgpu::Buffer,

    history_layout: wgpu::BindGroupLayout,
    slice_layout: wgpu::BindGroupLayout,
    history_pipeline: wgpu::ComputePipeline,
    slice_pipeline: wgpu::ComputePipeline,

    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl Slicer {
    /// Build a slicer for the offset and slice ranges.
    ///
    /// `offset_range` bounds accepted input offsets and determines the amount
    /// of retained history. `slice_range` is the range added to each offset.
    pub fn new(
        device: &wgpu::Device,
        offset_range: Range<i32>,
        slice_range: Range<i32>,
    ) -> Result<Self> {
        if offset_range.start >= offset_range.end {
            return Err(Error::InvalidParameter {
                name: "offset_range",
                reason: "must be non-empty",
            });
        }
        if slice_range.start >= slice_range.end {
            return Err(Error::InvalidParameter {
                name: "slice_range",
                reason: "must be non-empty",
            });
        }
        let slice_len_i64 = i64::from(slice_range.end) - i64::from(slice_range.start);
        let slice_len = u32::try_from(slice_len_i64).map_err(|_| Error::InvalidParameter {
            name: "slice_range",
            reason: "length must fit in 32 bits",
        })?;
        let lowest_start = i64::from(offset_range.start) + i64::from(slice_range.start);
        let highest_end = i64::from(offset_range.end - 1) + i64::from(slice_range.end);
        if lowest_start < i64::from(i32::MIN) || highest_end > i64::from(i32::MAX) {
            return Err(Error::InvalidParameter {
                name: "offset_range/slice_range",
                reason: "combined positions must fit in signed 32-bit range",
            });
        }

        let history_needed = (-lowest_start).max(0) as u64;
        let history_len = history_needed.max(u64::from(slice_len));
        if history_len > i32::MAX as u64 {
            return Err(Error::InvalidParameter {
                name: "history length",
                reason: "must fit in signed 32-bit range",
            });
        }
        let history_len_u32 = history_len as u32;

        let limits = shared::kernel_limits(device)?;
        let history_bytes = history_len * F32_BYTES;
        if history_bytes > limits.bind.max_binding_size {
            return Err(Error::BufferTooLarge {
                name: "history",
                size: history_bytes,
                maximum: limits.bind.max_binding_size,
            });
        }

        let history = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("slicer history {index}"),
                &vec![0u8; history_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let pending = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("slicer pending {index}"),
                &vec![0u8; INITIAL_PENDING_CAPACITY * 4],
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        });
        let pending_count = shared::storage_buffer(
            device,
            "slicer pending count",
            &vec![0u8; F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let dummy_output = shared::storage_buffer(
            device,
            "slicer dummy output",
            &vec![0u8; F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE,
        );
        let dummy_offsets = shared::storage_buffer(
            device,
            "slicer dummy offsets",
            &i32::MIN.to_le_bytes(),
            wgpu::BufferUsages::STORAGE,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let history_layout = shared::create_bind_group_layout(
            device,
            "slicer history bind group layout",
            &[read, read, write],
        );
        let slice_layout = shared::create_bind_group_layout(
            device,
            "slicer bind group layout",
            &[read, read, read, read, write, write, write, write],
        );
        let history_pipeline = shared::create_pipeline(
            device,
            &shared::create_pipeline_layout(
                device,
                "slicer history pipeline layout",
                &history_layout,
            ),
            &history_shader(history_len_u32),
            "slicer history",
        );
        let slice_pipeline = shared::create_pipeline(
            device,
            &shared::create_pipeline_layout(device, "slicer pipeline layout", &slice_layout),
            &slice_shader(
                offset_range.start,
                offset_range.end,
                slice_range.start,
                slice_range.end,
                history_len_u32,
            ),
            "slicer",
        );

        Ok(Self {
            slice_len,
            history_len: history_len_u32,
            history,
            history_active: 0,
            pending,
            pending_active: 0,
            pending_capacity: INITIAL_PENDING_CAPACITY,
            pending_count,
            dummy_output,
            dummy_offsets,
            history_layout,
            slice_layout,
            history_pipeline,
            slice_pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Length of each output slice in `f32` samples.
    pub fn slice_len(&self) -> u64 {
        u64::from(self.slice_len)
    }

    /// Bytes produced for `capacity` output slice rows.
    pub fn output_size(&self, capacity: u64) -> u64 {
        capacity
            .saturating_mul(u64::from(self.slice_len))
            .saturating_mul(F32_BYTES)
    }

    /// Clear retained history and discard all pending slices.
    ///
    /// Records the reset into `encoder`; nothing is submitted.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history[0], 0, None);
        encoder.clear_buffer(&self.history[1], 0, None);
        encoder.clear_buffer(&self.pending_count, 0, None);
        self.history_active = 0;
        self.pending_active = 0;
    }

    fn grow_pending(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        needed: usize,
    ) {
        let mut capacity = self.pending_capacity;
        while capacity < needed {
            capacity = capacity.saturating_mul(2);
        }
        let bytes = capacity as u64 * 4;
        let fresh = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("slicer pending"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let new_active = fresh();
        let new_next = fresh();
        encoder.copy_buffer_to_buffer(
            &self.pending[self.pending_active],
            0,
            &new_active,
            0,
            self.pending_capacity as u64 * 4,
        );
        self.pending[self.pending_active] = new_active;
        self.pending[1 - self.pending_active] = new_next;
        self.pending_capacity = capacity;
    }

    /// Record one slicing call into `encoder`.
    ///
    /// `data` holds real `f32` samples of any shape, processed in raveled
    /// order. `offsets` is shaped `[offset_count, 1, 1]` and may include the
    /// sentinel `i32::MIN` to end the list early. `output` is shaped
    /// `[capacity, slice_len, 1]` and receives completed slices packed from
    /// row zero. `count` is shaped `[1, 1, 1]` and receives the number of
    /// slices written.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        data: TypedBufferSlice<'_, f32>,
        offsets: TypedBufferSlice<'_, i32>,
        output: TypedBufferSlice<'_, f32>,
        count: TypedBufferSlice<'_, u32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let elements = data
            .shape()
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::AddressOverflow {
                what: "input element count",
            })?;
        if elements > i32::MAX as u64 {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }
        let offset_shape = offsets.shape();
        if offset_shape[1] != 1 || offset_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "offsets",
                expected: "[offset_count, 1, 1]",
                actual: offset_shape,
            });
        }
        let offset_count = offset_shape[0];
        if offset_count > u32::MAX as u64 {
            return Err(Error::AddressOverflow {
                what: "offset count",
            });
        }
        let output_shape = output.shape();
        if output_shape[1] != u64::from(self.slice_len) || output_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[capacity, slice_len, 1]",
                actual: output_shape,
            });
        }
        let capacity = output_shape[0];
        if count.shape() != [1, 1, 1] {
            return Err(Error::InvalidShape {
                name: "count",
                expected: "[1, 1, 1]",
                actual: count.shape(),
            });
        }
        if elements == 0 {
            return Ok(());
        }

        let input_bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let offset_bytes = offset_count.checked_mul(4).ok_or(Error::AddressOverflow {
            what: "offset array byte length",
        })?;
        let output_bytes = capacity
            .checked_mul(u64::from(self.slice_len))
            .and_then(|value| value.checked_mul(F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "slice output byte length",
            })?;
        let history_bytes = u64::from(self.history_len) * F32_BYTES;

        self.bind.check("data", &data, input_bytes)?;
        if offset_count > 0 {
            self.bind.check("offsets", &offsets, offset_bytes)?;
        }
        if capacity > 0 {
            self.bind.check("output", &output, output_bytes)?;
        }
        self.bind.check("count", &count, 4)?;

        // Keep the pending queue comfortably larger than one call's offsets.
        if offset_count as usize > self.pending_capacity / 2 {
            let target = (offset_count as usize)
                .saturating_mul(2)
                .max(self.pending_capacity.saturating_mul(2));
            self.grow_pending(device, encoder, target);
        }

        // Pass 0: retain the tail of history + current chunk for the next call.
        let workgroups = self.history_len.div_ceil(WORKGROUP_SIZE).max(1);
        let (x, y) = shared::split_dispatch(u64::from(workgroups), self.max_workgroups)?;
        let history_group = shared::create_bind_group(
            device,
            &self.history_layout,
            "slicer history",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&data, input_bytes)),
                self.history[self.history_active].as_entire_binding(),
                self.history[1 - self.history_active].as_entire_binding(),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("slicer history"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.history_pipeline);
            pass.set_bind_group(0, &history_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }

        // Pass 1: emit completed slices and queue deferred ones.
        let output_binding = if capacity > 0 {
            shared::bind_slice(&output, output_bytes)
        } else {
            wgpu::BufferBinding {
                buffer: &self.dummy_output,
                offset: 0,
                size: std::num::NonZeroU64::new(4),
            }
        };
        let offset_binding = if offset_count > 0 {
            shared::bind_slice(&offsets, offset_bytes)
        } else {
            wgpu::BufferBinding {
                buffer: &self.dummy_offsets,
                offset: 0,
                size: std::num::NonZeroU64::new(4),
            }
        };
        let slice_group = shared::create_bind_group(
            device,
            &self.slice_layout,
            "slicer",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&data, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(
                    &self.history[self.history_active].slice(0..history_bytes),
                    history_bytes,
                )),
                wgpu::BindingResource::Buffer(offset_binding),
                wgpu::BindingResource::Buffer(shared::bind_slice(
                    &self.pending[self.pending_active].slice(0..self.pending_capacity as u64 * 4),
                    self.pending_capacity as u64 * 4,
                )),
                wgpu::BindingResource::Buffer(shared::bind_slice(
                    &self.pending[1 - self.pending_active]
                        .slice(0..self.pending_capacity as u64 * 4),
                    self.pending_capacity as u64 * 4,
                )),
                self.pending_count.as_entire_binding(),
                wgpu::BindingResource::Buffer(output_binding),
                wgpu::BindingResource::Buffer(shared::bind_slice(&count, 4)),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("slicer"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.slice_pipeline);
            pass.set_bind_group(0, &slice_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        self.history_active = 1 - self.history_active;
        self.pending_active = 1 - self.pending_active;
        Ok(())
    }
}

fn history_shader(history: u32) -> String {
    format!(
        r#"
const HISTORY: u32 = {history}u;

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> history_previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> history_next: array<f32>;

fn combined(position: u32) -> f32 {{
    if (position < HISTORY) {{
        return history_previous[position];
    }}
    return input[position - HISTORY];
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let i = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    if (i >= HISTORY) {{ return; }}
    let n = arrayLength(&input);
    history_next[i] = combined(n + i);
}}
"#,
        history = history,
        workgroup_size = WORKGROUP_SIZE,
    )
}

fn slice_shader(
    offset_start: i32,
    offset_end: i32,
    slice_start: i32,
    slice_end: i32,
    history: u32,
) -> String {
    let slice_len = slice_end - slice_start;
    format!(
        r#"
const OFFSET_START: i32 = {offset_start}i;
const OFFSET_END: i32 = {offset_end}i;
const SLICE_START: i32 = {slice_start}i;
const SLICE_END: i32 = {slice_end}i;
const SLICE_LEN: u32 = {slice_len}u;
const HISTORY: u32 = {history}u;
const SENTINEL: i32 = -2147483647i - 1i;

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> history: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<i32>;
@group(0) @binding(3) var<storage, read> pending_previous: array<i32>;
@group(0) @binding(4) var<storage, read_write> pending_next: array<i32>;
@group(0) @binding(5) var<storage, read_write> pending_count: array<u32>;
@group(0) @binding(6) var<storage, read_write> output: array<f32>;
@group(0) @binding(7) var<storage, read_write> count: array<u32>;

fn sample(position: i32) -> f32 {{
    if (position < 0) {{
        return history[u32(i32(HISTORY) + position)];
    }}
    return input[u32(position)];
}}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let n = arrayLength(&input);
    let output_capacity = arrayLength(&output) / SLICE_LEN;
    let pending_capacity = arrayLength(&pending_next);

    var written = 0u;
    var next_pending_count = 0u;

    let previous_pending = pending_count[0];
    var index = 0u;
    loop {{
        if (index >= previous_pending) {{ break; }}
        let offset = pending_previous[index];
        index = index + 1u;

        let end = offset + SLICE_END;
        if (end <= i32(n)) {{
            if (written < output_capacity) {{
                let start = offset + SLICE_START;
                var k = 0u;
                loop {{
                    if (k >= SLICE_LEN) {{ break; }}
                    output[written * SLICE_LEN + k] = sample(start + i32(k));
                    k = k + 1u;
                }}
                written = written + 1u;
            }}
        }} else if (next_pending_count < pending_capacity) {{
            pending_next[next_pending_count] = offset - i32(n);
            next_pending_count = next_pending_count + 1u;
        }}
    }}

    let offset_count = arrayLength(&offsets);
    index = 0u;
    loop {{
        if (index >= offset_count) {{ break; }}
        let offset = offsets[index];
        index = index + 1u;
        if (offset == SENTINEL) {{ break; }}
        if (offset < OFFSET_START || offset >= OFFSET_END) {{ continue; }}

        let end = offset + SLICE_END;
        if (end <= i32(n)) {{
            if (written < output_capacity) {{
                let start = offset + SLICE_START;
                var k = 0u;
                loop {{
                    if (k >= SLICE_LEN) {{ break; }}
                    output[written * SLICE_LEN + k] = sample(start + i32(k));
                    k = k + 1u;
                }}
                written = written + 1u;
            }}
        }} else if (next_pending_count < pending_capacity) {{
            pending_next[next_pending_count] = offset - i32(n);
            next_pending_count = next_pending_count + 1u;
        }}
    }}

    pending_count[0] = next_pending_count;
    count[0] = written;
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        crate::stages::shared::validate_wgsl(&history_shader(1));
        crate::stages::shared::validate_wgsl(&history_shader(8));
        for (offset_range, slice_range, history) in [
            (-8..64, 0..16, 8u32),
            (-4..100, -3..3, 7),
            (i32::MIN / 2..i32::MAX / 2, 0..1, 1),
        ] {
            crate::stages::shared::validate_wgsl(&slice_shader(
                offset_range.start,
                offset_range.end,
                slice_range.start,
                slice_range.end,
                history,
            ));
        }
    }
}
