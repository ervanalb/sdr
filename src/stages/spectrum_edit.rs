//! Spectrum region edit stage.
//!
//! [`SpectrumRegionEdit`] copies a complex `f32` spectrum buffer from input to
//! output and replaces a selected time/frequency region with zeros or
//! deterministic pseudorandom noise. Rows are the time axis and columns are
//! FFT bins, matching the DC-centered spectra produced by [`super::Stft`] and
//! consumed by [`super::Istft`]. Cells outside the selected row range or bin
//! range are copied unchanged.
//!
//! The row and bin ranges, edit kind, noise amplitude, and seed are
//! construction-time parameters baked into the shader. Rows are numbered
//! consecutively from zero across `encode` calls: each call continues the row
//! cursor by its input row count, so a spectrum stream may be split into
//! batches while the selected row range still refers to the whole stream's
//! row numbering. [`SpectrumRegionEdit::reset_state`] restarts the cursor at
//! row zero.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, spectrum: wgpu::Buffer) -> sdr::Result<()> {
//! let fft_size = 1024usize;
//! let mut edit = SpectrumRegionEdit::new(
//!     device,
//!     SpectrumEditConfig {
//!         fft_size,
//!         row_start: 0,
//!         row_end: 8,
//!         first_bin: 0,
//!         last_bin: fft_size - 1,
//!         kind: SpectrumEditKind::Zero,
//!         noise_amplitude: 0.0,
//!         seed: 0,
//!     },
//! )?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("edited spectrum"),
//!     size: 8 * fft_size as u64 * 8,
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! edit.encode(
//!     device,
//!     TypedBufferSlice::new(spectrum.slice(..), [8, fft_size as u64, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [8, fft_size as u64, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! `row_start` and `row_end` select a half-open range of global rows, and
//! `first_bin..=last_bin` selects a closed range of bins within the FFT. A
//! cell is edited when its global row (the stage's row cursor plus the local
//! row in `input`) lies in the row range and its bin lies in the bin range.
//! Edited cells are set to zero or to independent uniform random complex
//! components in `[-noise_amplitude, noise_amplitude]`, derived by hashing the
//! seed, global row, and bin. The input is never modified and the stage keeps
//! no scratch memory.
//!
//! # Buffer contract
//!
//! For a spectrum with `r` rows and `fft_size` columns, both slices need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage:
//!
//! | buffer | shape                    | bytes                |
//! |--------|--------------------------|----------------------|
//! | input  | `[r, fft_size, 1]`       | `r * fft_size * 8`   |
//! | output | `[r, fft_size, 1]`       | `r * fft_size * 8`   |
//!
//! Input and output must be distinct buffers and their shapes must match. The
//! total global row index must fit in 32 bits. Slice byte offsets must be aligned to
//! the device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
//! and each used region must fit within the device's maximum storage-buffer
//! binding size.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// What an in-place spectrum region edit writes into the selected cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectrumEditKind {
    /// Replace the selected spectrum cells with zero.
    Zero,
    /// Replace the selected spectrum cells with deterministic pseudorandom
    /// noise.
    Noise,
}

/// Construction-time parameters for [`SpectrumRegionEdit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrumEditConfig {
    /// Number of bins per spectrum row.
    pub fft_size: usize,
    /// First global row (inclusive) selected for editing.
    pub row_start: u64,
    /// Global row after the last selected row (exclusive).
    pub row_end: u64,
    /// First bin (inclusive) selected for editing.
    pub first_bin: usize,
    /// Last bin (inclusive) selected for editing.
    pub last_bin: usize,
    /// Edit applied to selected cells.
    pub kind: SpectrumEditKind,
    /// Uniform component amplitude for [`SpectrumEditKind::Noise`]. Must be
    /// finite and non-negative when `kind` is `Noise`; ignored for `Zero`.
    pub noise_amplitude: f32,
    /// Seed mixed into the per-cell noise hash.
    pub seed: u32,
}

/// A spectrum region zero/noise edit stage.
///
/// See the [module documentation](self) for the operation, an example, and the
/// buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct SpectrumRegionEdit {
    fft_size: u64,
    next_row: u64,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl SpectrumRegionEdit {
    /// Build a spectrum region edit stage from `config`.
    ///
    /// `fft_size` must be at least one; `first_bin <= last_bin < fft_size`;
    /// `row_start <= row_end`; and the row bounds must fit in 32 bits. For
    /// noise edits, `noise_amplitude` must be finite and non-negative.
    pub fn new(device: &wgpu::Device, config: SpectrumEditConfig) -> Result<Self> {
        let fft_size = u32::try_from(config.fft_size).map_err(|_| Error::InvalidParameter {
            name: "fft_size",
            reason: "must fit in 32 bits",
        })?;
        if fft_size == 0 {
            return Err(Error::InvalidParameter {
                name: "fft_size",
                reason: "must be at least one",
            });
        }
        let first_bin = u32::try_from(config.first_bin).map_err(|_| Error::InvalidParameter {
            name: "first_bin",
            reason: "must fit in 32 bits",
        })?;
        let last_bin = u32::try_from(config.last_bin).map_err(|_| Error::InvalidParameter {
            name: "last_bin",
            reason: "must fit in 32 bits",
        })?;
        if first_bin > last_bin {
            return Err(Error::InvalidParameter {
                name: "first_bin",
                reason: "must not exceed last_bin",
            });
        }
        if config.last_bin >= config.fft_size {
            return Err(Error::InvalidParameter {
                name: "last_bin",
                reason: "must be less than fft_size",
            });
        }
        let row_start = u32::try_from(config.row_start).map_err(|_| Error::InvalidParameter {
            name: "row_start",
            reason: "must fit in 32 bits",
        })?;
        let row_end = u32::try_from(config.row_end).map_err(|_| Error::InvalidParameter {
            name: "row_end",
            reason: "must fit in 32 bits",
        })?;
        if row_start > row_end {
            return Err(Error::InvalidParameter {
                name: "row_start",
                reason: "must not exceed row_end",
            });
        }
        if config.kind == SpectrumEditKind::Noise
            && (!config.noise_amplitude.is_finite() || config.noise_amplitude < 0.0)
        {
            return Err(Error::InvalidParameter {
                name: "noise_amplitude",
                reason: "must be finite and non-negative",
            });
        }

        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "spectrum edit bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "spectrum edit pipeline layout",
            &bind_group_layout,
        );
        let source = edit_shader(fft_size, row_start, row_end, first_bin, last_bin, config);
        let pipeline =
            shared::create_pipeline(device, &pipeline_layout, &source, "spectrum region edit");

        Ok(Self {
            fft_size: u64::from(fft_size),
            next_row: 0,
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Reset the streaming row cursor to zero.
    ///
    /// The row cursor is CPU-side, so no GPU commands are recorded; the
    /// encoder argument matches the reset contract shared by streaming stages.
    pub fn reset_state(&mut self, _encoder: &mut wgpu::CommandEncoder) {
        self.next_row = 0;
    }

    /// Record the edit for `input` into `output` and advance the row cursor.
    ///
    /// `input` and `output` are typed slices of complex `f32` shaped
    /// `[rows, fft_size, 1]`. Rows are numbered consecutively from zero across
    /// calls; the selected row range in the configuration is compared against
    /// the current row cursor plus each cell's local row. Both backing buffers
    /// must have [`wgpu::BufferUsages::STORAGE`] usage, and the slices must not
    /// alias.
    ///
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum
    /// storage-buffer binding size. Nothing is submitted; the caller finishes
    /// and submits the encoder. The stage creates a small per-call parameter
    /// buffer for the current row cursor.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let rows = input_shape[0];
        if input_shape[1] != self.fft_size || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, fft_size, 1]",
                actual: input_shape,
            });
        }
        if output.shape() != input_shape {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[same as input]",
                actual: output.shape(),
            });
        }
        if rows == 0 {
            return Ok(());
        }
        let row_base = self.next_row;
        let last_row = row_base
            .checked_add(rows - 1)
            .ok_or(Error::AddressOverflow {
                what: "spectrum global row",
            })?;
        if last_row > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "spectrum global row",
            });
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }
        let cells = rows
            .checked_mul(self.fft_size)
            .ok_or(Error::AddressOverflow {
                what: "spectrum cell count",
            })?;
        if cells > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "spectrum cell count",
            });
        }
        let bytes = cells
            .checked_mul(COMPLEX_F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "spectrum byte length",
            })?;
        self.bind.check("input", &input, bytes)?;
        self.bind.check("output", &output, bytes)?;

        let params = create_params_buffer(device, row_base as u32);
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "spectrum edit bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, bytes)),
                params.as_entire_binding(),
            ],
        );

        let workgroups = cells.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "spectrum cell count",
            });
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("spectrum region edit"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        self.next_row = last_row + 1;
        Ok(())
    }
}

fn create_params_buffer(device: &wgpu::Device, row_base: u32) -> wgpu::Buffer {
    let mut bytes = [0u8; 16];
    bytes[..4].copy_from_slice(&row_base.to_le_bytes());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spectrum edit params"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("spectrum edit params buffer is mapped")
        .copy_from_slice(&bytes);
    buffer.unmap();
    buffer
}

/// WGSL for copying a spectrum and editing the configured region.
fn edit_shader(
    fft_size: u32,
    row_start: u32,
    row_end: u32,
    first_bin: u32,
    last_bin: u32,
    config: SpectrumEditConfig,
) -> String {
    let is_noise = config.kind == SpectrumEditKind::Noise;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

const FFT_SIZE: u32 = {fft_size};
const ROW_START: u32 = {row_start};
const ROW_END: u32 = {row_end};
const BIN_FIRST: u32 = {first_bin};
const BIN_LAST: u32 = {last_bin};
const IS_NOISE: bool = {is_noise};
const AMPLITUDE: f32 = {amplitude:?};
const SEED: u32 = {seed};

fn hash_u32(x: u32) -> u32 {{
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}}

fn unit_signed(x: u32) -> f32 {{
    return (f32(hash_u32(x) >> 8u) / 16777216.0) * 2.0 - 1.0;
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
    let row = index / FFT_SIZE;
    let bin = index % FFT_SIZE;
    let global_row = params[0] + row;
    let selected =
        global_row >= ROW_START
        && global_row < ROW_END
        && bin >= BIN_FIRST
        && bin <= BIN_LAST;
    if (!selected) {{
        output[index] = input[index];
        return;
    }}
    if (IS_NOISE) {{
        let key = SEED ^ (global_row * 0x9e3779b9u) ^ (bin * 0x85ebca77u);
        output[index] = vec2<f32>(
            unit_signed(key) * AMPLITUDE,
            unit_signed(key ^ 0x68e31da4u) * AMPLITUDE,
        );
    }} else {{
        output[index] = vec2<f32>(0.0, 0.0);
    }}
}}
"#,
        fft_size = fft_size,
        row_start = row_start,
        row_end = row_end,
        first_bin = first_bin,
        last_bin = last_bin,
        is_noise = if is_noise { "true" } else { "false" },
        amplitude = config.noise_amplitude,
        seed = config.seed,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        for (kind, amplitude) in [
            (SpectrumEditKind::Zero, 0.0f32),
            (SpectrumEditKind::Noise, 0.2),
            (SpectrumEditKind::Noise, 0.0),
        ] {
            for (fft_size, row_start, row_end, first_bin, last_bin) in [
                (4u32, 0u32, 0u32, 0u32, 0u32),
                (64, 0, 16, 1, 30),
                (1024, 5, 100_000, 0, 1023),
            ] {
                let config = SpectrumEditConfig {
                    fft_size: fft_size as usize,
                    row_start: u64::from(row_start),
                    row_end: u64::from(row_end),
                    first_bin: first_bin as usize,
                    last_bin: last_bin as usize,
                    kind,
                    noise_amplitude: amplitude,
                    seed: 12345,
                };
                crate::stages::shared::validate_wgsl(&edit_shader(
                    fft_size, row_start, row_end, first_bin, last_bin, config,
                ));
            }
        }
    }
}
