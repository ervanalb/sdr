//! Row quantile processor.
//!
//! [`RowQuantiles`] reduces each row of real `f32` power values to two
//! adaptive display levels: the low and high quantiles of the row's power,
//! expressed in dB. It is intended for spectrogram contrast control, where a
//! fixed display range is either too dark or too bright as the signal changes.
//!
//! Each workgroup handles one row. It builds a 64-bin histogram of the row's
//! dB values over a fixed `[db_floor, db_ceiling]` range in workgroup shared
//! memory, performs an inclusive scan of the histogram, and reports the bin
//! centers at the requested quantiles. The result is a pair of `f32` dB
//! values per row. Quantization is one bin wide
//! (`(db_ceiling - db_floor) / 64`).
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{RowQuantiles, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, rows: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // Report the 10th and 99.9th percentiles over [-140, 0] dB.
//! let mut quantiles = RowQuantiles::new(device, 0.1, 0.999, -140.0, 0.0)?;
//! let row_count = 8u64;
//! let width = 1024u64;
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("row quantiles"),
//!     size: row_count * 2 * 4,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! quantiles.encode(
//!     device,
//!     TypedBufferSlice::new(rows.slice(..), [row_count, width, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [row_count, 2, 1])?,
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
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage.
//!
//! | buffer | shape       | bytes       |
//! |--------|-------------|-------------|
//! | input  | `[rows, width, 1]` | `rows * width * 4` |
//! | output | `[rows, 2, 1]`     | `rows * 2 * 4`     |
//!
//! Output element `0` of each row is the low quantile in dB; element `1` is
//! the high quantile. The input is never modified. The processor is stateless.

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, WORKGROUP_SIZE};

/// Bytes per `f32` element.
const F32_BYTES: u64 = 4;

/// Histogram bins, equal to the workgroup size so each invocation owns a bin.
const BINS: u32 = WORKGROUP_SIZE;

/// A per-row adaptive low/high dB level estimator.
///
/// See the [module documentation](self) for the algorithm, an example, and the
/// buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug, Clone)]
pub struct RowQuantiles {
    low_quantile: f32,
    high_quantile: f32,
    db_floor: f32,
    db_ceiling: f32,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
}

impl RowQuantiles {
    /// Build a quantile estimator.
    ///
    /// `low_quantile` and `high_quantile` are fractions in `0..=1` with
    /// `low_quantile < high_quantile`. `db_floor` and `db_ceiling` define the
    /// histogram range in dB and must be finite with `db_floor < db_ceiling`.
    pub fn new(
        device: &wgpu::Device,
        low_quantile: f32,
        high_quantile: f32,
        db_floor: f32,
        db_ceiling: f32,
    ) -> Result<Self> {
        if !low_quantile.is_finite() || !(0.0..=1.0).contains(&low_quantile) {
            return Err(Error::InvalidParameter {
                name: "low_quantile",
                reason: "must be finite and in 0..=1",
            });
        }
        if !high_quantile.is_finite() || !(0.0..=1.0).contains(&high_quantile) {
            return Err(Error::InvalidParameter {
                name: "high_quantile",
                reason: "must be finite and in 0..=1",
            });
        }
        if low_quantile >= high_quantile {
            return Err(Error::InvalidParameter {
                name: "high_quantile",
                reason: "must be greater than low_quantile",
            });
        }
        if !db_floor.is_finite() || !db_ceiling.is_finite() || db_floor >= db_ceiling {
            return Err(Error::InvalidParameter {
                name: "db range",
                reason: "must be finite with db_floor < db_ceiling",
            });
        }

        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr row quantiles bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr row quantiles pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &quantile_shader(low_quantile, high_quantile, db_floor, db_ceiling),
            "wgpu-sdr row quantiles",
        );

        Ok(Self {
            low_quantile,
            high_quantile,
            db_floor,
            db_ceiling,
            bind_group_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// The configured low quantile fraction.
    pub fn low_quantile(&self) -> f32 {
        self.low_quantile
    }

    /// The configured high quantile fraction.
    pub fn high_quantile(&self) -> f32 {
        self.high_quantile
    }

    /// The configured low end of the histogram range, in dB.
    pub fn db_floor(&self) -> f32 {
        self.db_floor
    }

    /// The configured high end of the histogram range, in dB.
    pub fn db_ceiling(&self) -> f32 {
        self.db_ceiling
    }

    /// Bytes produced for `rows` rows.
    pub fn output_size(&self, rows: u64) -> u64 {
        rows.saturating_mul(2).saturating_mul(F32_BYTES)
    }

    /// Record the quantile reduction into `encoder`.
    ///
    /// `input` is a typed slice of `f32` linear power shaped
    /// `[rows, width, 1]`; `output` is a typed slice of `f32` shaped
    /// `[rows, 2, 1]`. Both backing buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`], and the slices must not alias.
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
        let rows = input_shape[0];
        let width = input_shape[1];
        if input_shape[2] != 1 || width == 0 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, width >= 1, 1]",
                actual: input_shape,
            });
        }
        if output.shape() != [rows, 2, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[rows, 2, 1]",
                actual: output.shape(),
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
        let output_bytes = rows
            .checked_mul(2)
            .and_then(|count| count.checked_mul(F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let (x, y) = shared::split_dispatch(rows, self.max_workgroups)?;

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "wgpu-sdr row quantiles bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgpu-sdr row quantiles"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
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

/// WGSL for the per-row quantile histogram.
///
/// One workgroup handles one row. The workgroup size is exactly [`BINS`], so
/// every invocation owns one histogram bin during initialization and during
/// the inclusive scan.
fn quantile_shader(
    low_quantile: f32,
    high_quantile: f32,
    db_floor: f32,
    db_ceiling: f32,
) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

const BINS: u32 = {bins}u;
const WG: u32 = {workgroup_size}u;
const LOW_Q: f32 = {low_q:?};
const HIGH_Q: f32 = {high_q:?};
const DB_FLOOR: f32 = {db_floor:?};
const DB_CEIL: f32 = {db_ceiling:?};
const DB_SPAN: f32 = {db_span:?};
const BIN_WIDTH: f32 = {bin_width:?};
const LOG10E: f32 = 0.4342944819032518;

var<workgroup> histogram: array<atomic<u32>, {bins}u>;
var<workgroup> scan: array<u32, {bins}u>;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {{
    let rows = arrayLength(&output) / 2u;
    let row = workgroup.y * groups.x + workgroup.x;
    let is_current = row < rows;
    // Out-of-range workgroups still run the barriers on the last row; they
    // simply do not write a result.
    let safe_row = select(rows - 1u, row, is_current);
    let width = arrayLength(&input) / rows;

    atomicStore(&histogram[local_index], 0u);
    workgroupBarrier();

    var column = local_index;
    while (column < width) {{
        let power = max(input[safe_row * width + column], 1e-30);
        let db = 10.0 * log(power) * LOG10E;
        let normalized = clamp((db - DB_FLOOR) / DB_SPAN, 0.0, 0.99999994);
        let bin = u32(normalized * f32(BINS));
        atomicAdd(&histogram[bin], 1u);
        column = column + WG;
    }}
    workgroupBarrier();

    scan[local_index] = atomicLoad(&histogram[local_index]);
    workgroupBarrier();

    // Inclusive scan over the histogram.
    var offset = 1u;
    loop {{
        if (offset >= BINS) {{
            break;
        }}
        var carried = 0u;
        if (local_index >= offset) {{
            carried = scan[local_index - offset];
        }}
        workgroupBarrier();
        if (local_index >= offset) {{
            scan[local_index] = scan[local_index] + carried;
        }}
        workgroupBarrier();
        offset = offset * 2u;
    }}

    if (is_current && local_index == 0u) {{
        let total = scan[BINS - 1u];
        if (total == 0u) {{
            output[row * 2u] = DB_FLOOR;
            output[row * 2u + 1u] = DB_CEIL;
            return;
        }}
        let low_target = u32(max(ceil(LOW_Q * f32(total)), 1.0));
        let high_target = u32(max(ceil(HIGH_Q * f32(total)), 1.0));
        var low_bin = BINS - 1u;
        var high_bin = BINS - 1u;
        var found_low = false;
        for (var bin = 0u; bin < BINS; bin = bin + 1u) {{
            let cumulative = scan[bin];
            if (!found_low && cumulative >= low_target) {{
                low_bin = bin;
                found_low = true;
            }}
            if (cumulative >= high_target) {{
                high_bin = bin;
                break;
            }}
        }}
        output[row * 2u] = DB_FLOOR + (f32(low_bin) + 0.5) * BIN_WIDTH;
        output[row * 2u + 1u] = DB_FLOOR + (f32(high_bin) + 0.5) * BIN_WIDTH;
    }}
}}
"#,
        bins = BINS,
        workgroup_size = WORKGROUP_SIZE,
        low_q = low_quantile,
        high_q = high_quantile,
        db_floor = db_floor,
        db_ceiling = db_ceiling,
        db_span = db_ceiling - db_floor,
        bin_width = (db_ceiling - db_floor) / BINS as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "row quantiles shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "row quantiles shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for (low, high, floor, ceiling) in [
            (0.1f32, 0.999f32, -140.0f32, 0.0f32),
            (0.0, 1.0, -120.0, 10.0),
            (0.25, 0.75, -200.0, -50.0),
        ] {
            validate(&quantile_shader(low, high, floor, ceiling));
        }
    }
}
