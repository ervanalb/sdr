//! Complex-sample power peak processor.
//!
//! [`IqPowerPeak`] reports one dB power value per row: the `rank`-th largest
//! per-sample power among a fixed set of `set_size` complex samples. For
//! example, `set_size = 1024` with `rank = 2` reports the second-largest power,
//! a single-sample P99.9 estimate for receive-level metering.
//!
//! Complex `i8` input (two bytes per sample, interleaved) is divided by 128,
//! so it is normalized to `[-1, 1)`; complex `i16` input (four bytes per
//! sample, interleaved) is divided by a construction-time `full_scale`; and
//! complex `f32` input passes through unchanged. Sample power is
//! `|x|^2 = re^2 + im^2`; the selected power is converted to dB as
//! `10 * log10(max(power, 1e-30))`.
//!
//! `set_size` and `rank` are construction-time parameters baked into the
//! shader. `rank` is one-based (`1` is the largest value) and is limited to
//! small ranks (`1..=8`) so the top values fit in workgroup shared memory. One
//! workgroup handles one row: each invocation keeps its local top `rank`
//! values, then lane zero merges all lanes' candidates and writes the selected
//! value.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{IqPowerPeak, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // P99.9 estimate: second-largest power in each 1024-sample row.
//! let mut peak = IqPowerPeak::<f32>::new(device, 1024, 2)?;
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("power peak"),
//!     size: peak.output_size(1),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! peak.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [1, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [1, 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! Complex `i16` input uses a construction-time `full_scale`:
//!
//! ```rust,no_run
//! use wgpu_sdr::{IqPowerPeak, TypedBufferSlice};
//!
//! # fn run_i16(device: &wgpu::Device, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // Complex i16 input occupies four bytes per sample and is divided by
//! // `full_scale` before computing sample power.
//! let mut peak = IqPowerPeak::<i16>::new(device, 1024, 2, 32768.0)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("power peak"),
//!     size: peak.output_size(1),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! peak.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [1, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [1, 1, 1])?,
//!     &mut encoder,
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Buffer contract
//!
//! For `r` rows, `set_size` samples per row, and `sample_bytes` equal to `2`
//! for complex `i8` input, `4` for complex `i16` input, or `8` for complex
//! `f32` input, both slices need [`STORAGE`](wgpu::BufferUsages::STORAGE)
//! usage. `i8` input must contain an even total number of samples so the
//! binding is a whole number of 32-bit words.
//!
//! | buffer | shape                    | bytes                      |
//! |--------|--------------------------|----------------------------|
//! | input  | `[r, set_size, 1]`       | `r * set_size * sample_bytes` |
//! | output | `[r, 1, 1]`              | `r * 4`                    |
//!
//! The input is never modified. The processor is stateless.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, InputKind, WORKGROUP_SIZE};

/// Bytes per `f32` output element.
const F32_BYTES: u64 = 4;

/// Largest supported rank (`rank` is one-based: 1 is the largest value).
const MAX_RANK: usize = 8;

/// Value stored in empty top-list slots; all sample powers are non-negative.
const EMPTY_RANK_VALUE: f32 = -1.0;

/// A complex-sample k-th largest power processor.
///
/// `T` is the input scalar type: `f32`, `i8`, or `i16`. Input buffers hold
/// [`Complex<T>`] samples; output buffers hold one `f32` dB value per row. Use
/// `IqPowerPeak::<f32>::new`, `IqPowerPeak::<i8>::new`, or
/// `IqPowerPeak::<i16>::new` (which also takes a `full_scale` normalization
/// divisor).
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct IqPowerPeak<T> {
    set_size: u32,
    rank: u32,
    input: InputKind,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

impl<T> IqPowerPeak<T> {
    fn build(
        device: &wgpu::Device,
        set_size: usize,
        rank: usize,
        input: InputKind,
    ) -> Result<Self> {
        let set_size_u32 = u32::try_from(set_size).map_err(|_| Error::InvalidParameter {
            name: "set_size",
            reason: "must fit in 32 bits",
        })?;
        if set_size == 0 {
            return Err(Error::InvalidParameter {
                name: "set_size",
                reason: "must be at least one",
            });
        }
        if rank == 0 || rank > MAX_RANK {
            return Err(Error::InvalidParameter {
                name: "rank",
                reason: "must be in 1..=8",
            });
        }
        if rank > set_size {
            return Err(Error::InvalidParameter {
                name: "rank",
                reason: "must not exceed set_size",
            });
        }
        let rank_u32 = rank as u32;

        let limits = shared::kernel_limits(device)?;
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr iq power peak bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr iq power peak pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &peak_shader(set_size_u32, rank_u32, input),
            "wgpu-sdr iq power peak",
        );

        Ok(Self {
            set_size: set_size_u32,
            rank: rank_u32,
            input,
            bind_group_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
            _input: PhantomData,
        })
    }

    /// The configured number of samples per row.
    pub fn set_size(&self) -> usize {
        self.set_size as usize
    }

    /// The configured one-based rank (`1` is the largest, `2` the
    /// second-largest).
    pub fn rank(&self) -> usize {
        self.rank as usize
    }

    /// Bytes produced for `rows` rows.
    pub fn output_size(&self, rows: u64) -> u64 {
        rows.saturating_mul(F32_BYTES)
    }

    /// Record the peak reduction into `encoder`.
    ///
    /// `input` is a typed slice of complex samples shaped
    /// `[rows, set_size(), 1]`; `output` is a typed slice of `f32` shaped
    /// `[rows, 1, 1]` and receives the selected power in dB for each row. Both
    /// backing buffers must be created with [`wgpu::BufferUsages::STORAGE`],
    /// and the slices must not alias.
    ///
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum
    /// storage-buffer binding size. Nothing is submitted; the caller finishes
    /// and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        let input_shape = input.shape();
        let rows = input_shape[0];
        let width = input_shape[1];
        if input_shape[2] != 1 || width != u64::from(self.set_size) {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, set_size, 1]",
                actual: input_shape,
            });
        }
        if output.shape() != [rows, 1, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[rows, 1, 1]",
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
        let input_bytes =
            samples
                .checked_mul(self.input.sample_bytes)
                .ok_or(Error::AddressOverflow {
                    what: "input byte length",
                })?;
        if !input_bytes.is_multiple_of(4) {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, set_size, 1] with an even total sample count for i8 input",
                actual: input_shape,
            });
        }
        let output_bytes = rows.checked_mul(F32_BYTES).ok_or(Error::AddressOverflow {
            what: "output byte length",
        })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let (x, y) = shared::split_dispatch(rows, self.max_workgroups)?;

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "wgpu-sdr iq power peak bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgpu-sdr iq power peak"),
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

impl IqPowerPeak<f32> {
    /// Build a power peak processor for complex `f32` input.
    ///
    /// `set_size` is the number of samples per row and must be at least one.
    /// `rank` is one-based (`1` selects the largest power, `2` the
    /// second-largest) and must be in `1..=8`, no larger than `set_size`.
    pub fn new(device: &wgpu::Device, set_size: usize, rank: usize) -> Result<Self> {
        Self::build(device, set_size, rank, shared::F32_INPUT)
    }
}

impl IqPowerPeak<i8> {
    /// Build a power peak processor for complex `i8` input.
    ///
    /// Samples are divided by 128 and normalized to `[-1, 1)`. `set_size` is
    /// the number of samples per row and must be at least one. `rank` is
    /// one-based (`1` selects the largest power, `2` the second-largest) and
    /// must be in `1..=8`, no larger than `set_size`.
    pub fn new(device: &wgpu::Device, set_size: usize, rank: usize) -> Result<Self> {
        Self::build(device, set_size, rank, shared::I8_INPUT)
    }
}

impl IqPowerPeak<i16> {
    /// Build a power peak processor for complex `i16` input.
    ///
    /// Each sample component is converted to `f32` and divided by `full_scale`.
    /// `full_scale` must be finite and greater than zero. `set_size` is the
    /// number of samples per row and must be at least one. `rank` is one-based
    /// (`1` selects the largest power, `2` the second-largest) and must be in
    /// `1..=8`, no larger than `set_size`.
    pub fn new(
        device: &wgpu::Device,
        set_size: usize,
        rank: usize,
        full_scale: f32,
    ) -> Result<Self> {
        Self::build(device, set_size, rank, shared::i16_input(full_scale)?)
    }
}

/// WGSL for the per-row top-rank reduction.
fn peak_shader(set_size: u32, rank: u32, input: InputKind) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: {src_type};
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

const SET_SIZE: u32 = {set_size}u;
const RANK: u32 = {rank}u;
const WG: u32 = {workgroup_size}u;
const EMPTY_VALUE: f32 = {empty_value:?};
const LOG10E: f32 = 0.4342944819032518;
const POWER_FLOOR: f32 = 1e-30;

var<workgroup> partial: array<f32, {partial_len}u>;
{reader_wgsl}
@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {{
    let rows = arrayLength(&output);
    let row = workgroup.y * groups.x + workgroup.x;
    let is_current = row < rows;
    // Out-of-range workgroups still run the barriers on the last row; they
    // simply do not write a result.
    let safe_row = select(rows - 1u, row, is_current);

    var top: array<f32, RANK>;
    for (var i = 0u; i < RANK; i = i + 1u) {{
        top[i] = EMPTY_VALUE;
    }}
    var index = local_index;
    while (index < SET_SIZE) {{
        let sample = read_input_sample(safe_row * SET_SIZE + index);
        var value = sample.x * sample.x + sample.y * sample.y;
        for (var i = 0u; i < RANK; i = i + 1u) {{
            if (value > top[i]) {{
                let displaced = top[i];
                top[i] = value;
                value = displaced;
            }}
        }}
        index = index + WG;
    }}
    for (var i = 0u; i < RANK; i = i + 1u) {{
        partial[local_index * RANK + i] = top[i];
    }}
    workgroupBarrier();

    if (is_current && local_index == 0u) {{
        var best: array<f32, RANK>;
        for (var i = 0u; i < RANK; i = i + 1u) {{
            best[i] = EMPTY_VALUE;
        }}
        for (var candidate = 0u; candidate < WG * RANK; candidate = candidate + 1u) {{
            var value = partial[candidate];
            for (var i = 0u; i < RANK; i = i + 1u) {{
                if (value > best[i]) {{
                    let displaced = best[i];
                    best[i] = value;
                    value = displaced;
                }}
            }}
        }}
        let selected = max(best[RANK - 1u], POWER_FLOOR);
        output[row] = 10.0 * log(selected) * LOG10E;
    }}
}}
"#,
        src_type = input.src_wgsl_type,
        set_size = set_size,
        rank = rank,
        workgroup_size = WORKGROUP_SIZE,
        empty_value = EMPTY_RANK_VALUE,
        partial_len = WORKGROUP_SIZE * rank,
        reader_wgsl = input.reader_wgsl(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "iq power peak shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "iq power peak shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        let i16_input = shared::i16_input(2048.0).unwrap();
        for input in [shared::F32_INPUT, shared::I8_INPUT, i16_input] {
            for (set_size, rank) in [(1024u32, 2u32), (1024, 8), (1, 1), (7, 5)] {
                validate(&peak_shader(set_size, rank, input));
            }
        }
    }
}
