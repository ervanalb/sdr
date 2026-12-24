//! Complex receive DC blocking stage.
//!
//! [`DcBlocker<T>`] tracks a stream's complex DC offset with a first-order
//! leaky integrator and subtracts the tracked offset from every sample:
//!
//! ```text
//! alpha = 1 - exp(-1 / time_constant_samples)
//! dc[n] = dc[n-1] + alpha * (x[n] - dc[n-1])
//! y[n]  = x[n] - dc[n]
//! ```
//!
//! Every format is normalized to complex `f32` before tracking: `i8` samples
//! are divided by `128`, `i16` samples are divided by the construction-time
//! `full_scale`, and `f32` samples pass through unchanged. The real and
//! imaginary components of the DC estimate are therefore always tracked as a
//! complex `f32` in normalized `[-1, 1)` units, independent of the storage
//! format. The state is accumulated with compensated (Kahan) summation so
//! small per-sample updates remain accurate even at high sample rates.
//!
//! Complex `f32` samples use the leaky integrator directly with no dithering
//! or rounding. For integer formats, the blocked normalized sample is scaled
//! back to the format before output. Because the tracked DC estimate is
//! fractional in LSB units, each integer component receives 1 LSB
//! peak-to-peak uniform dithering in `[-0.5, 0.5)` LSB before rounding half
//! away from zero and clamping to the format's range. The dither has an RMS
//! level of `1 / sqrt(12)` LSB per component and keeps fractional subtraction
//! unbiased instead of locking quantization error to the signal. The dither
//! sequence is a deterministic hash of a per-stream sample counter, so runs
//! reproduce exactly and successive calls continue the sequence.
//!
//! # Example
//!
//! ```rust,no_run
//! use num_complex::Complex;
//! use sdr::{DcBlocker, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let samples = 4096u64;
//! // Time constant in samples; for example 0.05 s at 2.4 MSPS is 1.2e5.
//! let mut blocker = DcBlocker::<f32>::new(device, 1.2e5)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("dc blocked"),
//!     size: blocker.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! blocker.encode(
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
//! # Details
//!
//! `T` is the complex sample scalar type: `f32`, `i8`, or `i16`. Use
//! `DcBlocker::<f32>::new`, `DcBlocker::<i8>::new`, or
//! `DcBlocker::<i16>::new`; all take the leaky-integrator time constant in
//! samples, which must be finite and positive, and `i16` also takes the
//! normalization `full_scale`, which must be finite and positive. Input and
//! output may have any
//! equal three-dimensional shape; both are processed as raveled (row-major)
//! data, so the shape is only a length contract. The stage is stateful: the DC
//! estimate, compensation, and dither counter persist across
//! [`DcBlocker::encode`] calls, so a stream may be split into chunks.
//! [`DcBlocker::reset_state`] clears the offset and restarts the dither
//! sequence.
//!
//! Because each sample depends on the previous state, the raveled sequence is
//! processed in order by one invocation per call.
//!
//! # Buffer contract
//!
//! Both slices need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage and must
//! have the same shape. Input and output must not alias. `sample_bytes` is
//! `2` for complex `i8`, `4` for complex `i16`, and `8` for complex `f32`.
//!
//! | buffer | shape             | bytes                |
//! |--------|-------------------|----------------------|
//! | input  | any shape (n)     | `n * sample_bytes`   |
//! | output | same as input (n) | `n * sample_bytes`   |
//!
//! For `i8` stages, both backing buffers must cover `n * 2` bytes rounded up to
//! a multiple of four; when `n` is odd, the final sample's two padding bytes
//! are written as zero. Slice byte offsets must be aligned to the device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
//! and each used region must fit within the device's maximum storage-buffer
//! binding size.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared;

/// A complex receive DC blocking stage.
///
/// `T` is the complex sample scalar type: `f32`, `i8`, or `i16`. Use
/// `DcBlocker::<f32>::new`, `DcBlocker::<i8>::new`, or
/// `DcBlocker::<i16>::new`.
///
/// See the [module documentation](self) for the leaky integrator definition,
/// integer dithering, an example, and the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct DcBlocker<T> {
    kind: DcKind,
    /// Ping-pong state buffers. Element 0 holds `[dc.re, dc.im, comp.re,
    /// comp.im]`; element 1 holds the dither sample counter in `.x`.
    state: [wgpu::Buffer; 2],
    /// Index of the buffer holding the current state.
    active: usize,

    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    bind: shared::BindLimits,
    _format: PhantomData<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DcKind {
    I8,
    I16 { full_scale_bits: u32 },
    F32,
}

impl DcKind {
    fn sample_bytes(self) -> u64 {
        match self {
            DcKind::I8 => <Complex<i8> as TypedElement>::BYTE_SIZE,
            DcKind::I16 { .. } => <Complex<i16> as TypedElement>::BYTE_SIZE,
            DcKind::F32 => <Complex<f32> as TypedElement>::BYTE_SIZE,
        }
    }

    fn shader(self, alpha: f32) -> String {
        match self {
            DcKind::I8 => i8_shader(alpha),
            DcKind::I16 { full_scale_bits } => i16_shader(alpha, f32::from_bits(full_scale_bits)),
            DcKind::F32 => f32_shader(alpha),
        }
    }
}

impl<T> DcBlocker<T> {
    fn build(device: &wgpu::Device, kind: DcKind, time_constant_samples: f32) -> Result<Self> {
        if !time_constant_samples.is_finite() || time_constant_samples <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "time_constant_samples",
                reason: "must be finite and positive",
            });
        }

        let limits = shared::kernel_limits(device)?;

        // Zeroed state is the initial zero DC estimate, zero compensation, and
        // zero dither counter.
        let initial = [0u8; 32];
        let state = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("dc blocker state {index}"),
                &initial,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let mut bindings = vec![read, write, read, write];
        if kind == DcKind::I8 {
            // Per-call sample count lets the i8 shader handle an odd final
            // sample while keeping both bindings whole 32-bit words.
            bindings.push(read);
        }
        let bind_group_layout =
            shared::create_bind_group_layout(device, "dc blocker bind group layout", &bindings);
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "dc blocker pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &kind.shader(time_constant_alpha(time_constant_samples)),
            "dc blocker",
        );

        Ok(Self {
            kind,
            state,
            active: 0,
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            _format: PhantomData,
        })
    }

    /// Bytes produced for an input of `samples` complex samples.
    ///
    /// For `i8` output the size is rounded up to a multiple of four bytes.
    pub fn output_size(&self, samples: u64) -> u64 {
        let bytes = samples.saturating_mul(self.kind.sample_bytes());
        if self.kind == DcKind::I8 {
            bytes.saturating_add(3) & !3
        } else {
            bytes
        }
    }

    /// Reset the DC estimate to zero, clear compensation, and restart the
    /// dither sequence.
    ///
    /// Records the reset into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`DcBlocker::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state[0], 0, None);
        encoder.clear_buffer(&self.state[1], 0, None);
        self.active = 0;
    }

    /// Record the DC blocker into `encoder`.
    ///
    /// `input` and `output` are typed slices of `Complex<T>` with the same
    /// shape. Elements are processed in raveled order; see the
    /// [module documentation](self). Both backing buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Input and output must not alias. For `i8` stages the slices must cover
    /// the sample bytes rounded up to a multiple of four; an odd trailing
    /// sample writes zero padding bytes in the output. Slice byte offsets must
    /// be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum
    /// storage-buffer binding size.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this stage was constructed with; it is
    /// used only to create the per-call bind group.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, Complex<T>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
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
        let sample_bytes = self.kind.sample_bytes();
        let bytes = elements
            .checked_mul(sample_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let bind_bytes = if self.kind == DcKind::I8 {
            bytes
                .checked_add(3)
                .map(|rounded| rounded & !3)
                .ok_or(Error::AddressOverflow {
                    what: "input byte length",
                })?
        } else {
            bytes
        };
        if input.size() < bind_bytes {
            return Err(Error::BufferSliceTooSmall {
                name: "input",
                required: bind_bytes,
                actual: input.size(),
            });
        }
        if output.size() < bind_bytes {
            return Err(Error::BufferSliceTooSmall {
                name: "output",
                required: bind_bytes,
                actual: output.size(),
            });
        }
        self.bind.check("input", &input, bind_bytes)?;
        self.bind.check("output", &output, bind_bytes)?;

        let params = (self.kind == DcKind::I8).then(|| {
            shared::storage_buffer(
                device,
                "dc blocker params",
                &(elements as u32).to_le_bytes(),
                wgpu::BufferUsages::STORAGE,
            )
        });
        let input_binding = shared::bind_slice(&input, bind_bytes);
        let output_binding = shared::bind_slice(&output, bind_bytes);
        let active = self.active;
        let next = 1 - active;
        let mut resources = vec![
            wgpu::BindingResource::Buffer(input_binding),
            wgpu::BindingResource::Buffer(output_binding),
            self.state[active].as_entire_binding(),
            self.state[next].as_entire_binding(),
        ];
        if let Some(params) = &params {
            resources.push(params.as_entire_binding());
        }
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "dc blocker bind group",
            &resources,
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dc blocker"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.active = next;
        Ok(())
    }
}

impl DcBlocker<f32> {
    /// Build a complex `f32` DC blocking stage.
    ///
    /// `time_constant_samples` is the leaky-integrator time constant in
    /// samples and must be finite and positive. `f32` samples are not dithered
    /// or rounded.
    pub fn new(device: &wgpu::Device, time_constant_samples: f32) -> Result<Self> {
        Self::build(device, DcKind::F32, time_constant_samples)
    }
}

impl DcBlocker<i8> {
    /// Build a complex `i8` DC blocking stage.
    ///
    /// `time_constant_samples` is the leaky-integrator time constant in
    /// samples and must be finite and positive. Samples are normalized by
    /// `128` before tracking and each component receives 1 LSB peak-to-peak
    /// uniform dithering before rounding to `i8`.
    pub fn new(device: &wgpu::Device, time_constant_samples: f32) -> Result<Self> {
        Self::build(device, DcKind::I8, time_constant_samples)
    }
}

impl DcBlocker<i16> {
    /// Build a complex `i16` DC blocking stage.
    ///
    /// `time_constant_samples` is the leaky-integrator time constant in
    /// samples and must be finite and positive. `full_scale` normalizes
    /// samples for tracking and must be finite and positive. Each component
    /// receives 1 LSB peak-to-peak uniform dithering before rounding to `i16`.
    pub fn new(device: &wgpu::Device, time_constant_samples: f32, full_scale: f32) -> Result<Self> {
        if !full_scale.is_finite() || full_scale <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "full_scale",
                reason: "must be finite and positive",
            });
        }
        Self::build(
            device,
            DcKind::I16 {
                full_scale_bits: full_scale.to_bits(),
            },
            time_constant_samples,
        )
    }
}

/// One-pole smoothing coefficient for a time constant in samples.
fn time_constant_alpha(time_constant_samples: f32) -> f32 {
    (1.0 - (-1.0 / f64::from(time_constant_samples)).exp()) as f32
}

const LEAKY_UPDATE_WGSL: &str = r#"
fn leaky_update(dc: f32, comp: f32, sample: f32) -> vec2<f32> {
    let delta = ALPHA * (sample - dc) - comp;
    let sum = dc + delta;
    let next_comp = (sum - dc) - delta;
    return vec2<f32>(sum, next_comp);
}
"#;

fn f32_shader(alpha: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_out: array<vec4<f32>>;

const ALPHA: f32 = {alpha:?};

{leaky_update}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let total = arrayLength(&input);
    let state = state_in[0];
    var dc = state.xy;
    var comp = state.zw;
    for (var index = 0u; index < total; index = index + 1u) {{
        let sample = input[index];
        let re = leaky_update(dc.x, comp.x, sample.x);
        let im = leaky_update(dc.y, comp.y, sample.y);
        dc = vec2<f32>(re.x, im.x);
        comp = vec2<f32>(re.y, im.y);
        output[index] = sample - dc;
    }}
    state_out[0] = vec4<f32>(dc, comp);
    state_out[1] = state_in[1];
}}
"#,
        alpha = alpha,
        leaky_update = LEAKY_UPDATE_WGSL,
    )
}

const INTEGER_COMMON_WGSL: &str = r#"
const DITHER_RE_SEED: u32 = 0x9e3779b9u;
const DITHER_IM_SEED: u32 = 0x85ebca77u;
const DITHER_SCALE: f32 = 1.0 / 16777216.0;

fn hash_u32(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

fn unit_dither(key: u32) -> f32 {
    return f32(hash_u32(key) >> 8u) * DITHER_SCALE - 0.5;
}

fn round_half_away(x: f32) -> f32 {
    if (x >= 0.0) {
        return floor(x + 0.5);
    }
    return ceil(x - 0.5);
}
"#;

fn i16_shader(alpha: f32, full_scale: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_out: array<vec4<f32>>;

const ALPHA: f32 = {alpha:?};
const FULL_SCALE: f32 = {full_scale:.9e};
const INV_FULL_SCALE: f32 = {inv_full_scale:.9e};

{leaky_update}
{common}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let total = arrayLength(&input);
    let state = state_in[0];
    var dc = state.xy;
    var comp = state.zw;
    var counter = bitcast<u32>(state_in[1].x);
    for (var index = 0u; index < total; index = index + 1u) {{
        let word = input[index];
        let sample = vec2<f32>(
            f32(bitcast<i32>(word << 16u) >> 16u),
            f32(bitcast<i32>(word) >> 16u),
        ) * INV_FULL_SCALE;
        let re = leaky_update(dc.x, comp.x, sample.x);
        let im = leaky_update(dc.y, comp.y, sample.y);
        dc = vec2<f32>(re.x, im.x);
        comp = vec2<f32>(re.y, im.y);
        let key = counter;
        counter = counter + 1u;
        let noisy = (sample - dc) * FULL_SCALE + vec2<f32>(
            unit_dither(key ^ DITHER_RE_SEED),
            unit_dither(key ^ DITHER_IM_SEED),
        );
        let re_out = i32(round_half_away(clamp(noisy.x, -32768.0, 32767.0)));
        let im_out = i32(round_half_away(clamp(noisy.y, -32768.0, 32767.0)));
        output[index] = (bitcast<u32>(re_out) & 0xffffu)
            | ((bitcast<u32>(im_out) & 0xffffu) << 16u);
    }}
    state_out[0] = vec4<f32>(dc, comp);
    state_out[1] = vec4<f32>(bitcast<f32>(counter), 0.0, 0.0, 0.0);
}}
"#,
        alpha = alpha,
        full_scale = full_scale,
        inv_full_scale = 1.0 / f64::from(full_scale),
        leaky_update = LEAKY_UPDATE_WGSL,
        common = INTEGER_COMMON_WGSL,
    )
}

fn i8_shader(alpha: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> params: array<u32>;

const ALPHA: f32 = {alpha:?};
const FULL_SCALE: f32 = 128.0;
const INV_FULL_SCALE: f32 = 1.0 / 128.0;

{leaky_update}
{common}

fn read_i8(word: u32) -> f32 {{
    return f32(bitcast<i32>((word & 0xffu) << 24u) >> 24u);
}}

fn encode_i8(x: f32) -> u32 {{
    let rounded = i32(round_half_away(clamp(x, -128.0, 127.0)));
    return bitcast<u32>(rounded) & 0xffu;
}}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let sample_count = params[0];
    let total_words = (sample_count + 1u) / 2u;
    let state = state_in[0];
    var dc = state.xy;
    var comp = state.zw;
    var counter = bitcast<u32>(state_in[1].x);
    for (var word_index = 0u; word_index < total_words; word_index = word_index + 1u) {{
        let word = input[word_index];

        let sample0 = vec2<f32>(read_i8(word), read_i8(word >> 8u)) * INV_FULL_SCALE;
        let re0 = leaky_update(dc.x, comp.x, sample0.x);
        let im0 = leaky_update(dc.y, comp.y, sample0.y);
        dc = vec2<f32>(re0.x, im0.x);
        comp = vec2<f32>(re0.y, im0.y);
        let key0 = counter;
        counter = counter + 1u;
        let noisy0 = (sample0 - dc) * FULL_SCALE + vec2<f32>(
            unit_dither(key0 ^ DITHER_RE_SEED),
            unit_dither(key0 ^ DITHER_IM_SEED),
        );
        let low_word = encode_i8(noisy0.x) | (encode_i8(noisy0.y) << 8u);

        if (word_index * 2u + 1u < sample_count) {{
            let sample1 = vec2<f32>(read_i8(word >> 16u), read_i8(word >> 24u))
                * INV_FULL_SCALE;
            let re1 = leaky_update(dc.x, comp.x, sample1.x);
            let im1 = leaky_update(dc.y, comp.y, sample1.y);
            dc = vec2<f32>(re1.x, im1.x);
            comp = vec2<f32>(re1.y, im1.y);
            let key1 = counter;
            counter = counter + 1u;
            let noisy1 = (sample1 - dc) * FULL_SCALE + vec2<f32>(
                unit_dither(key1 ^ DITHER_RE_SEED),
                unit_dither(key1 ^ DITHER_IM_SEED),
            );
            output[word_index] = low_word
                | (encode_i8(noisy1.x) << 16u)
                | (encode_i8(noisy1.y) << 24u);
        }} else {{
            output[word_index] = low_word;
        }}
    }}
    state_out[0] = vec4<f32>(dc, comp);
    state_out[1] = vec4<f32>(bitcast<f32>(counter), 0.0, 0.0, 0.0);
}}
"#,
        alpha = alpha,
        leaky_update = LEAKY_UPDATE_WGSL,
        common = INTEGER_COMMON_WGSL,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        for kind in [
            DcKind::I8,
            DcKind::I16 {
                full_scale_bits: 32768.0f32.to_bits(),
            },
            DcKind::I16 {
                full_scale_bits: 2048.0f32.to_bits(),
            },
            DcKind::F32,
        ] {
            for tau in [1.0f32, 1000.0, 1.2e6, 1e7] {
                crate::stages::shared::validate_wgsl(&kind.shader(time_constant_alpha(tau)));
            }
        }
    }

    #[test]
    fn time_constant_alpha_is_one_pole() {
        assert_eq!(time_constant_alpha(1.0), (1.0 - (-1.0f64).exp()) as f32);
        let small = time_constant_alpha(1e7);
        assert!(small > 0.0 && small < 1e-6);
    }
}
