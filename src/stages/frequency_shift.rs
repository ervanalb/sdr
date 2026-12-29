//! Streaming complex frequency-shift stage.
//!
//! [`FrequencyShift`] multiplies a complex `f32` stream by `exp(j * omega * n)`,
//! where `n` counts samples across calls and `omega` is a fixed angular
//! frequency in radians per sample. This shifts the signal's spectrum by
//! `omega / (2 pi)` cycles per sample.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{FrequencyShift, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let samples = 4096u64;
//! let mut shift = FrequencyShift::new(device, 0.01)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("shifted"),
//!     size: samples * 8,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! shift.encode(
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
//! The input and output may have any equal three-dimensional shape and are
//! processed as raveled data. The oscillator is continuous across calls: each
//! call starts at the phase left by the previous call and advances by
//! `omega * elements`. [`FrequencyShift::reset_state`] restarts the phase at
//! zero. `omega` must be finite.
//!
//! # Buffer contract
//!
//! For `n` complex samples, both slices need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage, must have the same shape,
//! and must not alias.
//!
//! | buffer | shape             | bytes       |
//! |--------|-------------------|-------------|
//! | input  | any shape (n)     | `n * 8`     |
//! | output | same as input (n) | `n * 8`     |

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// A streaming complex exponential frequency-shift stage.
#[derive(Debug)]
pub struct FrequencyShift {
    omega: f64,
    phase: f64,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl FrequencyShift {
    /// Build a frequency-shift stage with `omega` radians per sample.
    pub fn new(device: &wgpu::Device, omega: f64) -> Result<Self> {
        if !omega.is_finite() {
            return Err(Error::InvalidParameter {
                name: "omega",
                reason: "must be finite",
            });
        }
        let limits = shared::kernel_limits(device)?;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "frequency shift bind group layout",
            &[read, write, read],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "frequency shift pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &shift_shader(omega),
            "frequency shift",
        );
        Ok(Self {
            omega,
            phase: 0.0,
            bind_group_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Restart the oscillator phase at zero.
    pub fn reset_state(&mut self) {
        self.phase = 0.0;
    }

    /// Record a frequency-shift call into `encoder`.
    ///
    /// `input` and `output` are typed slices of complex `f32` samples with the
    /// same shape. Their backing buffers need
    /// [`STORAGE`](wgpu::BufferUsages::STORAGE) usage and must not alias.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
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
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }
        let bytes = elements
            .checked_mul(COMPLEX_F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        self.bind.check("input", &input, bytes)?;
        self.bind.check("output", &output, bytes)?;

        let phasor = [self.phase.cos() as f32, self.phase.sin() as f32];
        let start = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frequency shift phase"),
            contents: bytemuck::cast_slice(&phasor),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "frequency shift",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, bytes)),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, bytes)),
                start.as_entire_binding(),
            ],
        );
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
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("frequency shift"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        self.phase = (self.phase + self.omega * elements as f64).rem_euclid(std::f64::consts::TAU);
        Ok(())
    }
}

fn shift_phase(omega: f64) -> (u32, f32) {
    const SCALE: f64 = 4_294_967_296.0;
    let cycles = omega / std::f64::consts::TAU;
    let fractional = cycles - cycles.floor();
    let scaled = fractional * SCALE;
    let floor = scaled.floor();
    let step = (floor as u64 & 0xffff_ffff) as u32;
    let residual = ((scaled - floor) / SCALE) as f32;
    (step, residual)
}

fn shift_shader(omega: f64) -> String {
    let (step, residual) = shift_phase(omega);
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input_samples: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_samples: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> start: array<vec2<f32>>;

const STEP: u32 = {step}u;
const RESIDUAL: f32 = {residual:?};
const INV_2_32: f32 = 2.3283064365386963e-10;
const TAU: f32 = 6.2831855;

{cmul}

fn ramp_phasor(m: u32) -> vec2<f32> {{
    let product = STEP * m;
    let cycles = fract(f32(product) * INV_2_32 + RESIDUAL * f32(m));
    let angle = TAU * cycles;
    return vec2<f32>(cos(angle), sin(angle));
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let total = arrayLength(&input_samples);
    if (index >= total) {{
        return;
    }}
    let phasor = cmul(start[0], ramp_phasor(index));
    output_samples[index] = cmul(input_samples[index], phasor);
}}
"#,
        step = step,
        residual = residual,
        cmul = crate::kernels::CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn generated_shader_validates() {
        for omega in [0.0f64, 0.01, -0.37, 3.14, 17.0] {
            crate::stages::shared::validate_wgsl(&super::shift_shader(omega));
        }
    }
}
