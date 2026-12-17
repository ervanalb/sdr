//! Real automatic gain control and DC removal processor.
//!
//! [`RealGain`] removes a tracked DC offset from a stream of real `f32`
//! samples and scales the result with a tracked automatic gain. Both trackers
//! are first-order:
//!
//! ```text
//! dc[n]    = dc[n-1] + a_dc * (x[n] - dc[n-1])
//! ac[n]    = x[n] - dc[n]
//! peak[n]  = max(|ac[n]|,
//!                peak[n-1] + a_up * (|ac[n]| - peak[n-1]))
//! desired  = target_max_amplitude / max(peak[n], 1e-12)
//! gain[n]  = gain[n-1] + a * (desired - gain[n-1])
//!          where a = a_down if desired < gain[n-1], else a_up
//! y[n]     = ac[n] * gain[n]
//! ```
//!
//! Each time constant is expressed in samples and converted to its
//! one-pole coefficient `1 - exp(-1 / tau)`. `gain_up_time_constant` governs
//! gain increases and the peak envelope's release; `gain_down_time_constant`
//! governs gain decreases; `dc_time_constant` governs the DC tracker. The peak
//! envelope attacks instantaneously and releases with a first-order decay.
//! `target_max_amplitude` sets the steady-state peak amplitude of the output:
//! for example, `0.8` targets output samples between `-0.8` and `0.8`.
//!
//! The stream starts with a zero DC estimate, unity gain, and a peak envelope
//! equal to `target_max_amplitude`.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{RealGain, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! let samples = 4096u64;
//! // Time constants in samples: 10 ms gain down, 100 ms gain up, 500 ms DC
//! // tracking at 48 kHz; target peak amplitude 0.8.
//! let mut gain = RealGain::new(device, 4800.0, 480.0, 24000.0, 0.8)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("gain output"),
//!     size: gain.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! gain.encode(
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
//! # Streaming
//!
//! The input may have any three-dimensional shape and the output must have the
//! same shape; both are processed as plain raveled (row-major) data, so the
//! shape is only a length contract. The DC estimate and envelope persist
//! across calls, so successive calls continue the stream seamlessly.
//! [`RealGain::reset_state`] clears both trackers and restores the initial
//! zero DC estimate and unity gain.
//!
//! Because each sample depends on the previous state, samples are processed
//! sequentially in one invocation per call.
//!
//! # Buffer contract
//!
//! Input and output hold real `f32` samples and both need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage.
//!
//! | buffer | shape           | bytes          |
//! |--------|-----------------|----------------|
//! | input  | any             | `n * 4`        |
//! | output | same as input   | `n * 4`        |
//!
//! Both are processed as raveled data, so the shape is only a length contract.

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared;

/// Bytes per `f32` element.
const F32_BYTES: u64 = 4;

/// A real-sample automatic gain control and DC removal stage.
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct RealGain {
    /// Ping-pong state buffers, each holding `[dc, envelope]` as a `vec2`.
    state: [wgpu::Buffer; 2],
    /// Index of the buffer holding the current `[dc, envelope]`.
    active: usize,

    bind_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    buffer_alignment: u64,
    max_binding_size: u64,
}

impl RealGain {
    /// Build an automatic gain control and DC removal stage.
    ///
    /// `gain_up_time_constant`, `gain_down_time_constant`, and
    /// `dc_time_constant` are first-order time constants in samples; all must
    /// be finite and positive. `target_max_amplitude` is the desired
    /// steady-state peak envelope and must be finite and positive.
    pub fn new(
        device: &wgpu::Device,
        gain_up_time_constant: f32,
        gain_down_time_constant: f32,
        dc_time_constant: f32,
        target_max_amplitude: f32,
    ) -> Result<Self> {
        for (name, value) in [
            ("gain_up_time_constant", gain_up_time_constant),
            ("gain_down_time_constant", gain_down_time_constant),
            ("dc_time_constant", dc_time_constant),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::InvalidParameter {
                    name,
                    reason: "must be finite and positive",
                });
            }
        }
        if !target_max_amplitude.is_finite() || target_max_amplitude <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "target_max_amplitude",
                reason: "must be finite and positive",
            });
        }

        let limits = shared::kernel_limits(device)?;

        // Zeroed state is interpreted by the shader as the initial zero DC
        // estimate, unity gain, and peak envelope equal to the target.
        let initial = [0u8; 16];
        let state = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("wgpu-sdr gain state {index}"),
                &initial,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr gain bind group layout",
            &[read, write, read, write],
        );
        let pipeline_layout =
            shared::create_pipeline_layout(device, "wgpu-sdr gain pipeline layout", &bind_layout);
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &gain_shader(
                time_constant_alpha(gain_up_time_constant),
                time_constant_alpha(gain_down_time_constant),
                time_constant_alpha(dc_time_constant),
                target_max_amplitude,
            ),
            "wgpu-sdr gain",
        );

        Ok(Self {
            state,
            active: 0,
            bind_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Bytes produced for an input of `elements` real samples.
    pub fn output_size(&self, elements: u64) -> u64 {
        elements.saturating_mul(F32_BYTES)
    }

    /// Reset the DC estimate to zero and the gain to unity.
    ///
    /// Records the reset into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`RealGain::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state[0], 0, None);
        encoder.clear_buffer(&self.state[1], 0, None);
        self.active = 0;
    }

    /// Record the gain stage into `encoder`.
    ///
    /// `input` and `output` are typed slices of `f32` with the same shape.
    /// Elements are processed in raveled order; see the
    /// [module documentation](self). Both backing buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`].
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
        input: TypedBufferSlice<'_, f32>,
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

        let bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;

        self.check_bindable("input", &input, bytes)?;
        self.check_bindable("output", &output, bytes)?;

        let input_binding = shared::bind_slice(&input, bytes);
        let output_binding = shared::bind_slice(&output, bytes);
        let active = self.active;
        let next = 1 - active;
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_layout,
            "wgpu-sdr gain bind group",
            &[
                wgpu::BindingResource::Buffer(input_binding),
                wgpu::BindingResource::Buffer(output_binding),
                self.state[active].as_entire_binding(),
                self.state[next].as_entire_binding(),
            ],
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr gain"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.active = next;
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

/// One-pole smoothing coefficient for a time constant in samples.
fn time_constant_alpha(time_constant_samples: f32) -> f32 {
    (1.0 - (-1.0 / f64::from(time_constant_samples)).exp()) as f32
}

/// WGSL for sequential DC tracking, envelope tracking, and gain.
fn gain_shader(alpha_up: f32, alpha_down: f32, alpha_dc: f32, target_max_amplitude: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> state_out: array<vec4<f32>>;

const ALPHA_UP: f32 = {alpha_up:?};
const ALPHA_DOWN: f32 = {alpha_down:?};
const ALPHA_DC: f32 = {alpha_dc:?};
const TARGET_MAX_AMPLITUDE: f32 = {target_max_amplitude:?};
const MIN_PEAK: f32 = 1e-12;

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let total = arrayLength(&input);
    let state = state_in[0];
    var dc = state.x;
    var peak = state.y;
    var gain = state.z;
    if (peak <= 0.0) {{
        peak = TARGET_MAX_AMPLITUDE;
        gain = 1.0;
    }}

    for (var index = 0u; index < total; index = index + 1u) {{
        let sample = input[index];
        dc = dc + ALPHA_DC * (sample - dc);
        let ac = sample - dc;
        let magnitude = abs(ac);
        let released = peak + ALPHA_UP * (magnitude - peak);
        peak = max(magnitude, released);
        peak = max(peak, MIN_PEAK);

        let desired = TARGET_MAX_AMPLITUDE / peak;
        let alpha = select(ALPHA_UP, ALPHA_DOWN, desired < gain);
        gain = gain + alpha * (desired - gain);
        output[index] = ac * gain;
    }}

    state_out[0] = vec4<f32>(dc, peak, gain, 0.0);
}}
"#,
        alpha_up = alpha_up,
        alpha_down = alpha_down,
        alpha_dc = alpha_dc,
        target_max_amplitude = target_max_amplitude,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "gain shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "gain shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for (up, down, dc, target) in [
            (4800.0f32, 480.0, 24000.0, 0.8f32),
            (1.0, 1.0, 1.0, 0.1),
            (1e7, 1e-4, 1e7, 1.0),
        ] {
            validate(&gain_shader(
                time_constant_alpha(up),
                time_constant_alpha(down),
                time_constant_alpha(dc),
                target,
            ));
        }
    }
}
