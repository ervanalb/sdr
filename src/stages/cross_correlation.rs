//! Streaming cross-correlation stage.
//!
//! [`CrossCorrelator`] correlates a real `f32` stream against a fixed, short
//! test signal:
//!
//! ```text
//! y[n] = sum_{k=0}^{L-1} h[k] * x[n - L + 1 + k]
//! ```
//!
//! where `h` is the test signal of length `L` and `x[m] = 0` for `m < 0`.
//! A match starting at input sample `s` produces its correlation peak at
//! output sample `s + L - 1`, so the stage introduces a delay of `L` samples
//! from the start of the matched window to the following output sample. The
//! test signal is compiled into the shader at construction.
//!
//! [`normalize_signal_in_place`] and [`normalized_signal`] prepare a test
//! signal by subtracting its mean and scaling it to unit mean-square power.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{CrossCorrelator, TypedBufferSlice, normalized_signal};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let test_signal = normalized_signal(&[1.0, 0.0, 1.0, 0.0])?;
//! let mut correlator = CrossCorrelator::new(device, &test_signal)?;
//!
//! let samples = input.size() / 4;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("correlation"),
//!     size: correlator.output_size(samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! correlator.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [correlator.output_len(samples), 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Streaming
//!
//! Input is processed as a flat stream in raveled order, and output is a flat
//! stream shaped `[output_len(n), 1, 1]`. The stage retains the last `L` input
//! samples across calls, so splitting a stream into any number of calls gives
//! the same result as one call. [`CrossCorrelator::reset_state`] clears the
//! retained input and starts a new stream.
//!
//! The test signal must be non-empty and contain only finite values.
//!
//! # Buffer contract
//!
//! Input holds real `f32` samples of any shape and output holds
//! `output_len(n)` real `f32` samples shaped `[output_len(n), 1, 1]`. Both
//! need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage and must not alias.
//!
//! | call     | input shape | output shape                    |
//! |----------|-------------|---------------------------------|
//! | `encode` | any         | `[output_len(n), 1, 1]`         |

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, F32_BYTES, WORKGROUP_SIZE};

/// Normalize `signal` in place to zero mean and unit mean-square power.
///
/// Fails if the signal is empty, contains a non-finite value, or has zero
/// variance.
pub fn normalize_signal_in_place(signal: &mut [f32]) -> Result<()> {
    if signal.is_empty() {
        return Err(Error::InvalidParameter {
            name: "signal",
            reason: "must be non-empty",
        });
    }
    if !signal.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidParameter {
            name: "signal",
            reason: "must contain only finite values",
        });
    }
    let mean = signal.iter().map(|&value| f64::from(value)).sum::<f64>() / signal.len() as f64;
    let power = signal
        .iter()
        .map(|&value| {
            let centered = f64::from(value) - mean;
            centered * centered
        })
        .sum::<f64>()
        / signal.len() as f64;
    if !(power > 0.0) || !power.is_finite() {
        return Err(Error::InvalidParameter {
            name: "signal",
            reason: "must have non-zero variance",
        });
    }
    let scale = 1.0 / power.sqrt();
    for value in signal.iter_mut() {
        *value = ((f64::from(*value) - mean) * scale) as f32;
    }
    Ok(())
}

/// Return a copy of `signal` normalized to zero mean and unit mean-square
/// power.
///
/// See [`normalize_signal_in_place`] for the validation rules.
pub fn normalized_signal(signal: &[f32]) -> Result<Vec<f32>> {
    let mut normalized = signal.to_vec();
    normalize_signal_in_place(&mut normalized)?;
    Ok(normalized)
}

/// A streaming real cross-correlator with a fixed test signal.
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct CrossCorrelator {
    /// Ping-pong history buffers holding the last `test_len` input samples.
    history: [wgpu::Buffer; 2],
    active: usize,
    /// Index of the active history buffer after the last submitted call.
    test_len: u32,

    bind_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl CrossCorrelator {
    /// Build a cross-correlator for `test_signal`.
    ///
    /// The signal is compiled into the shader. It must be non-empty, finite,
    /// and fit in 32 bits; callers normally normalize it first with
    /// [`normalized_signal`].
    pub fn new(device: &wgpu::Device, test_signal: &[f32]) -> Result<Self> {
        if test_signal.is_empty() {
            return Err(Error::InvalidParameter {
                name: "test_signal",
                reason: "must be non-empty",
            });
        }
        if !test_signal.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidParameter {
                name: "test_signal",
                reason: "must contain only finite values",
            });
        }
        let test_len = u32::try_from(test_signal.len()).map_err(|_| Error::InvalidParameter {
            name: "test_signal",
            reason: "length must fit in 32 bits",
        })?;

        let limits = shared::kernel_limits(device)?;
        let history_bytes = u64::from(test_len) * F32_BYTES;
        let history = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("cross-correlator history {index}"),
                &vec![0u8; history_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_layout = shared::create_bind_group_layout(
            device,
            "cross-correlator bind group layout",
            &[read, read, write, write],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "cross-correlator pipeline layout",
            &bind_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &cross_correlation_shader(test_signal),
            "cross-correlator",
        );

        Ok(Self {
            history,
            active: 0,
            test_len,
            bind_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Number of output samples produced for `input_elements` input samples.
    pub fn output_len(&self, input_elements: u64) -> u64 {
        input_elements
    }

    /// Bytes produced for `input_elements` real input samples.
    pub fn output_size(&self, input_elements: u64) -> u64 {
        self.output_len(input_elements).saturating_mul(F32_BYTES)
    }

    /// Clear the retained input history and start a new stream.
    ///
    /// Records the reset into `encoder`; nothing is submitted.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history[0], 0, None);
        encoder.clear_buffer(&self.history[1], 0, None);
        self.active = 0;
    }

    /// Record a cross-correlation call into `encoder`.
    ///
    /// `input` holds real `f32` samples of any shape, processed in raveled
    /// order. `output` must be shaped `[output_len(input_elements), 1, 1]`.
    /// Nothing is submitted. Input and output must not alias.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let elements = input
            .shape()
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
        let count = self.output_len(elements);
        if count > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "output element count",
            });
        }
        if output.shape() != [count, 1, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[output_len(input_elements), 1, 1]",
                actual: output.shape(),
            });
        }

        let input_bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let output_bytes = count.checked_mul(F32_BYTES).ok_or(Error::AddressOverflow {
            what: "output byte length",
        })?;
        self.bind.check("input", &input, input_bytes)?;
        if count > 0 {
            self.bind.check("output", &output, output_bytes)?;
        }

        let bind_group = shared::create_bind_group(
            device,
            &self.bind_layout,
            "cross-correlator bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
            ],
        );

        let work_items = elements.max(u64::from(self.test_len));
        let workgroups = work_items.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "output element count",
            });
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cross-correlator"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        self.active = 1 - self.active;
        Ok(())
    }
}

/// WGSL for the streaming cross-correlator.
///
/// The combined stream `z` is the retained history followed by the current
/// input. Output `i` correlates `z[i + 1 .. i + 1 + L]`, and the next history
/// is the last `L` samples of `z`.
fn cross_correlation_shader(test_signal: &[f32]) -> String {
    let len = test_signal.len();
    let mut literals = String::new();
    for (index, &value) in test_signal.iter().enumerate() {
        if index > 0 {
            literals.push_str(", ");
        }
        literals.push_str(&format!("{value:.9e}"));
    }
    format!(
        r#"
const LEN: u32 = {len}u;
const TEST: array<f32, {len}> = array<f32, {len}>({literals});

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> history_previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> history_next: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

fn sample(index: u32) -> f32 {{
    if (index < LEN) {{
        return history_previous[index];
    }}
    return input[index - LEN];
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let i = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let n = arrayLength(&input);

    if (i < n) {{
        var acc = 0.0;
        var k = 0u;
        loop {{
            if (k >= LEN) {{ break; }}
            acc = acc + TEST[k] * sample(i + 1u + k);
            k = k + 1u;
        }}
        output[i] = acc;
    }}

    if (i < LEN) {{
        history_next[i] = sample(n + i);
    }}
}}
"#,
        len = len,
        literals = literals,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        for signal in [
            vec![1.0f32],
            vec![1.0, -1.0],
            vec![0.25, -0.5, 0.75, 0.0],
            (0..128).map(|index| (index as f32).sin()).collect(),
        ] {
            crate::stages::shared::validate_wgsl(&cross_correlation_shader(&signal));
        }
    }

    #[test]
    fn normalization_centers_and_scales_the_signal() {
        let mut signal = vec![1.0f32, 2.0, 3.0, 4.0];
        normalize_signal_in_place(&mut signal).unwrap();
        let mean = signal.iter().sum::<f32>() / signal.len() as f32;
        let power = signal.iter().map(|value| value * value).sum::<f32>() / signal.len() as f32;
        assert!(mean.abs() < 1e-6);
        assert!((power - 1.0).abs() < 1e-5);
        let copy = normalized_signal(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(signal, copy);
    }

    #[test]
    fn normalization_rejects_invalid_signals() {
        assert!(normalize_signal_in_place(&mut []).is_err());
        assert!(normalize_signal_in_place(&mut [1.0, f32::NAN]).is_err());
        assert!(normalize_signal_in_place(&mut [2.0, 2.0, 2.0]).is_err());
    }
}
