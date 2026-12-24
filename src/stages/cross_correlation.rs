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
//! The test signal is scaled at construction to unit L2 energy
//! (`sum h[k]^2 = 1`), so correlating it with a matching unit-energy signal
//! scores exactly unity. A match starting at input sample `s` produces its
//! correlation peak at output sample `s + L - 1`, so the stage introduces a
//! delay of `L` samples from the start of the matched window to the following
//! output sample. The scaled test signal is compiled into the shader.
//!
//! [`normalize_signal_in_place`] and [`normalized_signal`] prepare a test
//! signal by subtracting its mean and scaling it to unit mean-square power;
//! the stage then applies its own unit-energy scaling.
//!
//! # Energy normalization
//!
//! [`CrossCorrelator::with_options`] (and the convenience
//! [`CrossCorrelator::with_energy_normalization`]) can optionally divide each
//! output by the square root of the window energy:
//!
//! ```text
//! y[n] = sum_{k=0}^{L-1} h[k] * x[n - L + 1 + k]
//!        / sqrt(sum_{k=0}^{L-1} x[n - L + 1 + k]^2)
//! ```
//!
//! Because `h` has unit energy, this is the cosine similarity between the test
//! signal and the window: a perfect match (up to any positive scale) scores
//! unity, while a large constant or high zero-level baseline lowers the score.
//! An all-zero window scores zero. The energy accumulation can be disabled at
//! construction when only the sign or relative magnitude of the raw
//! correlation is needed, such as the Manchester decoder.
//!
//! Energy normalization and a minimum window energy can both be passed to
//! [`CrossCorrelator::with_options`]. A non-zero `min_window_energy` gates
//! out windows whose energy is below the threshold by emitting zero, so they
//! cannot pass a positive score threshold. A value of zero disables the gate,
//! and the energy accumulation is only compiled in when normalization or the
//! gate needs it.
//!
//! # Decimation
//!
//! [`CrossCorrelator::with_decimation`] enables decimation by the test signal
//! length `D = L`: the stage computes and emits only the output at every `D`-th
//! input sample, producing fixed blocks of `D` samples starting at stream
//! position zero. The emitted output `m` is the correlation of the test signal
//! with input block `x[m*D .. (m+1)*D]`. With a normalized `"10"` Manchester
//! test signal (each chip repeated by the upsampling factor), the emitted
//! value is positive for a `"10"` block and negative for a `"01"` block.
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
//! stream shaped `[output_len(n), 1, 1]`. Without decimation `output_len(n)`
//! is `n`; with decimation it is the number of complete `D`-sample blocks
//! finished by the call. The stage retains the last `L` input samples across
//! calls, so splitting a stream into any number of calls gives the same result
//! as one call. [`CrossCorrelator::reset_state`] clears the retained input and
//! starts a new stream.
//!
//! The test signal must be non-empty, finite, and have non-zero energy.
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
    if power <= 0.0 || !power.is_finite() {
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
    test_len: u32,
    decimation: bool,
    /// Total input samples consumed before the next call.
    processed: u64,
    /// Destination used when a decimating call produces no output samples.
    dummy_output: wgpu::Buffer,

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
        Self::with_options(device, test_signal, false, false, 0.0)
    }

    /// Build a cross-correlator that either emits every output sample or
    /// decimates by the test signal length.
    ///
    /// With `decimation` enabled the stage computes one output per complete
    /// `test_signal.len()`-sample input block; see the [module
    /// documentation](self).
    pub fn with_decimation(
        device: &wgpu::Device,
        test_signal: &[f32],
        decimation: bool,
    ) -> Result<Self> {
        Self::with_options(device, test_signal, decimation, false, 0.0)
    }

    /// Build a cross-correlator with optional energy normalization (and no
    /// decimation).
    pub fn with_energy_normalization(
        device: &wgpu::Device,
        test_signal: &[f32],
        energy_normalized: bool,
    ) -> Result<Self> {
        Self::with_options(device, test_signal, false, energy_normalized, 0.0)
    }

    /// Build a cross-correlator with explicit decimation, energy
    /// normalization, and minimum-window-energy options.
    ///
    /// The test signal is scaled to unit L2 energy before being compiled into
    /// the shader, so a perfect match with a unit-energy test signal scores
    /// unity. With `energy_normalized` enabled, each output is also divided by
    /// the square root of its window energy (cosine similarity), so a perfect
    /// match scores unity at any positive input scale. A non-zero
    /// `min_window_energy` emits zero for windows whose energy is below the
    /// threshold; zero disables the gate. See the [module
    /// documentation](self).
    pub fn with_options(
        device: &wgpu::Device,
        test_signal: &[f32],
        decimation: bool,
        energy_normalized: bool,
        min_window_energy: f32,
    ) -> Result<Self> {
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
        if !min_window_energy.is_finite() || min_window_energy < 0.0 {
            return Err(Error::InvalidParameter {
                name: "min_window_energy",
                reason: "must be finite and non-negative",
            });
        }
        let energy = test_signal
            .iter()
            .map(|value| {
                let value = f64::from(*value);
                value * value
            })
            .sum::<f64>();
        if !(energy > 0.0) || !energy.is_finite() {
            return Err(Error::InvalidParameter {
                name: "test_signal",
                reason: "must have non-zero finite energy",
            });
        }
        let test_len = u32::try_from(test_signal.len()).map_err(|_| Error::InvalidParameter {
            name: "test_signal",
            reason: "length must fit in 32 bits",
        })?;
        let scale = 1.0 / energy.sqrt();
        let scaled_signal: Vec<f32> = test_signal
            .iter()
            .map(|value| (f64::from(*value) * scale) as f32)
            .collect();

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
        let dummy_output = shared::storage_buffer(
            device,
            "cross-correlator dummy output",
            &[0u8; 4],
            wgpu::BufferUsages::STORAGE,
        );
        let bind_layout = shared::create_bind_group_layout(
            device,
            "cross-correlator bind group layout",
            &[read, read, write, write, read],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "cross-correlator pipeline layout",
            &bind_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &cross_correlation_shader(
                &scaled_signal,
                decimation,
                energy_normalized,
                min_window_energy,
            ),
            "cross-correlator",
        );

        Ok(Self {
            history,
            active: 0,
            test_len,
            decimation,
            processed: 0,
            dummy_output,
            bind_layout,
            pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Number of output samples produced for `input_elements` input samples.
    pub fn output_len(&self, input_elements: u64) -> u64 {
        if !self.decimation {
            return input_elements;
        }
        let stride = u64::from(self.test_len);
        let end = self.processed.saturating_add(input_elements);
        (end / stride).saturating_sub(self.processed / stride)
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
        self.processed = 0;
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

        let first_output = if self.decimation {
            let stride = u64::from(self.test_len);
            let remainder = (self.processed % stride + 1) % stride;
            ((stride - remainder) % stride) as u32
        } else {
            0
        };
        let params = shared::storage_buffer(
            device,
            "cross-correlator params",
            &first_output.to_le_bytes(),
            wgpu::BufferUsages::STORAGE,
        );
        let output_binding = if count > 0 {
            shared::bind_slice(&output, output_bytes)
        } else {
            wgpu::BufferBinding {
                buffer: &self.dummy_output,
                offset: 0,
                size: std::num::NonZeroU64::new(4),
            }
        };
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_layout,
            "cross-correlator bind group",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                wgpu::BindingResource::Buffer(output_binding),
                params.as_entire_binding(),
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
        self.processed = self.processed.saturating_add(elements);
        Ok(())
    }
}

/// WGSL for the streaming cross-correlator.
///
/// The combined stream `z` is the retained history followed by the current
/// input. Output `i` correlates `z[i + 1 .. i + 1 + L]`, and the next history
/// is the last `L` samples of `z`.
fn cross_correlation_shader(
    test_signal: &[f32],
    decimation: bool,
    energy_normalized: bool,
    min_window_energy: f32,
) -> String {
    let len = test_signal.len();
    let literals = test_signal
        .iter()
        .map(|value| format!("{value:.9e}"))
        .collect::<Vec<_>>()
        .join(", ");
    let decimate = if decimation { "true" } else { "false" };
    let accumulate_energy = energy_normalized || min_window_energy > 0.0;
    let correlate_fn = if accumulate_energy {
        let gate = if min_window_energy > 0.0 {
            "    if (energy < MIN_WINDOW_ENERGY) {\n        return 0.0;\n    }\n"
        } else {
            ""
        };
        let output = if energy_normalized {
            "    if (energy > 0.0) {\n        return acc / sqrt(energy);\n    }\n    return 0.0;\n"
        } else {
            "    return acc;\n"
        };
        format!(
            r#"fn correlate(i: u32) -> f32 {{
    var acc = 0.0;
    var energy = 0.0;
    var k = 0u;
    loop {{
        if (k >= LEN) {{ break; }}
        let value = sample(i + 1u + k);
        acc = acc + TEST[k] * value;
        energy = energy + value * value;
        k = k + 1u;
    }}
{gate}{output}}}"#
        )
    } else {
        r#"fn correlate(i: u32) -> f32 {
    var acc = 0.0;
    var k = 0u;
    loop {
        if (k >= LEN) { break; }
        acc = acc + TEST[k] * sample(i + 1u + k);
        k = k + 1u;
    }
    return acc;
}"#
        .to_owned()
    };
    format!(
        r#"
const LEN: u32 = {len}u;
const TEST: array<f32, {len}> = array<f32, {len}>({literals});
const DECIMATE: bool = {decimate};
const MIN_WINDOW_ENERGY: f32 = {min_window_energy:.9e};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> history_previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> history_next: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;

fn sample(index: u32) -> f32 {{
    if (index < LEN) {{
        return history_previous[index];
    }}
    return input[index - LEN];
}}

{correlate_fn}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let i = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let n = arrayLength(&input);

    if (i < n) {{
        if (DECIMATE) {{
            let first = params[0];
            if (i >= first && ((i - first) % LEN) == 0u) {{
                let index = (i - first) / LEN;
                if (index < arrayLength(&output)) {{
                    output[index] = correlate(i);
                }}
            }}
        }} else {{
            output[i] = correlate(i);
        }}
    }}

    if (i < LEN) {{
        history_next[i] = sample(n + i);
    }}
}}
"#,
        len = len,
        literals = literals,
        decimate = decimate,
        min_window_energy = min_window_energy,
        correlate_fn = correlate_fn,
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
            for decimation in [false, true] {
                for energy_normalized in [false, true] {
                    for min_window_energy in [0.0f32, 0.5] {
                        crate::stages::shared::validate_wgsl(&cross_correlation_shader(
                            &signal,
                            decimation,
                            energy_normalized,
                            min_window_energy,
                        ));
                    }
                }
            }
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
