//! Reassigned spectrogram processor.
//!
//! [`ReassignedSpectrogram`] uses the same framing, overlap, windowing, and
//! input normalization as [`Stft`](super::Stft), but computes two extra
//! transforms per frame so that every time-frequency cell can be moved to the
//! energy's actual location. Complex `i8` input (two bytes per sample,
//! interleaved) is divided by 128, complex `i16` input (four bytes per sample,
//! interleaved) is divided by a construction-time `full_scale`, and complex
//! `f32` input passes through unchanged. Instead of a dense complex spectrum,
//! each cell becomes one point `[x, y, power, confidence]`, so the result is a
//! point cloud that can be rendered or reduced directly.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{ReassignedSpectrogram, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! let mut processor = ReassignedSpectrogram::<f32>::new(device, 1024)?;
//! let chunks = input.size() / processor.chunk_bytes();
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("reassigned output"),
//!     size: processor.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! // Reassignment interleaves three FFTs, so it needs four distinct
//! // spectrum-sized scratch buffers plus one cell-sized buffer.
//! let spectrum_size = processor.scratch_size(chunks);
//! let cell_size = processor.cell_scratch_size(chunks);
//! let scratch: Vec<wgpu::Buffer> = (0..5)
//!     .map(|index| {
//!         device.create_buffer(&wgpu::BufferDescriptor {
//!             label: Some("reassigned scratch"),
//!             size: if index < 4 { spectrum_size } else { cell_size },
//!             usage: wgpu::BufferUsages::STORAGE,
//!             mapped_at_creation: false,
//!         })
//!     })
//!     .collect();
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! processor.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 4])?,
//!     [
//!         scratch[0].slice(..),
//!         scratch[1].slice(..),
//!         scratch[2].slice(..),
//!         scratch[3].slice(..),
//!         scratch[4].slice(..),
//!     ],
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
//! use wgpu_sdr::ReassignedSpectrogram;
//!
//! # fn run_i16(device: &wgpu::Device) -> wgpu_sdr::Result<()> {
//! // Complex i16 input occupies four bytes per sample and is divided by
//! // `full_scale` before each transform.
//! let processor = ReassignedSpectrogram::<i16>::new(device, 1024, 32768.0)?;
//! assert_eq!(processor.chunk_bytes(), 1024 * 4);
//! # Ok(())
//! # }
//! ```
//!
//! # Definition
//!
//! Let `x[n]` be one frame of input (assembled exactly as for
//! [`Stft`](super::Stft)), `N` the chunk size,
//! `w[n] = 0.5 - 0.5 cos(2 pi n / N)` the periodic Hann window, and
//! `theta_k = 2 pi k / N`. Three forward FFTs are computed:
//!
//! ```text
//! X_w[k]   = sum_n x[n] w[n]          exp(-i theta_k n)
//! X_nw[k]  = sum_n x[n] (n - N/2) w[n] exp(-i theta_k n)
//! X_dw[k]  = sum_n x[n] w'(n)          exp(-i theta_k n)
//! ```
//!
//! with the analytic window derivative
//! `w'(n) = (pi / N) sin(2 pi n / N)`. For each pre-shift bin `k` the processor
//! produces one cell at the shifted bin `m = (k + N/2) mod N`, matching the
//! STFT output layout:
//!
//! | quantity | value | units |
//! |----------|-------|-------|
//! | `power` | `abs(X_w[k])^2 / N^2` | signal power |
//! | `time` | `Re(X_nw[k] / X_w[k])` | samples relative to the frame's nominal time |
//! | `frequency` | `-(N / 2 pi) Im(X_dw[k] / X_w[k])` | bins relative to the bin's frequency |
//!
//! Frame `f` is centered at input sample `f * chunk_size / 2`; shifted bin `m`
//! has nominal frequency `(m - chunk_size / 2) * 2 pi / chunk_size` radians
//! per sample. The two adjustments are the standard reassignment operators for
//! a short-time Fourier transform: the time shift is the reassigned group
//! delay and the frequency shift is the reassigned instantaneous frequency.
//! Power matches the squared magnitude of the corresponding
//! [`Stft`](super::Stft) output. When a cell's windowed component is zero, its
//! adjustments are defined to be zero.
//!
//! # Point layout
//!
//! Every cell is written as four `f32` values, in order:
//!
//! | entry | meaning | value |
//! |-------|---------|-------|
//! | `0` (`x`) | reassigned frequency | `m + frequency`, in bins |
//! | `1` (`y`) | reassigned time | `f + time / (N/2)`, in frames |
//! | `2` | power | `abs(X_w)^2 / N^2` |
//! | `3` | confidence | posterior probability in `[0, 1]` |
//!
//! `x` and `y` are plain reassigned coordinates: `x` is the shifted bin index
//! plus the frequency adjustment, and `y` is the frame index plus the time
//! adjustment expressed in frame steps (one step is `N/2` samples). Neither is
//! wrapped, clamped, or normalized, so `x` may leave `[0, N)` and `y` may fall
//! outside the frames produced by the call. Power is the raw linear power, with
//! the same `1 / N` scaling as [`Stft`](super::Stft); no logarithm is applied.
//!
//! # Confidence
//!
//! The confidence at a cell measures whether that cell's reassigned offsets
//! agree with the eight cells around it. It is a weighted plane fit over the
//! neighboring cells, computed independently for the time and frequency
//! offsets:
//!
//! 1. The eight neighbors are collected. A neighbor with zero power is
//!    missing data: it is omitted from the fit rather than treated as an
//!    observation of zero. Rows and columns outside the grid of frames
//!    produced by the call are missing too; frequency neighbors do not wrap
//!    around Nyquist.
//! 2. Each neighbor is weighted by its power, normalized so the weights sum to
//!    one. There is no power threshold.
//! 3. The plane `y = b0 + b1 dr + b2 dc` is fitted by weighted least squares,
//!    where `dr` and `dc` are the row and column offsets. The symmetric 3x3
//!    normal equations are solved through the adjugate, with a small ridge
//!    (`1e-3`) added to the diagonal.
//! 4. The cell's own offsets are compared with the fitted intercept `b0`. The
//!    predictive variance at the center is `sigma^2 * (A^-1)[0][0]`, where
//!    `sigma^2` is the weighted residual variance with three parameters
//!    removed, shrunk toward a prior variance when the residual degrees of
//!    freedom are small.
//! 5. A two-hypothesis posterior turns the residual into a probability:
//!    *coherent* assumes the residual is `N(0, V)` and *incoherent* assumes
//!    `N(0, V + L)`, with prior `p0` as the base rate. As the predictive
//!    variance grows the posterior tends to `p0`; a precise, consistent fit
//!    drives it toward one and an inconsistent cell drives it toward zero.
//!
//! The fit works in frame steps for time and bins for frequency; this scaling
//! is internal to the confidence and does not change the emitted coordinates.
//! The fixed constants are: ridge `1e-3`, prior offset
//! variance `0.25` with weight `2`, incoherence variance `L = 0.25`, and base
//! rate `p0 = 0.5`. The residual degrees of freedom are the number of usable
//! neighbors minus three. A cell with zero power has no reassigned position
//! and reports confidence zero; a cell with no usable neighbors reports the
//! base rate. The time and frequency residuals are combined as a diagonal
//! two-dimensional Gaussian likelihood.
//!
//! # Frames, state, and scratch
//!
//! Framing and overlap state are identical to [`Stft`](super::Stft): `N` input
//! chunks produce `2 * N` output frames, and the second half of the last chunk
//! is retained for the next call. Call
//! [`ReassignedSpectrogram::reset_state`] to start a new stream.
//!
//! Scratch consists of five distinct buffers: two FFT work buffers, the
//! windowed and time-ramped auxiliary spectra, and one buffer holding the
//! `[power, time, frequency]` cells read by the confidence pass. The first
//! four are spectrum-sized and the fifth is cell-sized. Scratch is dead after
//! a call.
//!
//! # Output layout
//!
//! Output frames are packed back-to-back as `chunk_size` points, each four
//! `f32` values. Frame `f`, bin `m` therefore lives at
//! `(f * chunk_size + m) * 4` `f32`s into the output slice. The output slice
//! is shaped `[2 * chunks, chunk_size, 4]`.
//!
//! # Buffer contract
//!
//! For `n` input chunks, with `sample_bytes` equal to `2` for `i8` input, `4`
//! for `i16` input, and `8` for `f32` input:
//!
//! | buffer      | shape                    | bytes                                          |
//! |-------------|--------------------------|------------------------------------------------|
//! | input       | `[n, chunk_size, 1]`     | `n * chunk_size * sample_bytes`                |
//! | output      | `[2 * n, chunk_size, 4]` | `2 * n * chunk_size * 16`                      |
//! | `scratch[0..4]` | four distinct buffers | each [`ReassignedSpectrogram::scratch_size`]`(n)` |
//! | `scratch[4]`    | one cell buffer       | [`ReassignedSpectrogram::cell_scratch_size`]`(n)` |
//!
//! All underlying buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE)
//! usage. The five scratch buffers must not alias one another.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::kernels::{PLAIN_STORE, PLAIN_STORE_FN};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, InputKind, WORKGROUP_SIZE};

/// Bytes per output point: four `f32` values.
const REASSIGNED_POINT_BYTES: u64 = 4 * 4;

/// Ridge added to the plane-fit normal equations.
const PLANE_RIDGE: f64 = 1.0e-3;

/// Prior variance of a normalized offset when the residual data are weak.
const PRIOR_VARIANCE: f64 = 0.25;

/// Weight, in pseudo-observations, of [`PRIOR_VARIANCE`].
const PRIOR_WEIGHT: f64 = 2.0;

/// Variance of the incoherent hypothesis's offset disagreement, normalized.
const INCOHERENCE_VARIANCE: f64 = 0.25;

/// Base rate of a coherent cell, used as the posterior prior.
const PRIOR_PROBABILITY: f64 = 0.5;

/// Workgroup grid for the confidence pass.
///
/// One invocation owns one cell, so [`shared::split_dispatch`] receives the
/// workgroup count `ceil(cells / WORKGROUP_SIZE)`, not the cell count. The
/// shader linearizes with
/// `(workgroup.y * groups.x + workgroup.x) * WORKGROUP_SIZE + local_index`, so
/// the padded invocation count must fit in a `u32`.
fn confidence_dispatch(cells: u64, maximum: u32) -> Result<(u32, u32)> {
    let workgroups = cells.div_ceil(u64::from(WORKGROUP_SIZE));
    let invocations =
        workgroups
            .checked_mul(u64::from(WORKGROUP_SIZE))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
    if invocations > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "sample index",
        });
    }
    shared::split_dispatch(workgroups, maximum)
}

/// WGSL fragment that combines the three spectra into one cell.
///
/// Bindings 5 and 6 hold the windowed and time-ramped spectra written by the
/// previous two FFT chains. The derivative-window spectrum arrives as the
/// current stage's value. The output is shifted to the STFT bin layout, and
/// every cell is written as `[power, time adjustment, frequency adjustment]`.
const REASSIGNED_STORE_DEFINITION: &str = r#"
@group(0) @binding(5) var<storage, read> spectrum_w: array<f32>;
@group(0) @binding(6) var<storage, read> spectrum_nw: array<f32>;

const INV_TAU: f32 = 0.15915494309189535;

fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let denominator = b.x * b.x + b.y * b.y;
    if (denominator == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(
        (a.x * b.x + a.y * b.y) / denominator,
        (a.y * b.x - a.x * b.y) / denominator,
    );
}

fn store_reassigned(frame: u32, index: u32, value: vec2<f32>) {
    let base = frame * N * 2u + index * 2u;
    let windowed = vec2<f32>(spectrum_w[base], spectrum_w[base + 1u]);
    let ramped = vec2<f32>(spectrum_nw[base], spectrum_nw[base + 1u]);

    let inverse_n = 1.0 / f32(N);
    let power = (windowed.x * windowed.x + windowed.y * windowed.y) * inverse_n * inverse_n;
    let time_adjustment = cdiv(ramped, windowed).x;
    let frequency_adjustment = -f32(N) * INV_TAU * cdiv(value, windowed).y;

    let shifted = (index + (N >> 1u)) & (N - 1u);
    let out_base = (frame * N + shifted) * 3u;
    dst[out_base] = power;
    dst[out_base + 1u] = time_adjustment;
    dst[out_base + 2u] = frequency_adjustment;
}
"#;

/// A reassigned spectrogram processor.
///
/// `T` is the input scalar type: `f32`, `i8`, or `i16`. Input buffers hold
/// [`Complex<T>`] samples; output buffers hold four `f32` values per point. Use
/// `ReassignedSpectrogram::<f32>::new`,
/// `ReassignedSpectrogram::<i8>::new`, or
/// `ReassignedSpectrogram::<i16>::new` (which also takes a `full_scale`
/// normalization divisor).
///
/// See the [module documentation](self) for the transform and point encodings,
/// an example, and the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct ReassignedSpectrogram<T> {
    chunk_size: u32,
    chunk_bytes: u64,
    /// Periodic Hann window.
    window: wgpu::Buffer,
    /// Time-ramped window `(n - N/2) * w[n]`.
    ramped_window: wgpu::Buffer,
    /// Derivative window `(pi/N) * sin(2 pi n / N)`.
    derivative_window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    combine_bind_group_layout: wgpu::BindGroupLayout,
    confidence_layout: wgpu::BindGroupLayout,
    stages: Vec<shared::StagePipeline>,
    /// Last stage of the derivative-window FFT, with the combine store fused in.
    combine_last: shared::StagePipeline,
    confidence_pipeline: wgpu::ComputePipeline,
    state_pipeline: wgpu::ComputePipeline,
    /// Workgroups in the state-update dispatch (fixed by the chunk size).
    state_workgroups: u32,
    /// Required alignment of caller slice offsets for storage bindings.
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

impl<T> ReassignedSpectrogram<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let (chunk_size, plan) = shared::plan(chunk_size)?;
        let limits = shared::device_limits(device, &plan, chunk_size)?;

        let window = shared::hann_window(chunk_size);
        let size = f64::from(chunk_size);
        let center = size / 2.0;
        let ramped_window: Vec<f32> = window
            .iter()
            .enumerate()
            .map(|(index, &value)| ((index as f64 - center) * f64::from(value)) as f32)
            .collect();
        let derivative_window: Vec<f32> = (0..chunk_size)
            .map(|index| {
                let phase = std::f64::consts::TAU * f64::from(index) / size;
                (std::f64::consts::PI / size * phase.sin()) as f32
            })
            .collect();

        let window_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned window",
            bytemuck::cast_slice(&window),
            wgpu::BufferUsages::STORAGE,
        );
        let ramped_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned ramped window",
            bytemuck::cast_slice(&ramped_window),
            wgpu::BufferUsages::STORAGE,
        );
        let derivative_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned derivative window",
            bytemuck::cast_slice(&derivative_window),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddle_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned twiddles",
            bytemuck::cast_slice(plan.twiddles()),
            wgpu::BufferUsages::STORAGE,
        );
        let state_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned overlap state",
            &vec![0u8; chunk_size as usize * 4],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr reassigned bind group layout",
            &[read, write, read, read, write],
        );
        let combine_bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr reassigned combine bind group layout",
            &[read, write, read, read, write, read, read],
        );
        let confidence_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr reassigned confidence bind group layout",
            &[read, write],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr reassigned pipeline layout",
            &bind_group_layout,
        );
        let combine_pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr reassigned combine pipeline layout",
            &combine_bind_group_layout,
        );
        let confidence_pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr reassigned confidence pipeline layout",
            &confidence_layout,
        );

        // The first two FFT chains (windowed and time-ramped) share the plain
        // store; only the bound window differs. The third chain fuses the
        // combine into its last stage.
        let stages = shared::build_stage_pipelines(
            device,
            &pipeline_layout,
            &plan,
            chunk_size,
            input,
            PLAIN_STORE,
            PLAIN_STORE_FN,
            "wgpu-sdr reassigned",
        );
        let last = stages.len() - 1;
        let combine_last = shared::build_stage_pipeline(
            device,
            &combine_pipeline_layout,
            chunk_size,
            last,
            stages.len(),
            &plan.stages()[last],
            input,
            REASSIGNED_STORE_DEFINITION,
            "store_reassigned",
            "wgpu-sdr reassigned combine",
        );

        let confidence_pipeline = shared::create_pipeline(
            device,
            &confidence_pipeline_layout,
            &confidence_shader(chunk_size),
            "wgpu-sdr reassigned confidence",
        );
        let state_pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &shared::state_shader(chunk_size, WORKGROUP_SIZE, input),
            "wgpu-sdr reassigned state update",
        );

        Ok(Self {
            chunk_size,
            chunk_bytes: u64::from(chunk_size) * input.sample_bytes,
            window: window_buffer,
            ramped_window: ramped_buffer,
            derivative_window: derivative_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            bind_group_layout,
            combine_bind_group_layout,
            confidence_layout,
            stages,
            combine_last,
            confidence_pipeline,
            state_pipeline,
            state_workgroups: limits.state_workgroups,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
            _input: PhantomData,
        })
    }

    /// Bytes consumed by one input chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    /// Bytes produced by `input_chunks` chunks of input.
    pub fn output_size(&self, input_chunks: u64) -> u64 {
        input_chunks
            .saturating_mul(2)
            .saturating_mul(u64::from(self.chunk_size))
            .saturating_mul(REASSIGNED_POINT_BYTES)
    }

    /// Scratch bytes required for **each** of the first four scratch buffers.
    ///
    /// `encode` expects two FFT work buffers followed by the windowed and
    /// time-ramped auxiliary spectra, each of this size (one spectrum). The
    /// size is always non-zero and scratch is never read before being written.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        spectrum_bytes(input_chunks, u64::from(self.chunk_size))
    }

    /// Scratch bytes required for the fifth scratch buffer.
    ///
    /// This buffer holds the `[power, time, frequency]` cells that the
    /// confidence pass reads, so it is three `f32`s per cell. It must be
    /// distinct from the four spectrum buffers.
    pub fn cell_scratch_size(&self, input_chunks: u64) -> u64 {
        cell_bytes(input_chunks, u64::from(self.chunk_size))
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`ReassignedSpectrogram::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the reassigned spectrogram into `encoder`.
    ///
    /// `input` is a typed slice of complex samples in the processor's input
    /// format, shaped `[chunks, chunk_size, 1]`. `output` is a typed slice of
    /// `f32` values shaped `[2 * chunks, chunk_size, 4]`, four per point (see
    /// the [module documentation](self) for the point layout). `scratch`
    /// holds five distinct raw slices: two FFT work buffers, the windowed and
    /// time-ramped auxiliary spectra, then the cell buffer. The first four
    /// must be at least [`Self::scratch_size`] bytes and the last at least
    /// [`Self::cell_scratch_size`] bytes. All underlying buffers must be
    /// created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Only the region described by each typed slice's shape is used; the
    /// backing slices may be larger. The slices must not alias one another;
    /// the transform is not in-place. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within
    /// the device's maximum storage-buffer binding size.
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` chunks (65535
    /// on baseline WebGPU), because the frame index is carried in the
    /// dispatch's `y` dimension; split longer inputs into several calls.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this processor was constructed with; it is
    /// used only to create the per-call bind groups and is not retained.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, f32>,
        scratch: [wgpu::BufferSlice<'_>; 5],
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        let chunk_samples = u64::from(self.chunk_size);
        let input_shape = input.shape();
        if input_shape[1] != chunk_samples || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[chunks, chunk_size, 1]",
                actual: input_shape,
            });
        }

        let chunks = input_shape[0];
        if chunks == 0 {
            return Ok(());
        }

        let frames = chunks.checked_mul(2).ok_or(Error::AddressOverflow {
            what: "frame count",
        })?;
        if frames > u64::from(self.max_frames) {
            return Err(Error::TooManyFrames {
                frames,
                maximum: self.max_frames,
            });
        }

        let output_shape = output.shape();
        if output_shape != [frames, chunk_samples, 4] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[2 * chunks, chunk_size, 4]",
                actual: output_shape,
            });
        }

        let cells = frames
            .checked_mul(chunk_samples)
            .ok_or(Error::AddressOverflow { what: "cell count" })?;
        let input_bytes = chunks
            .checked_mul(self.chunk_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let required_output =
            cells
                .checked_mul(REASSIGNED_POINT_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "output byte length",
                })?;
        let spectrum_bytes =
            cells
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "spectrum byte length",
                })?;
        let cell_bytes = cells.checked_mul(3 * 4).ok_or(Error::AddressOverflow {
            what: "cell byte length",
        })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, required_output)?;
        let scratch_names = [
            "scratch[0]",
            "scratch[1]",
            "scratch[2]",
            "scratch[3]",
            "scratch[4]",
        ];
        for (index, slice) in scratch.iter().enumerate() {
            for other in &scratch[..index] {
                if slice.buffer() == other.buffer() {
                    return Err(Error::ScratchBuffersAlias);
                }
            }
            let required = if index < 4 {
                spectrum_bytes
            } else {
                cell_bytes
            };
            let name = scratch_names[index];
            self.check_bindable(name, slice, required)?;
            if slice.size() < required {
                return Err(Error::BufferSliceTooSmall {
                    name,
                    required,
                    actual: slice.size(),
                });
            }
        }

        // The output point list has the largest scalar index: four floats per
        // cell, versus three in the cell scratch buffer.
        let max_index = cells.checked_mul(4).ok_or(Error::AddressOverflow {
            what: "sample index",
        })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let input_binding = shared::bind_slice(&input, input_bytes);
        let output_binding = shared::bind_slice(&output, required_output);
        let work0 = shared::bind_slice(&scratch[0], spectrum_bytes);
        let work1 = shared::bind_slice(&scratch[1], spectrum_bytes);
        let aux_w = shared::bind_slice(&scratch[2], spectrum_bytes);
        let aux_nw = shared::bind_slice(&scratch[3], spectrum_bytes);
        let cell_binding = shared::bind_slice(&scratch[4], cell_bytes);
        let work = [work0, work1];
        let frames = frames as u32;

        let confidence_bind_group = shared::create_bind_group(
            device,
            &self.confidence_layout,
            "wgpu-sdr reassigned confidence bind group",
            &[
                wgpu::BindingResource::Buffer(cell_binding.clone()),
                wgpu::BindingResource::Buffer(output_binding),
            ],
        );
        let (confidence_x, confidence_y) = confidence_dispatch(cells, self.max_frames)?;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr reassigned spectrogram"),
                timestamp_writes: None,
            });

            // Windowed spectrum and time-ramped spectrum, each landed in its
            // auxiliary buffer.
            self.dispatch_plain(
                &mut pass,
                device,
                &input_binding,
                &work,
                &aux_w,
                &self.window,
                frames,
            );
            self.dispatch_plain(
                &mut pass,
                device,
                &input_binding,
                &work,
                &aux_nw,
                &self.ramped_window,
                frames,
            );

            // Derivative-window spectrum, combined with the two above as its
            // last stage writes the cells.
            self.dispatch_combine(
                &mut pass,
                device,
                &input_binding,
                &work,
                &cell_binding,
                &aux_w,
                &aux_nw,
                &self.derivative_window,
                frames,
            );

            // Quantize the cells and compute the neighborhood confidence.
            pass.set_pipeline(&self.confidence_pipeline);
            pass.set_bind_group(0, &confidence_bind_group, &[]);
            pass.dispatch_workgroups(confidence_x, confidence_y, 1);

            // Save the second half of the last chunk for the next call. The
            // state kernel only reads the source and writes the state buffer,
            // but its layout shares the plain stage bindings.
            let state_bind_group =
                self.create_plain_bind_group(device, input_binding, aux_nw.clone(), &self.window);
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }

        Ok(())
    }

    /// Dispatch one FFT chain whose last stage uses the plain store.
    ///
    /// `destination` is the auxiliary spectrum that receives the result.
    /// Intermediate stages alternate between the two work buffers.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_plain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        input: &wgpu::BufferBinding<'_>,
        work: &[wgpu::BufferBinding<'_>; 2],
        destination: &wgpu::BufferBinding<'_>,
        first_window: &wgpu::Buffer,
        frames: u32,
    ) {
        let last = self.stages.len() - 1;
        let mut source = input.clone();
        for (index, stage) in self.stages.iter().enumerate() {
            let destination = if index == last {
                destination.clone()
            } else {
                work[index % 2].clone()
            };
            let window = if index == 0 {
                first_window
            } else {
                &self.window
            };
            let bind_group =
                self.create_plain_bind_group(device, source.clone(), destination.clone(), window);
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, frames, 1);
            source = destination;
        }
    }

    /// Dispatch the FFT chain whose last stage fuses the combine pass.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_combine(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        input: &wgpu::BufferBinding<'_>,
        work: &[wgpu::BufferBinding<'_>; 2],
        destination: &wgpu::BufferBinding<'_>,
        aux_w: &wgpu::BufferBinding<'_>,
        aux_nw: &wgpu::BufferBinding<'_>,
        first_window: &wgpu::Buffer,
        frames: u32,
    ) {
        let last = self.stages.len() - 1;
        let mut source = input.clone();
        for index in 0..last {
            let stage = &self.stages[index];
            let next = work[index % 2].clone();
            let window = if index == 0 {
                first_window
            } else {
                &self.window
            };
            let bind_group =
                self.create_plain_bind_group(device, source.clone(), next.clone(), window);
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, frames, 1);
            source = next;
        }

        // The combine pipeline may itself be a first stage (chunk sizes 2 and
        // 4), so bind the derivative window even when the last stage would not
        // read it.
        let bind_group = self.create_combine_bind_group(
            device,
            source,
            destination.clone(),
            first_window,
            aux_w.clone(),
            aux_nw.clone(),
        );
        pass.set_pipeline(&self.combine_last.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(self.combine_last.workgroups, frames, 1);
    }

    fn create_plain_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
        window: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr reassigned bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(destination),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.twiddles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_combine_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
        window: &wgpu::Buffer,
        aux_w: wgpu::BufferBinding<'_>,
        aux_nw: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr reassigned combine bind group"),
            layout: &self.combine_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(destination),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.twiddles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(aux_w),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(aux_nw),
                },
            ],
        })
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

impl ReassignedSpectrogram<f32> {
    /// Build a reassigned spectrogram processor for complex `f32` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::F32_INPUT)
    }
}

impl ReassignedSpectrogram<i8> {
    /// Build a reassigned spectrogram processor for complex `i8` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::I8_INPUT)
    }
}

impl ReassignedSpectrogram<i16> {
    /// Build a reassigned spectrogram processor for complex `i16` input.
    ///
    /// Each sample component is converted to `f32` and divided by `full_scale`.
    /// `full_scale` must be finite and greater than zero. `chunk_size` must be
    /// a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize, full_scale: f32) -> Result<Self> {
        Self::build(device, chunk_size, shared::i16_input(full_scale)?)
    }
}

/// Bytes in one spectrum of `input_chunks` chunks.
fn spectrum_bytes(input_chunks: u64, chunk_size: u64) -> u64 {
    input_chunks
        .saturating_mul(2)
        .saturating_mul(chunk_size)
        .saturating_mul(COMPLEX_F32_BYTES)
}

/// Bytes in the cell buffer of `input_chunks` chunks.
fn cell_bytes(input_chunks: u64, chunk_size: u64) -> u64 {
    input_chunks
        .saturating_mul(2)
        .saturating_mul(chunk_size)
        .saturating_mul(3 * 4)
}

/// WGSL that writes the reassigned cells into points and computes the
/// neighborhood confidence.
///
/// The first binding holds `[power, time, frequency]` per cell; the second
/// holds `[x, y, power, confidence]` per point. One invocation owns one cell,
/// so no read-modify-write races occur.
fn confidence_shader(chunk_size: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> cells: array<f32>;
@group(0) @binding(1) var<storage, read_write> points: array<f32>;

const N: u32 = {chunk_size}u;
const RIDGE: f32 = {ridge}f;
const PRIOR_VARIANCE: f32 = {prior_variance}f;
const PRIOR_WEIGHT: f32 = {prior_weight}f;
const INCOHERENCE_VARIANCE: f32 = {incoherence}f;
const PRIOR_PROBABILITY: f32 = {prior_probability}f;
const MIN_WEIGHT: f32 = 1.0e-30;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {{
    let cell_count = arrayLength(&cells) / 3u;
    let frames = cell_count / N;
    let index = (workgroup.y * groups.x + workgroup.x) * {workgroup_size}u + local_index;
    if (index >= cell_count) {{
        return;
    }}
    let row = index / N;
    let col = index % N;
    let time_scale = 2.0 / f32(N);

    // Gather the eight neighbors. Zero-power cells contribute nothing, so
    // they are missing observations rather than zero-valued ones.
    var sum_w = 0.0;
    var count = 0u;
    var s_u = 0.0;
    var s_v = 0.0;
    var s_uu = 0.0;
    var s_uv = 0.0;
    var s_vv = 0.0;
    var b_t0 = 0.0;
    var b_t1 = 0.0;
    var b_t2 = 0.0;
    var b_f0 = 0.0;
    var b_f1 = 0.0;
    var b_f2 = 0.0;

    for (var k = 0u; k < 9u; k = k + 1u) {{
        if (k == 4u) {{
            continue;
        }}
        let dr = i32(k / 3u) - 1;
        let dc = i32(k % 3u) - 1;
        let nr = i32(row) + dr;
        let nc = i32(col) + dc;
        if (nr < 0 || nr >= i32(frames) || nc < 0 || nc >= i32(N)) {{
            continue;
        }}
        let neighbor = u32(nr) * N + u32(nc);
        let weight = cells[neighbor * 3u];
        if (weight <= 0.0) {{
            continue;
        }}
        let u = f32(dr);
        let v = f32(dc);
        let t = cells[neighbor * 3u + 1u] * time_scale;
        let f = cells[neighbor * 3u + 2u];
        sum_w = sum_w + weight;
        count = count + 1u;
        s_u = s_u + weight * u;
        s_v = s_v + weight * v;
        s_uu = s_uu + weight * u * u;
        s_uv = s_uv + weight * u * v;
        s_vv = s_vv + weight * v * v;
        b_t0 = b_t0 + weight * t;
        b_t1 = b_t1 + weight * u * t;
        b_t2 = b_t2 + weight * v * t;
        b_f0 = b_f0 + weight * f;
        b_f1 = b_f1 + weight * u * f;
        b_f2 = b_f2 + weight * v * f;
    }}

    let center_power = cells[index * 3u];
    var confidence = PRIOR_PROBABILITY;
    if (count > 0u && sum_w > MIN_WEIGHT) {{
        if (center_power > 0.0) {{
            let inv_w = 1.0 / sum_w;
            let a00 = 1.0 + RIDGE;
            let a01 = s_u * inv_w;
            let a02 = s_v * inv_w;
            let a11 = s_uu * inv_w + RIDGE;
            let a12 = s_uv * inv_w;
            let a22 = s_vv * inv_w + RIDGE;

            // Adjugate of the symmetric normal matrix.
            let c00 = a11 * a22 - a12 * a12;
            let c01 = a02 * a12 - a01 * a22;
            let c02 = a01 * a12 - a02 * a11;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = a01 * a02 - a00 * a12;
            let c22 = a00 * a11 - a01 * a01;
            let det = a00 * c00 + a01 * c01 + a02 * c02;
            let inv_det = 1.0 / det;

            let bt0 = b_t0 * inv_w;
            let bt1 = b_t1 * inv_w;
            let bt2 = b_t2 * inv_w;
            let bf0 = b_f0 * inv_w;
            let bf1 = b_f1 * inv_w;
            let bf2 = b_f2 * inv_w;

            let beta_t0 = (c00 * bt0 + c01 * bt1 + c02 * bt2) * inv_det;
            let beta_t1 = (c01 * bt0 + c11 * bt1 + c12 * bt2) * inv_det;
            let beta_t2 = (c02 * bt0 + c12 * bt1 + c22 * bt2) * inv_det;
            let beta_f0 = (c00 * bf0 + c01 * bf1 + c02 * bf2) * inv_det;
            let beta_f1 = (c01 * bf0 + c11 * bf1 + c12 * bf2) * inv_det;
            let beta_f2 = (c02 * bf0 + c12 * bf1 + c22 * bf2) * inv_det;
            let inv00 = c00 * inv_det;

            // Weighted residual variance for each axis.
            var ss_t = 0.0;
            var ss_f = 0.0;
            for (var j = 0u; j < 9u; j = j + 1u) {{
                if (j == 4u) {{
                    continue;
                }}
                let dr = i32(j / 3u) - 1;
                let dc = i32(j % 3u) - 1;
                let nr = i32(row) + dr;
                let nc = i32(col) + dc;
                if (nr < 0 || nr >= i32(frames) || nc < 0 || nc >= i32(N)) {{
                    continue;
                }}
                let neighbor = u32(nr) * N + u32(nc);
                let weight = cells[neighbor * 3u];
                if (weight <= 0.0) {{
                    continue;
                }}
                let u = f32(dr);
                let v = f32(dc);
                let q = weight * inv_w;
                let rt = cells[neighbor * 3u + 1u] * time_scale
                    - (beta_t0 + beta_t1 * u + beta_t2 * v);
                let rf = cells[neighbor * 3u + 2u]
                    - (beta_f0 + beta_f1 * u + beta_f2 * v);
                ss_t = ss_t + q * rt * rt;
                ss_f = ss_f + q * rf * rf;
            }}

            let dof = max(f32(count) - 3.0, 0.0);
            let sigma_t = (ss_t + PRIOR_WEIGHT * PRIOR_VARIANCE) / (dof + PRIOR_WEIGHT);
            let sigma_f = (ss_f + PRIOR_WEIGHT * PRIOR_VARIANCE) / (dof + PRIOR_WEIGHT);
            let variance_t = max(sigma_t * inv00, 1.0e-12);
            let variance_f = max(sigma_f * inv00, 1.0e-12);

            let center_t = cells[index * 3u + 1u] * time_scale;
            let center_f = cells[index * 3u + 2u];
            let residual_t = center_t - beta_t0;
            let residual_f = center_f - beta_f0;

            let log_ratio = 0.5 * log(
                (variance_t + INCOHERENCE_VARIANCE) * (variance_f + INCOHERENCE_VARIANCE)
                    / (variance_t * variance_f),
            ) - 0.5 * (
                residual_t * residual_t * (1.0 / variance_t - 1.0 / (variance_t + INCOHERENCE_VARIANCE))
                + residual_f * residual_f * (1.0 / variance_f - 1.0 / (variance_f + INCOHERENCE_VARIANCE))
            );
            let logit = log(PRIOR_PROBABILITY / (1.0 - PRIOR_PROBABILITY)) + log_ratio;
            let posterior = 1.0 / (1.0 + exp(-clamp(logit, -60.0, 60.0)));
            confidence = posterior;
        }} else {{
            confidence = 0.0;
        }}
    }}

    let base = index * 4u;
    points[base] = f32(col) + cells[index * 3u + 2u];
    points[base + 1u] = f32(row) + cells[index * 3u + 1u] * time_scale;
    points[base + 2u] = center_power;
    points[base + 3u] = confidence;
}}
"#,
        chunk_size = chunk_size,
        ridge = PLANE_RIDGE,
        prior_variance = PRIOR_VARIANCE,
        prior_weight = PRIOR_WEIGHT,
        incoherence = INCOHERENCE_VARIANCE,
        prior_probability = PRIOR_PROBABILITY,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "reassigned shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "reassigned shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn confidence_dispatch_counts_workgroups_not_cells() {
        let maximum = 65_535;
        // 2 * 128 * 1024 cells = 4096 workgroups of 64 invocations.
        assert_eq!(
            confidence_dispatch(2 * 128 * 1024, maximum).unwrap(),
            (4096, 1)
        );
        assert_eq!(confidence_dispatch(1, maximum).unwrap(), (1, 1));
        assert_eq!(confidence_dispatch(64, maximum).unwrap(), (1, 1));
        assert_eq!(confidence_dispatch(65, maximum).unwrap(), (2, 1));
    }

    #[test]
    fn confidence_dispatch_rejects_a_wrapped_padded_index() {
        // ceil(u32::MAX / 64) * 64 is u32::MAX + 1, which wraps the shader's
        // linearized index.
        let error = confidence_dispatch(u64::from(u32::MAX), 65_535).unwrap_err();
        assert!(matches!(
            error,
            Error::AddressOverflow {
                what: "sample index"
            }
        ));
    }

    #[test]
    fn every_generated_shader_validates() {
        let i16_input = shared::i16_input(2048.0).unwrap();
        for log2 in 1..=12u32 {
            let chunk = 1u32 << log2;
            let plan = FftPlan::new(chunk).unwrap();
            let count = plan.stages().len();

            for (index, stage) in plan.stages().iter().enumerate() {
                for input in [shared::F32_INPUT, shared::I8_INPUT, i16_input] {
                    validate(&shared::stage_shader(
                        chunk,
                        WORKGROUP_SIZE,
                        index,
                        count,
                        stage,
                        input,
                        PLAIN_STORE,
                        PLAIN_STORE_FN,
                    ));
                }
            }

            for input in [shared::F32_INPUT, shared::I8_INPUT, i16_input] {
                validate(&shared::stage_shader(
                    chunk,
                    WORKGROUP_SIZE,
                    count - 1,
                    count,
                    &plan.stages()[count - 1],
                    input,
                    REASSIGNED_STORE_DEFINITION,
                    "store_reassigned",
                ));
                validate(&shared::state_shader(chunk, WORKGROUP_SIZE, input));
            }
            validate(&confidence_shader(chunk));
        }
    }
}
