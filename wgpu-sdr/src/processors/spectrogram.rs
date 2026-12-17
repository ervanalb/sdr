//! Power spectrogram processor.
//!
//! [`Spectrogram`] turns a stream of complex samples into overlapping,
//! windowed power spectra. Its framing, input normalization, overlap state,
//! windowing, and FFT are identical to [`Stft`](super::Stft); the difference is
//! that each complex spectral sample is reduced to its squared magnitude, so
//! the output is a dense array of real powers instead of complex spectra.
//!
//! Complex `i8` input (two bytes per sample, interleaved) is divided by 128,
//! so it is normalized to `[-1, 1)`; complex `i16` input (four bytes per
//! sample, interleaved) is divided by a construction-time `full_scale`; and
//! complex `f32` input passes through unchanged.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{Spectrogram, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! let mut spectrogram = Spectrogram::<f32>::new(device, 1024)?;
//! let chunks = input.size() / spectrogram.chunk_bytes();
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("spectrogram output"),
//!     size: spectrogram.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! // The FFT stages ping-pong through two distinct scratch buffers.
//! let scratch_size = spectrogram.scratch_size(chunks);
//! let scratch: Vec<wgpu::Buffer> = (0..2)
//!     .map(|_| {
//!         device.create_buffer(&wgpu::BufferDescriptor {
//!             label: Some("spectrogram scratch"),
//!             size: scratch_size,
//!             usage: wgpu::BufferUsages::STORAGE,
//!             mapped_at_creation: false,
//!         })
//!     })
//!     .collect();
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! spectrogram.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
//!     [scratch[0].slice(..), scratch[1].slice(..)],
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
//! use wgpu_sdr::{Spectrogram, TypedBufferSlice};
//!
//! # fn run_i16(device: &wgpu::Device, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // Complex i16 input occupies four bytes per sample and is divided by
//! // `full_scale` before the transform.
//! let mut spectrogram = Spectrogram::<i16>::new(device, 1024, 32768.0)?;
//! let chunks = input.size() / spectrogram.chunk_bytes();
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("spectrogram output"),
//!     size: spectrogram.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let scratch_size = spectrogram.scratch_size(chunks);
//! let scratch: Vec<wgpu::Buffer> = (0..2)
//!     .map(|_| {
//!         device.create_buffer(&wgpu::BufferDescriptor {
//!             label: Some("spectrogram scratch"),
//!             size: scratch_size,
//!             usage: wgpu::BufferUsages::STORAGE,
//!             mapped_at_creation: false,
//!         })
//!     })
//!     .collect();
//! let mut encoder = device.create_command_encoder(&Default::default());
//! spectrogram.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
//!     [scratch[0].slice(..), scratch[1].slice(..)],
//!     &mut encoder,
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Definition
//!
//! Framing, the periodic Hann window, the DC-centered bin layout, and the
//! `1 / N` scale are exactly those of [`Stft`](super::Stft). For each output
//! cell, with `X_w[k]` the windowed and scaled spectrum,
//!
//! ```text
//! power = abs(X_w[k])^2
//! ```
//!
//! The output is plain `f32`: no logarithm, fixed-point encoding, or clamping
//! is applied.
//!
//! # Frames and state
//!
//! Framing and overlap state are identical to [`Stft`](super::Stft): `N` input
//! chunks produce `2 * N` output frames, and the second half of the last chunk
//! is retained for the next call. Call [`Spectrogram::reset_state`] to start a
//! new stream.
//!
//! # Output layout
//!
//! Output frames are packed back-to-back, each `chunk_size` powers in the same
//! DC-centered bin order as [`Stft`](super::Stft). Frame `f`, bin `m` therefore
//! lives at `f * chunk_size + m` `f32`s into the output slice.
//!
//! # Buffer contract
//!
//! For `n` input chunks, with `sample_bytes` equal to `2` for `i8` input, `4`
//! for `i16` input, and `8` for `f32` input:
//!
//! | buffer  | shape                    | bytes                                   |
//! |---------|--------------------------|-----------------------------------------|
//! | input   | `[n, chunk_size, 1]`     | `n * chunk_size * sample_bytes`         |
//! | output  | `[2 * n, chunk_size, 1]` | `2 * n * chunk_size * 4`                |
//! | scratch | two distinct buffers     | each [`Spectrogram::scratch_size`]`(n)` |
//!
//! All underlying buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE)
//! usage. The two scratch buffers must not alias one another. Only stages
//! before the last write to scratch, so a single-stage plan (chunk sizes 2 and
//! 4) leaves it unused.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, InputKind, WORKGROUP_SIZE};

/// Bytes per `f32` output cell.
const POWER_BYTES: u64 = core::mem::size_of::<f32>() as u64;

/// WGSL fragment that reduces an FFT output sample to its squared magnitude
/// and writes it in the DC-centered bin layout.
///
/// The FFT's unscaled output is scaled by `1 / N` here, matching the
/// [`Stft`](super::Stft) store.
const POWER_STORE_DEFINITION: &str = r#"
fn store_power(frame: u32, index: u32, value: vec2<f32>) {
    let shifted = (index + (N >> 1u)) & (N - 1u);
    let base = frame * N + shifted;
    let inverse_n = 1.0 / f32(N);
    dst[base] = (value.x * value.x + value.y * value.y) * inverse_n * inverse_n;
}
"#;

/// The name of the power store function.
const POWER_STORE_FN: &str = "store_power";

/// A power spectrogram processor.
///
/// `T` is the input scalar type: `f32`, `i8`, or `i16`. Input buffers hold
/// [`Complex<T>`] samples; output buffers hold `f32` powers. Use
/// `Spectrogram::<f32>::new`, `Spectrogram::<i8>::new`, or
/// `Spectrogram::<i16>::new` (which also takes a `full_scale` normalization
/// divisor).
///
/// See the [module documentation](self) for the definition, an example, and
/// the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct Spectrogram<T> {
    chunk_size: u32,
    chunk_bytes: u64,
    window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    stages: Vec<shared::StagePipeline>,
    state_pipeline: wgpu::ComputePipeline,
    /// Workgroups in the state-update dispatch (fixed by the chunk size).
    state_workgroups: u32,
    /// Required alignment of caller slice offsets for storage bindings.
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

/// Device pipelines shared by every [`Spectrogram`] with the same chunk size
/// and input type.
///
/// Building the FFT stage and state-update pipelines compiles their shaders.
/// A caller that runs several streams at one settings combination builds these
/// once and passes them to [`Spectrogram::<f32>::with_pipelines`],
/// [`Spectrogram::<i8>::with_pipelines`], or
/// [`Spectrogram::<i16>::with_pipelines`] for each instance. For `i16`
/// pipelines, the normalization `full_scale` is baked into the shared
/// pipelines. Each [`Spectrogram`] still owns its window, twiddle, and
/// overlap-state buffers, so instances remain independent.
#[derive(Debug)]
pub struct SpectrogramPipelines<T> {
    chunk_size: u32,
    input_sample_bytes: u64,
    window: Vec<f32>,
    twiddles: Vec<f32>,
    bind_group_layout: wgpu::BindGroupLayout,
    stages: Vec<shared::StagePipeline>,
    state_pipeline: wgpu::ComputePipeline,
    state_workgroups: u32,
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

impl<T> SpectrogramPipelines<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let (chunk_size, plan) = shared::plan(chunk_size)?;
        let limits = shared::device_limits(device, &plan, chunk_size)?;

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr spectrogram bind group layout",
            &[read, write, read, read, write],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr spectrogram pipeline layout",
            &bind_group_layout,
        );

        let stages = shared::build_stage_pipelines(
            device,
            &pipeline_layout,
            &plan,
            chunk_size,
            input,
            POWER_STORE_DEFINITION,
            POWER_STORE_FN,
            "wgpu-sdr spectrogram",
        );

        let state_pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &shared::state_shader(chunk_size, WORKGROUP_SIZE, input),
            "wgpu-sdr spectrogram state update",
        );

        Ok(Self {
            chunk_size,
            input_sample_bytes: input.sample_bytes,
            window: shared::hann_window(chunk_size),
            twiddles: plan.twiddles().to_vec(),
            bind_group_layout,
            stages,
            state_pipeline,
            state_workgroups: limits.state_workgroups,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
            _input: PhantomData,
        })
    }
}

impl<T> Spectrogram<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let pipelines = SpectrogramPipelines::build(device, chunk_size, input)?;
        Self::from_pipelines(device, chunk_size, &pipelines)
    }

    fn from_pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
        pipelines: &SpectrogramPipelines<T>,
    ) -> Result<Self> {
        if chunk_size != pipelines.chunk_size as usize {
            return Err(Error::InvalidParameter {
                name: "chunk_size",
                reason: "must match the shared pipelines' chunk size",
            });
        }
        let window_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr spectrogram window",
            bytemuck::cast_slice(&pipelines.window),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddle_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr spectrogram twiddles",
            bytemuck::cast_slice(&pipelines.twiddles),
            wgpu::BufferUsages::STORAGE,
        );
        let state_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr spectrogram overlap state",
            &vec![0u8; chunk_size * 4],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        Ok(Self {
            chunk_size: pipelines.chunk_size,
            chunk_bytes: u64::from(pipelines.chunk_size) * pipelines.input_sample_bytes,
            window: window_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            bind_group_layout: pipelines.bind_group_layout.clone(),
            stages: pipelines.stages.clone(),
            state_pipeline: pipelines.state_pipeline.clone(),
            state_workgroups: pipelines.state_workgroups,
            buffer_alignment: pipelines.buffer_alignment,
            max_frames: pipelines.max_frames,
            max_binding_size: pipelines.max_binding_size,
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
            .saturating_mul(POWER_BYTES)
    }

    /// Scratch bytes required for **each** of the two scratch buffers.
    ///
    /// FFT stages before the last ping-pong between the two buffers, so they
    /// must be distinct. The last stage writes directly to the caller's
    /// output; a single-stage plan (chunk sizes 2 and 4) leaves scratch
    /// unused. Scratch is never read before being written and is dead after a
    /// call.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        spectrum_bytes(input_chunks, u64::from(self.chunk_size))
    }

    /// Bytes held in processor-owned buffers.
    ///
    /// This covers the Hann window, the FFT twiddle table, and the streaming
    /// overlap state. The count is fixed by the chunk size and does not grow
    /// with the number of encoded slices.
    pub fn internal_buffer_bytes(&self) -> u64 {
        self.window
            .size()
            .saturating_add(self.twiddles.size())
            .saturating_add(self.state.size())
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Spectrogram::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the spectrogram into `encoder`.
    ///
    /// `input` is a typed slice of complex samples in the processor's input
    /// format, shaped `[chunks, chunk_size, 1]`. `output` is a typed slice of
    /// `f32` powers, shaped `[2 * chunks, chunk_size, 1]` (see the
    /// [module documentation](self) for the power definition). `scratch` holds
    /// two distinct raw slices of FFT work buffers, each at least
    /// [`Self::scratch_size`] bytes. All underlying buffers must be created
    /// with [`wgpu::BufferUsages::STORAGE`].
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
        scratch: [wgpu::BufferSlice<'_>; 2],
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
        if output_shape != [frames, chunk_samples, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[2 * chunks, chunk_size, 1]",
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
        let spectrum_bytes =
            cells
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "spectrum byte length",
                })?;
        let output_bytes = cells
            .checked_mul(POWER_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;
        let scratch_names = ["scratch[0]", "scratch[1]"];
        for (index, slice) in scratch.iter().enumerate() {
            for other in &scratch[..index] {
                if slice.buffer() == other.buffer() {
                    return Err(Error::ScratchBuffersAlias);
                }
            }
            let name = scratch_names[index];
            self.check_bindable(name, slice, spectrum_bytes)?;
            if slice.size() < spectrum_bytes {
                return Err(Error::BufferSliceTooSmall {
                    name,
                    required: spectrum_bytes,
                    actual: slice.size(),
                });
            }
        }

        // The intermediate complex stages index up to twice the cell count.
        let max_index = cells.checked_mul(2).ok_or(Error::AddressOverflow {
            what: "sample index",
        })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let input_binding = shared::bind_slice(&input, input_bytes);
        let output_binding = shared::bind_slice(&output, output_bytes);
        let work = [
            shared::bind_slice(&scratch[0], spectrum_bytes),
            shared::bind_slice(&scratch[1], spectrum_bytes),
        ];

        let last = self.stages.len() - 1;
        let mut bind_groups = Vec::with_capacity(self.stages.len());
        let mut source = input_binding.clone();
        for (index, _stage) in self.stages.iter().enumerate() {
            let destination = if index == last {
                output_binding.clone()
            } else {
                work[index % 2].clone()
            };
            bind_groups.push(self.create_bind_group(device, source.clone(), destination.clone()));
            source = destination;
        }

        let state_bind_group = self.create_bind_group(device, input_binding, work[0].clone());

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr spectrogram"),
                timestamp_writes: None,
            });
            for (stage, bind_group) in self.stages.iter().zip(&bind_groups) {
                pass.set_pipeline(&stage.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(stage.workgroups, frames as u32, 1);
            }

            // Save the second half of the last chunk for the next call.
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }

        Ok(())
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr spectrogram bind group"),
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
                    resource: self.window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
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

impl Spectrogram<f32> {
    /// Build a spectrogram processor for complex `f32` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::F32_INPUT)
    }

    /// Build the pipelines shared by every `f32` spectrogram with this chunk
    /// size.
    pub fn pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
    ) -> Result<SpectrogramPipelines<f32>> {
        SpectrogramPipelines::build(device, chunk_size, shared::F32_INPUT)
    }

    /// Build a spectrogram around device pipelines from [`Self::pipelines`].
    ///
    /// `chunk_size` must equal the pipelines' chunk size. The instance owns
    /// its own window, twiddle, and overlap-state buffers.
    pub fn with_pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
        pipelines: &SpectrogramPipelines<f32>,
    ) -> Result<Self> {
        Self::from_pipelines(device, chunk_size, pipelines)
    }
}

impl Spectrogram<i8> {
    /// Build a spectrogram processor for complex `i8` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::I8_INPUT)
    }

    /// Build the pipelines shared by every `i8` spectrogram with this chunk
    /// size.
    pub fn pipelines(device: &wgpu::Device, chunk_size: usize) -> Result<SpectrogramPipelines<i8>> {
        SpectrogramPipelines::build(device, chunk_size, shared::I8_INPUT)
    }

    /// Build a spectrogram around device pipelines from [`Self::pipelines`].
    ///
    /// `chunk_size` must equal the pipelines' chunk size. The instance owns
    /// its own window, twiddle, and overlap-state buffers.
    pub fn with_pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
        pipelines: &SpectrogramPipelines<i8>,
    ) -> Result<Self> {
        Self::from_pipelines(device, chunk_size, pipelines)
    }
}

impl Spectrogram<i16> {
    /// Build a spectrogram processor for complex `i16` input.
    ///
    /// Each sample component is converted to `f32` and divided by `full_scale`.
    /// `full_scale` must be finite and greater than zero. `chunk_size` must be
    /// a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize, full_scale: f32) -> Result<Self> {
        Self::build(device, chunk_size, shared::i16_input(full_scale)?)
    }

    /// Build the pipelines shared by every `i16` spectrogram with this chunk
    /// size and `full_scale`.
    ///
    /// `full_scale` must be finite and greater than zero. It is baked into the
    /// shared pipeline shaders.
    pub fn pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
        full_scale: f32,
    ) -> Result<SpectrogramPipelines<i16>> {
        SpectrogramPipelines::build(device, chunk_size, shared::i16_input(full_scale)?)
    }

    /// Build a spectrogram around device pipelines from [`Self::pipelines`].
    ///
    /// `chunk_size` must equal the pipelines' chunk size. The instance owns
    /// its own window, twiddle, and overlap-state buffers; the input bytes and
    /// `full_scale` normalization come from the shared pipelines.
    pub fn with_pipelines(
        device: &wgpu::Device,
        chunk_size: usize,
        pipelines: &SpectrogramPipelines<i16>,
    ) -> Result<Self> {
        Self::from_pipelines(device, chunk_size, pipelines)
    }
}

/// Bytes in one spectrum of `input_chunks` chunks.
fn spectrum_bytes(input_chunks: u64, chunk_size: u64) -> u64 {
    input_chunks
        .saturating_mul(2)
        .saturating_mul(chunk_size)
        .saturating_mul(COMPLEX_F32_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "spectrogram shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "spectrogram shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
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
                        POWER_STORE_DEFINITION,
                        POWER_STORE_FN,
                    ));
                }
            }
            for input in [shared::F32_INPUT, shared::I8_INPUT, i16_input] {
                validate(&shared::state_shader(chunk, WORKGROUP_SIZE, input));
            }
        }
    }
}
