//! Short-time Fourier transform stage.
//!
//! [`Stft`] turns a stream of complex samples into overlapping, windowed,
//! DC-centered spectra. It is generic over the input sample format: complex
//! `i8` samples (two bytes per sample, interleaved) are divided by 128 and
//! thus normalized to `[-1, 1)`, complex `i16` samples (four bytes per
//! sample, interleaved) are divided by a construction-time `full_scale`, and
//! complex `f32` samples pass through unchanged. Output is always complex
//! `f32`.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{Stft, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! // A 1024-point transform over complex f32 input.
//! let mut stft = Stft::<f32>::new(device, 1024)?;
//! let chunks = input.size() / stft.chunk_bytes();
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft output"),
//!     size: stft.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft scratch"),
//!     size: stft.scratch_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! stft.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
//!     scratch.slice(..),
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
//! use sdr::{Stft, TypedBufferSlice};
//!
//! # fn run_i16(device: &wgpu::Device, input: wgpu::Buffer) -> sdr::Result<()> {
//! // Complex i16 input occupies four bytes per sample and is divided by
//! // `full_scale` before the transform.
//! let mut stft = Stft::<i16>::new(device, 1024, 32768.0)?;
//! let chunks = input.size() / stft.chunk_bytes();
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft output"),
//!     size: stft.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft scratch"),
//!     size: stft.scratch_size(chunks).max(4),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! stft.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
//!     scratch.slice(..),
//!     &mut encoder,
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! # Frames
//!
//! The transform processes the input in contiguous *chunks* of `chunk_size`
//! samples. Chunks overlap by 50%, with the first frame implicitly prefixed by
//! silence. For `N` input chunks the stage emits exactly `2 * N` output
//! frames:
//!
//! ```text
//! input:    A B | C D
//! frames:  0 A | A B | B C | C D
//! ```
//!
//! (Here `A`, `B`, ... are half-chunks.) The second half of the last input
//! chunk is kept in a persistent state buffer, so a subsequent call on the
//! next part of the stream continues the overlap rather than restarting from
//! silence. Call [`Stft::reset_state`] to begin a new stream.
//!
//! Power-of-two chunk sizes run the Stockham FFT directly. Arbitrary chunk
//! sizes (at least 2) use Bluestein's algorithm with the same framing, window,
//! DC-centered bin layout, and output scaling; because `N` is not a power of
//! two the bin shift uses a modulo rather than a bit mask.
//!
//! A stage instance tracks exactly one stream. Interleaving calls for
//! independent streams on one instance would mix their overlap state, so use
//! one instance per stream.
//!
//! Every frame is multiplied by the periodic Hann window
//! `w[n] = 0.5 - 0.5 cos(2 pi n / chunk_size)`, transformed with the in-house
//! Stockham FFT (see [`crate::fft`]), shifted so that DC is in the center bin,
//! and scaled by `1 / chunk_size`.
//!
//! # Fusion
//!
//! The pipeline has no standalone windowing, shifting, or scaling passes. The
//! first FFT stage reads the input through a fused overlap-assembly and Hann
//! window function, and the last stage writes through a fused frequency-shift
//! and scale function. Intermediate stages simply ping-pong between the
//! caller's scratch and output buffers.
//!
//! # Output layout
//!
//! Output frames are packed back-to-back, each `chunk_size` complex `f32`
//! samples in interleaved `[re, im, ...]` order. Frame `f`, bin `k` therefore
//! lives at `(f * chunk_size + k) * 2` `f32`s into the output slice.
//!
//! # Buffer contract
//!
//! For `n` input chunks, with `sample_bytes` equal to `2` for `i8` input, `4`
//! for `i16` input, and `8` for `f32` input:
//!
//! | buffer  | shape                   | bytes                                            |
//! |---------|-------------------------|--------------------------------------------------|
//! | input   | `[n, chunk_size, 1]`    | `n * chunk_size * sample_bytes`                  |
//! | output  | `[2 * n, chunk_size, 1]`| `2 * n * chunk_size * 8`                         |
//! | scratch | raw                     | [`Stft::scratch_size`]`(n)` (zero for sizes 2, 4)|
//!
//! All underlying buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE)
//! usage. Only the region described by each typed slice's shape is used, so
//! backing buffers may be larger.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::fft::{BluesteinPlan, FftDirection};
use crate::kernels::CMUL_WGSL;
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, InputKind, SHIFTED_STORE_DEFINITION, WORKGROUP_SIZE};

/// A complex short-time Fourier transform stage.
///
/// `T` is the input scalar type: `f32`, `i8`, or `i16`. Input buffers hold
/// [`Complex<T>`] samples; output buffers always hold `Complex<f32>`. Use
/// `Stft::<f32>::new`, `Stft::<i8>::new`, or `Stft::<i16>::new` (which also
/// takes a `full_scale` normalization divisor).
///
/// See the [module documentation](self) for the transform's definition, an
/// example, and the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct Stft<T> {
    chunk_size: u32,
    chunk_bytes: u64,
    window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    stages: Vec<StftStage>,
    state_pipeline: wgpu::ComputePipeline,
    /// Workgroups in the state-update dispatch (fixed by the chunk size).
    state_workgroups: u32,
    /// Validation limits for caller buffer slices.
    bind: shared::BindLimits,
    max_frames: u32,
    /// Arbitrary-length (non-power-of-two) Bluestein pipeline.
    bluestein: Option<BluesteinStft>,
    _input: PhantomData<T>,
}

#[derive(Debug)]
struct BluesteinStft {
    padded: u32,
    pre_chirp: wgpu::Buffer,
    post_chirp: wgpu::Buffer,
    kernel_fft: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    prepare_layout: wgpu::BindGroupLayout,
    prepare_pipeline: wgpu::ComputePipeline,
    prepare_workgroups: u32,
    fft_layout: wgpu::BindGroupLayout,
    fft_stages: Vec<shared::StagePipeline>,
    multiply_layout: wgpu::BindGroupLayout,
    multiply_pipeline: wgpu::ComputePipeline,
    multiply_workgroups: u32,
    postprocess_layout: wgpu::BindGroupLayout,
    postprocess_pipeline: wgpu::ComputePipeline,
    postprocess_workgroups: u32,
}

#[derive(Debug)]
struct StftStage {
    pipeline: wgpu::ComputePipeline,
    workgroups: u32,
    dest_is_output: bool,
}

impl<T> Stft<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let chunk_size = u32::try_from(chunk_size).map_err(|_| Error::InvalidChunkSize {
            chunk_size: chunk_size,
            minimum: 2,
        })?;
        if chunk_size < 2 {
            return Err(Error::InvalidChunkSize {
                chunk_size: chunk_size as usize,
                minimum: 2,
            });
        }

        // A periodic Hann window is the natural choice for overlapping STFT
        // frames: w[n] = 0.5 - 0.5*cos(2*pi*n/N).
        let window = shared::hann_window(chunk_size);
        let window_buffer = shared::storage_buffer(
            device,
            "stft window",
            bytemuck::cast_slice(&window),
            wgpu::BufferUsages::STORAGE,
        );
        let state_buffer = shared::storage_buffer(
            device,
            "stft overlap state",
            &vec![0u8; chunk_size as usize * 4],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "stft bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout =
            shared::create_pipeline_layout(device, "stft pipeline layout", &bind_group_layout);
        let state_source = shared::state_shader(chunk_size, WORKGROUP_SIZE, input);
        let state_pipeline =
            shared::create_pipeline(device, &pipeline_layout, &state_source, "stft state update");
        let state_workgroups = (chunk_size / 2).div_ceil(WORKGROUP_SIZE);

        if chunk_size.is_power_of_two() {
            let plan = crate::fft::FftPlan::new(chunk_size)?;
            let limits = shared::device_limits(device, &plan, chunk_size)?;
            let twiddle_buffer = shared::storage_buffer(
                device,
                "stft twiddles",
                bytemuck::cast_slice(plan.twiddles()),
                wgpu::BufferUsages::STORAGE,
            );
            let stage_count = plan.stages().len();
            let built = shared::build_stage_pipelines(
                device,
                &pipeline_layout,
                &plan,
                chunk_size,
                input,
                SHIFTED_STORE_DEFINITION,
                "store_shifted",
                "stft",
            );
            let stages = built
                .into_iter()
                .enumerate()
                .map(|(index, stage)| {
                    // Alternate destinations so that the last stage always lands
                    // in the caller's output buffer. The output buffer doubles as
                    // inter-stage storage when there is an odd number of stages.
                    StftStage {
                        pipeline: stage.pipeline,
                        workgroups: stage.workgroups,
                        dest_is_output: (stage_count - 1 - index) % 2 == 0,
                    }
                })
                .collect();

            return Ok(Self {
                chunk_size,
                chunk_bytes: u64::from(chunk_size) * input.sample_bytes,
                window: window_buffer,
                twiddles: twiddle_buffer,
                state: state_buffer,
                bind_group_layout,
                stages,
                state_pipeline,
                state_workgroups: limits.state_workgroups,
                bind: limits.bind,
                max_frames: limits.max_frames,
                bluestein: None,
                _input: PhantomData,
            });
        }

        let limits = shared::kernel_limits(device)?;
        let state_workgroups = state_workgroups.max(1);
        if state_workgroups > limits.max_workgroups {
            return Err(Error::ChunkTooLarge {
                chunk_size,
                workgroups: state_workgroups,
                workgroup_size: WORKGROUP_SIZE,
                maximum: limits.max_workgroups,
            });
        }
        let plan = BluesteinPlan::new(chunk_size as usize, FftDirection::Forward)?;
        let padded = plan.m();
        let prepare_workgroups = padded.div_ceil(WORKGROUP_SIZE);
        let multiply_workgroups = padded.div_ceil(WORKGROUP_SIZE);
        let postprocess_workgroups = chunk_size.div_ceil(WORKGROUP_SIZE);
        let fft_workgroups = plan
            .fft_plan()
            .stages()
            .iter()
            .map(|stage| (stage.groups(padded)).div_ceil(WORKGROUP_SIZE))
            .max()
            .unwrap_or(0);
        for workgroups in [
            prepare_workgroups,
            multiply_workgroups,
            postprocess_workgroups,
            fft_workgroups,
        ] {
            if workgroups > limits.max_workgroups {
                return Err(Error::ChunkTooLarge {
                    chunk_size,
                    workgroups,
                    workgroup_size: WORKGROUP_SIZE,
                    maximum: limits.max_workgroups,
                });
            }
        }
        let pre_chirp = shared::storage_buffer(
            device,
            "stft bluestein pre-chirp",
            bytemuck::cast_slice(plan.pre_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let post_chirp = shared::storage_buffer(
            device,
            "stft bluestein post-chirp",
            bytemuck::cast_slice(plan.post_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let kernel_fft = shared::storage_buffer(
            device,
            "stft bluestein kernel fft",
            bytemuck::cast_slice(plan.kernel_fft()),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddles = shared::storage_buffer(
            device,
            "stft bluestein twiddles",
            bytemuck::cast_slice(plan.fft_plan().twiddles()),
            wgpu::BufferUsages::STORAGE,
        );
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };

        let prepare_layout = shared::create_bind_group_layout(
            device,
            "stft bluestein prepare layout",
            &[read, read, read, read, write],
        );
        let prepare_pipeline_layout = shared::create_pipeline_layout(
            device,
            "stft bluestein prepare pipeline layout",
            &prepare_layout,
        );
        let prepare_source = bluestein_prepare_shader(chunk_size, padded, input);
        let prepare_pipeline = shared::create_pipeline(
            device,
            &prepare_pipeline_layout,
            &prepare_source,
            "stft bluestein prepare",
        );

        let fft_layout = shared::create_bind_group_layout(
            device,
            "stft bluestein fft layout",
            &[read, write, read],
        );
        let fft_pipeline_layout = shared::create_pipeline_layout(
            device,
            "stft bluestein fft pipeline layout",
            &fft_layout,
        );
        let fft_stages = shared::build_plain_stage_pipelines(
            device,
            &fft_pipeline_layout,
            plan.fft_plan(),
            padded,
            "stft bluestein fft",
        );

        let multiply_layout = shared::create_bind_group_layout(
            device,
            "stft bluestein multiply layout",
            &[read, read, write],
        );
        let multiply_pipeline_layout = shared::create_pipeline_layout(
            device,
            "stft bluestein multiply pipeline layout",
            &multiply_layout,
        );
        let multiply_pipeline = shared::create_pipeline(
            device,
            &multiply_pipeline_layout,
            &shared::bluestein_multiply_shader(padded, WORKGROUP_SIZE),
            "stft bluestein multiply",
        );

        let postprocess_layout = shared::create_bind_group_layout(
            device,
            "stft bluestein postprocess layout",
            &[read, read, write],
        );
        let postprocess_pipeline_layout = shared::create_pipeline_layout(
            device,
            "stft bluestein postprocess pipeline layout",
            &postprocess_layout,
        );
        let postprocess_pipeline = shared::create_pipeline(
            device,
            &postprocess_pipeline_layout,
            &bluestein_postprocess_shader(chunk_size, padded),
            "stft bluestein postprocess",
        );

        // The common twiddle buffer is only used by the state-update bind
        // group layout; provide a minimal allocation for that binding.
        let dummy_twiddles = shared::storage_buffer(
            device,
            "stft unused twiddles",
            &[0u8; 8],
            wgpu::BufferUsages::STORAGE,
        );

        Ok(Self {
            chunk_size,
            chunk_bytes: u64::from(chunk_size) * input.sample_bytes,
            window: window_buffer,
            twiddles: dummy_twiddles,
            state: state_buffer,
            bind_group_layout,
            stages: Vec::new(),
            state_pipeline,
            state_workgroups,
            bind: limits.bind,
            max_frames: limits.max_workgroups,
            bluestein: Some(BluesteinStft {
                padded,
                pre_chirp,
                post_chirp,
                kernel_fft,
                twiddles,
                prepare_layout,
                prepare_pipeline,
                prepare_workgroups,
                fft_layout,
                fft_stages,
                multiply_layout,
                multiply_pipeline,
                multiply_workgroups,
                postprocess_layout,
                postprocess_pipeline,
                postprocess_workgroups,
            }),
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
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Scratch bytes required to process `input_chunks` chunks of input.
    ///
    /// A single-stage power-of-two plan (chunk sizes 2 and 4) needs no scratch
    /// and returns zero. Arbitrary-length Bluestein plans return the workspace
    /// size `2 * chunks * padded_fft_length * 8`; scratch is never read before
    /// being written and is dead after a run, so it may be shared with other
    /// stages.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        if let Some(bluestein) = &self.bluestein {
            input_chunks
                .saturating_mul(2)
                .saturating_mul(u64::from(bluestein.padded))
                .saturating_mul(COMPLEX_F32_BYTES)
        } else if self.stages.len() <= 1 {
            0
        } else {
            self.output_size(input_chunks)
        }
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Stft::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the STFT into `encoder`.
    ///
    /// `input` is a typed slice of complex samples in the stage's input
    /// format, shaped `[chunks, chunk_size, 1]`. `output` is a typed slice of
    /// complex `f32` samples, shaped `[2 * chunks, chunk_size, 1]` (see the
    /// [module documentation](self) for the frame layout). `scratch` is a raw
    /// slice and must be at least [`Self::scratch_size`] bytes when the plan
    /// has more than one stage. All underlying buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`].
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
    /// `device` must be the device this stage was constructed with; it is
    /// used only to create the per-call bind groups and is not retained.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        scratch: wgpu::BufferSlice<'_>,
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

        // The typed-slice invariant guarantees that the backing slices hold at
        // least these many bytes, so the shapes are the only length contract.
        let input_bytes = chunks
            .checked_mul(self.chunk_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let required_output = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;
        if self.bluestein.is_some() {
            return self.encode_bluestein(
                device,
                &input,
                &output,
                scratch,
                encoder,
                chunks,
                frames,
                input_bytes,
                required_output,
            );
        }
        let use_scratch = self.stages.len() > 1;
        let required_scratch = self.scratch_size(chunks);

        self.bind.check("input", &input, input_bytes)?;
        self.bind.check("output", &output, required_output)?;
        if use_scratch {
            self.bind.check("scratch", &scratch, required_scratch)?;
            if scratch.size() < required_scratch {
                return Err(Error::BufferSliceTooSmall {
                    name: "scratch",
                    required: required_scratch,
                    actual: scratch.size(),
                });
            }
        }

        // Shader indices are relative to the bound slice, so the only 32-bit
        // limit is the total scalar count of the largest frame set.
        let max_index = frames
            .checked_mul(u64::from(self.chunk_size))
            .and_then(|count| count.checked_mul(2))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let bind_groups = self.build_bind_groups(
            device,
            &input,
            &output,
            &scratch,
            input_bytes,
            required_output,
        );
        let state_bind_group =
            self.build_state_bind_group(device, &input, &output, input_bytes, required_output);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stft"),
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

    #[allow(clippy::too_many_arguments)]
    fn encode_bluestein(
        &self,
        device: &wgpu::Device,
        input: &TypedBufferSlice<'_, Complex<T>>,
        output: &TypedBufferSlice<'_, Complex<f32>>,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
        chunks: u64,
        frames: u64,
        input_bytes: u64,
        output_bytes: u64,
    ) -> Result<()> {
        let bluestein = self.bluestein.as_ref().expect("bluestein plan");
        let rows = frames;
        let rows_u32 = u32::try_from(rows).map_err(|_| Error::AddressOverflow {
            what: "frame count",
        })?;
        let required_scratch = self.scratch_size(chunks);
        self.bind.check("scratch", &scratch, required_scratch)?;
        if scratch.size() < required_scratch {
            return Err(Error::BufferSliceTooSmall {
                name: "scratch",
                required: required_scratch,
                actual: scratch.size(),
            });
        }
        let max_index = rows
            .checked_mul(u64::from(bluestein.padded))
            .and_then(|count| count.checked_mul(2))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let internal = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stft bluestein workspace"),
            size: required_scratch,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let input_binding = shared::bind_slice(input, input_bytes);
        let output_binding = shared::bind_slice(output, output_bytes);
        let scratch_binding = shared::bind_slice(&scratch, required_scratch);
        let internal_slice = internal.slice(..);
        let internal_binding = shared::bind_slice(&internal_slice, required_scratch);

        let prepare = shared::create_bind_group(
            device,
            &bluestein.prepare_layout,
            "stft bluestein prepare",
            &[
                wgpu::BindingResource::Buffer(input_binding.clone()),
                self.state.as_entire_binding(),
                self.window.as_entire_binding(),
                bluestein.pre_chirp.as_entire_binding(),
                wgpu::BindingResource::Buffer(scratch_binding.clone()),
            ],
        );
        let buffers = [scratch_binding, internal_binding];
        let first_result = bluestein.fft_stages.len() % 2;
        let multiplied = 1 - first_result;
        let multiply = shared::create_bind_group(
            device,
            &bluestein.multiply_layout,
            "stft bluestein multiply",
            &[
                wgpu::BindingResource::Buffer(buffers[first_result].clone()),
                bluestein.kernel_fft.as_entire_binding(),
                wgpu::BindingResource::Buffer(buffers[multiplied].clone()),
            ],
        );
        let postprocess = shared::create_bind_group(
            device,
            &bluestein.postprocess_layout,
            "stft bluestein postprocess",
            &[
                wgpu::BindingResource::Buffer(buffers[1].clone()),
                bluestein.post_chirp.as_entire_binding(),
                wgpu::BindingResource::Buffer(output_binding.clone()),
            ],
        );
        let state_bind_group =
            self.create_bind_group_from_bindings(device, input_binding, output_binding);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stft bluestein"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&bluestein.prepare_pipeline);
            pass.set_bind_group(0, &prepare, &[]);
            pass.dispatch_workgroups(bluestein.prepare_workgroups, rows_u32, 1);

            shared::dispatch_fft_chain(
                &mut pass,
                device,
                &bluestein.fft_layout,
                &bluestein.twiddles,
                &bluestein.fft_stages,
                &buffers,
                0,
                rows_u32,
            );
            pass.set_pipeline(&bluestein.multiply_pipeline);
            pass.set_bind_group(0, &multiply, &[]);
            pass.dispatch_workgroups(bluestein.multiply_workgroups, rows_u32, 1);
            shared::dispatch_fft_chain(
                &mut pass,
                device,
                &bluestein.fft_layout,
                &bluestein.twiddles,
                &bluestein.fft_stages,
                &buffers,
                multiplied,
                rows_u32,
            );
            pass.set_pipeline(&bluestein.postprocess_pipeline);
            pass.set_bind_group(0, &postprocess, &[]);
            pass.dispatch_workgroups(bluestein.postprocess_workgroups, rows_u32, 1);

            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }
        Ok(())
    }

    fn create_bind_group_from_bindings(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        self.create_bind_group(device, source, destination)
    }

    fn build_bind_groups(
        &self,
        device: &wgpu::Device,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        scratch: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> Vec<wgpu::BindGroup> {
        let mut bind_groups = Vec::with_capacity(self.stages.len());
        let mut source = shared::bind_slice(input, input_size);
        for stage in &self.stages {
            let destination = if stage.dest_is_output {
                shared::bind_slice(output, dest_size)
            } else {
                shared::bind_slice(scratch, dest_size)
            };
            bind_groups.push(self.create_bind_group(device, source.clone(), destination.clone()));
            source = destination;
        }
        bind_groups
    }

    fn build_state_bind_group(
        &self,
        device: &wgpu::Device,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> wgpu::BindGroup {
        self.create_bind_group(
            device,
            shared::bind_slice(input, input_size),
            shared::bind_slice(output, dest_size),
        )
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stft bind group"),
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
}

fn bluestein_prepare_shader(chunk_size: u32, padded: u32, input: InputKind) -> String {
    let reader = input.reader_wgsl();
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: {src_type};
@group(0) @binding(1) var<storage, read> state: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> window: array<f32>;
@group(0) @binding(3) var<storage, read> pre_chirp: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> work: array<vec2<f32>>;

const N: u32 = {chunk_size}u;
const M: u32 = {padded}u;

{cmul}
{reader}
{frame_load}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= M) {{ return; }}
    let base = row * M;
    if (index < N) {{
        work[base + index] = cmul(load_frame(row, index), pre_chirp[index]);
    }} else {{
        work[base + index] = vec2<f32>(0.0, 0.0);
    }}
}}
"#,
        src_type = input.src_wgsl_type,
        chunk_size = chunk_size,
        padded = padded,
        cmul = CMUL_WGSL,
        reader = reader,
        frame_load = shared::FRAME_LOAD_DEFINITION,
        workgroup_size = WORKGROUP_SIZE,
    )
}

fn bluestein_postprocess_shader(chunk_size: u32, padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> result: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> post_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> output_spectrum: array<vec2<f32>>;

const N: u32 = {chunk_size}u;
const M: u32 = {padded}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= N) {{ return; }}
    let value = result[row * M + index];
    let sample = cmul(vec2<f32>(value.x, -value.y), post_chirp[index]) / f32(N);
    let shifted = (index + (N >> 1u)) % N;
    let base = row * N + shifted;
    output_spectrum[base] = sample;
}}
"#,
        chunk_size = chunk_size,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

impl Stft<f32> {
    /// Build an STFT stage for complex `f32` input.
    ///
    /// `chunk_size` must be at least 2. Power-of-two lengths use the direct
    /// Stockham path; other lengths use Bluestein's algorithm.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::F32_INPUT)
    }
}

impl Stft<i8> {
    /// Build an STFT stage for complex `i8` input.
    ///
    /// `chunk_size` must be at least 2; arbitrary lengths use Bluestein's
    /// algorithm.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::I8_INPUT)
    }
}

impl Stft<i16> {
    /// Build an STFT stage for complex `i16` input.
    ///
    /// Each sample component is converted to `f32` and divided by `full_scale`.
    /// `full_scale` must be finite and greater than zero. `chunk_size` must be
    /// at least 2; arbitrary lengths use Bluestein's algorithm.
    pub fn new(device: &wgpu::Device, chunk_size: usize, full_scale: f32) -> Result<Self> {
        Self::build(device, chunk_size, shared::i16_input(full_scale)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

    fn stft_stage(
        chunk: u32,
        index: usize,
        count: usize,
        stage: &crate::fft::FftStage,
        input: InputKind,
    ) -> String {
        shared::stage_shader(
            chunk,
            WORKGROUP_SIZE,
            index,
            count,
            stage,
            input,
            SHIFTED_STORE_DEFINITION,
            "store_shifted",
        )
    }

    #[test]
    fn every_generated_shader_validates() {
        let i16_inputs = [
            shared::i16_input(32768.0).unwrap(),
            shared::i16_input(3.25).unwrap(),
        ];
        for log2 in 1..=12u32 {
            let chunk = 1u32 << log2;
            let plan = FftPlan::new(chunk).unwrap();
            let count = plan.stages().len();

            for (index, stage) in plan.stages().iter().enumerate() {
                for input in [shared::F32_INPUT, shared::I8_INPUT, i16_inputs[0]] {
                    crate::stages::shared::validate_wgsl(&stft_stage(
                        chunk, index, count, stage, input,
                    ));
                }
                crate::stages::shared::validate_wgsl(&stft_stage(
                    chunk,
                    index,
                    count,
                    stage,
                    i16_inputs[1],
                ));
            }
            for input in [shared::F32_INPUT, shared::I8_INPUT, i16_inputs[0]] {
                crate::stages::shared::validate_wgsl(&shared::state_shader(
                    chunk,
                    WORKGROUP_SIZE,
                    input,
                ));
            }
            crate::stages::shared::validate_wgsl(&shared::state_shader(
                chunk,
                WORKGROUP_SIZE,
                i16_inputs[1],
            ));
        }
    }

    #[test]
    fn fusions_are_attached_to_the_right_stages() {
        let chunk = 256;
        let plan = FftPlan::new(chunk).unwrap();
        let stages = plan.stages();
        assert!(stages.len() > 2, "test needs at least three stages");

        let first = stft_stage(chunk, 0, stages.len(), &stages[0], shared::F32_INPUT);
        assert!(first.contains("fn load_frame"));
        assert!(!first.contains("fn store_shifted"));

        let middle = stft_stage(chunk, 1, stages.len(), &stages[1], shared::F32_INPUT);
        assert!(!middle.contains("fn load_frame"));
        assert!(!middle.contains("fn store_shifted"));

        let last = stft_stage(
            chunk,
            stages.len() - 1,
            stages.len(),
            &stages[stages.len() - 1],
            shared::F32_INPUT,
        );
        assert!(!last.contains("fn load_frame"));
        assert!(last.contains("fn store_shifted"));
    }
}
