//! Transmit clip conversion stage.
//!
//! [`TxConverter`] converts a stream of complex clip samples into fixed-size
//! frames of resampled, frequency-shifted complex `f32` samples. It decodes
//! complex `i8`, `i16`, or `f32` input to normalized complex `f32`, runs the
//! streaming cubic resampler and complex-exponential frequency shift of
//! [`Resampler`] and
//! [`FrequencyShift`], and repacks the resulting stream
//! into `frame_size`-sample frames ready for
//! [`Stft`](super::Stft). Every step is a GPU dispatch or GPU buffer copy; no
//! sample data visits the host.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{TxConverter, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! // 48 kHz audio to a 56.25 kHz STFT rate, shifted by 1 kHz, framed at 960
//! // samples (one 15 ms frame). `resample_rate` is input samples per output.
//! let frame_size = 960usize;
//! let mut converter = TxConverter::<f32>::new(device, frame_size, 48_000.0 / 56_250.0, 0.11)?;
//! let samples = 4096u64;
//! let frames = converter.frame_count(samples);
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("converted frames"),
//!     size: frames * frame_size as u64 * 8,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
//!     mapped_at_creation: false,
//! });
//! let mut encoder = device.create_command_encoder(&Default::default());
//! converter.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [frames, frame_size as u64, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! `T` is the input scalar type: `f32` passes through unchanged, `i8` is
//! divided by 128, and `i16` is divided by a construction-time `full_scale`.
//! Input is processed as raveled complex samples; a slice offset selects the
//! first sample.
//!
//! The stream has three pieces of persistent GPU state: the cubic resampler
//! history and position, the frequency-shift phase, and up to
//! `frame_size - 1` resampled samples that did not yet complete a frame. Each
//! [`encode`](TxConverter::encode) call emits the complete `frame_size`-sample frames
//! formed by prepending the retained samples to the newly resampled and shifted
//! output and keeps the trailing partial frame in GPU memory. Query
//! [`frame_count`](TxConverter::frame_count) immediately before each call to size the
//! output. [`flush`](TxConverter::flush) emits the resampler's withheld end-of-stream
//! outputs, completes and zero-pads any partial frame, and finalizes the
//! stream; query [`flush_frames`](TxConverter::flush_frames) immediately before it.
//! [`reset_state`](TxConverter::reset_state) starts a new stream.
//!
//! The stage creates no output rows itself: it records dispatches and
//! buffer-to-buffer copies into the caller's encoder. Frame assembly uses
//! `copy_buffer_to_buffer`, so the output slice needs
//! [`COPY_DST`](wgpu::BufferUsages::COPY_DST) rather than `STORAGE`; add
//! `STORAGE` when feeding the frames to a downstream stage such as
//! [`Stft`](super::Stft).
//!
//! # Buffer contract
//!
//! For `n` input complex samples, `sample_bytes` is `2` for `i8`, `4` for
//! `i16`, and `8` for `f32`:
//!
//! | buffer | shape                              | bytes                              |
//! |--------|------------------------------------|------------------------------------|
//! | input  | any shape (`n`)                    | `n * sample_bytes`                 |
//! | output | `[frame_count(n), frame_size, 1]`  | `frames * frame_size * 8`          |
//!
//! The input slice's offset must be a multiple of `sample_bytes`. Its backing
//! buffer needs [`STORAGE`](wgpu::BufferUsages::STORAGE); when the slice offset
//! is not storage-buffer aligned, the stage binds the whole backing buffer and
//! that buffer must fit within the device's maximum storage-buffer binding
//! size. The output slice's offset must be a multiple of 8 bytes, its backing
//! buffer needs [`COPY_DST`](wgpu::BufferUsages::COPY_DST), and input and
//! output must not alias. [`flush`](TxConverter::flush) has the same output contract
//! with shape `[flush_frames(), frame_size, 1]`.

use std::marker::PhantomData;

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::frequency_shift::FrequencyShift;
use super::resampler::Resampler;
use super::shared::{self, COMPLEX_F32_BYTES, InputKind, WORKGROUP_SIZE};

/// A streaming transmit clip converter.
///
/// `T` is the input scalar type: `f32`, `i8`, or `i16`. Use
/// `TxConverter::<f32>::new`, `TxConverter::<i8>::new`, or
/// `TxConverter::<i16>::new` (which also takes a `full_scale` normalization
/// divisor). Output is always complex `f32`.
///
/// See the [module documentation](self) for the conversion, an example, and
/// the buffer contract, and the [stage conventions](crate::stages) for the
/// shared API shape.
#[derive(Debug)]
pub struct TxConverter<T> {
    input: InputKind,
    frame_size: u64,
    resampler: Resampler,
    shift: FrequencyShift,
    pending: wgpu::Buffer,
    pending_len: u64,
    decoded: Option<wgpu::Buffer>,
    resampled: Option<wgpu::Buffer>,
    shifted: Option<wgpu::Buffer>,
    dummy: wgpu::Buffer,
    decode_layout: wgpu::BindGroupLayout,
    decode_pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
    max_workgroups: u32,
    finished: bool,
    _input: PhantomData<T>,
}

impl TxConverter<f32> {
    /// Build a converter for complex `f32` input.
    ///
    /// `frame_size` is the number of resampled, shifted complex samples per
    /// output frame and must be at least 2. `resample_rate` is the resampler's
    /// output period in input samples (`clip_rate / resampled_rate`).
    /// `mix_omega` is the frequency shift in radians per resampled sample.
    pub fn new(
        device: &wgpu::Device,
        frame_size: usize,
        resample_rate: f64,
        mix_omega: f64,
    ) -> Result<Self> {
        Self::build(
            device,
            shared::F32_INPUT,
            frame_size,
            resample_rate,
            mix_omega,
        )
    }
}

impl TxConverter<i8> {
    /// Build a converter for complex `i8` input, divided by 128.
    ///
    /// See [`TxConverter::<f32>::new`] for the parameters.
    pub fn new(
        device: &wgpu::Device,
        frame_size: usize,
        resample_rate: f64,
        mix_omega: f64,
    ) -> Result<Self> {
        Self::build(
            device,
            shared::I8_INPUT,
            frame_size,
            resample_rate,
            mix_omega,
        )
    }
}

impl TxConverter<i16> {
    /// Build a converter for complex `i16` input divided by `full_scale`.
    ///
    /// See [`TxConverter::<f32>::new`] for the parameters.
    pub fn new(
        device: &wgpu::Device,
        frame_size: usize,
        resample_rate: f64,
        mix_omega: f64,
        full_scale: f32,
    ) -> Result<Self> {
        let input = shared::i16_input(full_scale)?;
        Self::build(device, input, frame_size, resample_rate, mix_omega)
    }
}

impl<T> TxConverter<T> {
    fn build(
        device: &wgpu::Device,
        input: InputKind,
        frame_size: usize,
        resample_rate: f64,
        mix_omega: f64,
    ) -> Result<Self> {
        let frame_size_u32 = u32::try_from(frame_size).map_err(|_| Error::InvalidParameter {
            name: "frame_size",
            reason: "must fit in 32 bits",
        })?;
        if frame_size_u32 < 2 {
            return Err(Error::InvalidParameter {
                name: "frame_size",
                reason: "must be at least 2",
            });
        }
        let resampler = Resampler::new(device, resample_rate)?;
        let shift = FrequencyShift::new(device, mix_omega)?;
        let limits = shared::kernel_limits(device)?;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let decode_layout = shared::create_bind_group_layout(
            device,
            "tx converter decode bind group layout",
            &[read, write, read],
        );
        let decode_pl = shared::create_pipeline_layout(
            device,
            "tx converter decode pipeline layout",
            &decode_layout,
        );
        let decode_pipeline = shared::create_pipeline(
            device,
            &decode_pl,
            &decode_shader(input),
            "tx converter decode",
        );
        let pending_bytes = (frame_size as u64 - 1) * COMPLEX_F32_BYTES;
        let pending = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tx converter pending"),
            size: pending_bytes.max(COMPLEX_F32_BYTES),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy = shared::storage_buffer(
            device,
            "tx converter dummy",
            &[0u8; COMPLEX_F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE,
        );
        Ok(Self {
            input,
            frame_size: u64::from(frame_size_u32),
            resampler,
            shift,
            pending,
            pending_len: 0,
            decoded: None,
            resampled: None,
            shifted: None,
            dummy,
            decode_layout,
            decode_pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
            finished: false,
            _input: PhantomData,
        })
    }

    /// Number of complete frames emitted by encoding `input_samples` samples.
    ///
    /// Query immediately before [`encode`](TxConverter::encode); the count depends on
    /// the resampler's streaming position and the retained partial frame.
    pub fn frame_count(&self, input_samples: u64) -> u64 {
        let produced = self.resampler.output_len(input_samples);
        (self.pending_len.saturating_add(produced)) / self.frame_size
    }

    /// Number of frames emitted by [`flush`](TxConverter::flush).
    ///
    /// Query immediately before calling `flush`.
    pub fn flush_frames(&self) -> u64 {
        if self.finished {
            return 0;
        }
        let produced = self.resampler.flush_len();
        self.pending_len
            .saturating_add(produced)
            .div_ceil(self.frame_size)
    }

    /// The number of complex samples in each output frame.
    pub fn frame_size(&self) -> usize {
        self.frame_size as usize
    }

    /// Reset the resampler history and position, the frequency-shift phase,
    /// and the retained partial frame so the next call starts a new stream.
    ///
    /// Records the state clears into `encoder`; nothing is submitted.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.resampler.reset_state(encoder);
        self.shift.reset_state();
        encoder.clear_buffer(&self.pending, 0, None);
        self.pending_len = 0;
        self.finished = false;
    }

    /// Record converting `input` into `output` frames.
    ///
    /// `input` holds complex `Complex<T>` samples of any shape, processed in
    /// raveled order. `output` must be shaped
    /// `[frame_count(input_elements), frame_size, 1]`. Nothing is submitted;
    /// the caller finishes and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        if self.finished {
            return Err(Error::StreamFinished);
        }
        let samples = shape_product(input.shape())?;
        let frames = self.frame_count(samples);
        if output.shape() != [frames, self.frame_size, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[frame_count(input_elements), frame_size, 1]",
                actual: output.shape(),
            });
        }
        if samples == 0 {
            return Ok(());
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }
        let sample_bytes = self.input.sample_bytes;
        if input.offset() % sample_bytes != 0 {
            return Err(Error::MisalignedBufferSlice {
                name: "input",
                offset: input.offset(),
                alignment: sample_bytes,
            });
        }
        let start_sample = input.offset() / sample_bytes;
        let end_sample = start_sample
            .checked_add(samples)
            .ok_or(Error::AddressOverflow {
                what: "input sample range",
            })?;
        if end_sample > u64::from(u32::MAX) / 2 {
            return Err(Error::AddressOverflow {
                what: "input sample index",
            });
        }
        let input_bytes = samples
            .checked_mul(sample_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let aligned_slice = input.offset() % self.bind.buffer_alignment == 0;
        let bound_input_bytes = input_bytes.next_multiple_of(4);
        if aligned_slice {
            self.bind.check("input", &input, bound_input_bytes)?;
            if input.offset() + bound_input_bytes > input.buffer().size() {
                return Err(Error::BufferSliceTooSmall {
                    name: "input",
                    required: input.offset() + bound_input_bytes,
                    actual: input.buffer().size(),
                });
            }
        } else {
            if !input.buffer().usage().contains(wgpu::BufferUsages::STORAGE) {
                return Err(Error::MissingBufferUsage {
                    name: "input",
                    required: wgpu::BufferUsages::STORAGE,
                    actual: input.buffer().usage(),
                });
            }
            if input.buffer().size() > self.bind.max_binding_size {
                return Err(Error::BufferTooLarge {
                    name: "input",
                    size: input.buffer().size(),
                    maximum: self.bind.max_binding_size,
                });
            }
        }
        let produced = self.resampler.output_len(samples);
        if produced > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "resampled sample count",
            });
        }
        let total = self
            .pending_len
            .checked_add(produced)
            .ok_or(Error::AddressOverflow {
                what: "framed sample count",
            })?;
        if total / self.frame_size != frames {
            unreachable!("frame_count and encode disagree on frame count");
        }
        let decoded_bytes =
            samples
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "decoded byte length",
                })?;
        let resampled_bytes =
            produced
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "resampled byte length",
                })?;
        if decoded_bytes > self.bind.max_binding_size {
            return Err(Error::BufferTooLarge {
                name: "decoded",
                size: decoded_bytes,
                maximum: self.bind.max_binding_size,
            });
        }
        if resampled_bytes > self.bind.max_binding_size {
            return Err(Error::BufferTooLarge {
                name: "resampled",
                size: resampled_bytes,
                maximum: self.bind.max_binding_size,
            });
        }
        if frames > 0 {
            if output.offset() % COMPLEX_F32_BYTES != 0 {
                return Err(Error::MisalignedBufferSlice {
                    name: "output",
                    offset: output.offset(),
                    alignment: COMPLEX_F32_BYTES,
                });
            }
            if !output
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST)
            {
                return Err(Error::MissingBufferUsage {
                    name: "output",
                    required: wgpu::BufferUsages::COPY_DST,
                    actual: output.buffer().usage(),
                });
            }
        }

        ensure_buffer(&mut self.decoded, device, decoded_bytes, "tx decoded")?;
        ensure_buffer(
            &mut self.resampled,
            device,
            resampled_bytes.max(COMPLEX_F32_BYTES),
            "tx resampled",
        )?;
        ensure_buffer(
            &mut self.shifted,
            device,
            resampled_bytes.max(COMPLEX_F32_BYTES),
            "tx shifted",
        )?;
        self.record_decode(
            device,
            &input,
            samples,
            bound_input_bytes,
            aligned_slice,
            start_sample,
            encoder,
        )?;

        let decoded = self.decoded.as_ref().expect("decoded buffer allocated");
        let resampled = self.resampled.as_ref().expect("resampled buffer allocated");
        let shifted = self.shifted.as_ref().expect("shifted buffer allocated");
        let decoded_slice =
            TypedBufferSlice::<Complex<f32>>::new(decoded.slice(..), [samples, 1, 1])?;
        let resampled_out = if produced > 0 {
            TypedBufferSlice::<Complex<f32>>::new(resampled.slice(..), [produced, 1, 1])?
        } else {
            TypedBufferSlice::<Complex<f32>>::new(self.dummy.slice(..), [0, 1, 1])?
        };
        self.resampler
            .encode(device, decoded_slice, resampled_out, encoder)?;
        if produced > 0 {
            let resampled_in =
                TypedBufferSlice::<Complex<f32>>::new(resampled.slice(..), [produced, 1, 1])?;
            let shifted_out =
                TypedBufferSlice::<Complex<f32>>::new(shifted.slice(..), [produced, 1, 1])?;
            self.shift
                .encode(device, resampled_in, shifted_out, encoder)?;
        }

        let emitted = frames * self.frame_size;
        let remainder = total - emitted;
        let output_base = output.offset();
        if frames > 0 {
            let from_pending = self.pending_len.min(emitted);
            copy_complex(
                encoder,
                &self.pending,
                0,
                output.buffer(),
                output_base,
                from_pending,
            );
            let from_shifted = emitted - from_pending;
            copy_complex(
                encoder,
                shifted,
                0,
                output.buffer(),
                output_base + from_pending * COMPLEX_F32_BYTES,
                from_shifted,
            );
            if remainder > 0 {
                copy_complex(
                    encoder,
                    shifted,
                    emitted - self.pending_len,
                    &self.pending,
                    0,
                    remainder,
                );
            }
        } else if produced > 0 {
            copy_complex(
                encoder,
                shifted,
                0,
                &self.pending,
                self.pending_len * COMPLEX_F32_BYTES,
                produced,
            );
        }
        self.pending_len = remainder;
        Ok(())
    }

    /// Emit the withheld end-of-stream outputs, complete and zero-pad any
    /// partial frame, and finalize the stream.
    ///
    /// `output` must be shaped `[flush_frames(), frame_size, 1]`. No further
    /// input is accepted until [`reset_state`](TxConverter::reset_state). Nothing is
    /// submitted; the caller finishes and submits the encoder.
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let produced = self.resampler.flush_len();
        if produced > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "resampled sample count",
            });
        }
        let total = self
            .pending_len
            .checked_add(produced)
            .ok_or(Error::AddressOverflow {
                what: "framed sample count",
            })?;
        let frames = if self.finished {
            0
        } else {
            total.div_ceil(self.frame_size)
        };
        if output.shape() != [frames, self.frame_size, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[flush_frames(), frame_size, 1]",
                actual: output.shape(),
            });
        }
        if frames > 0 {
            if output.offset() % COMPLEX_F32_BYTES != 0 {
                return Err(Error::MisalignedBufferSlice {
                    name: "output",
                    offset: output.offset(),
                    alignment: COMPLEX_F32_BYTES,
                });
            }
            if !output
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST)
            {
                return Err(Error::MissingBufferUsage {
                    name: "output",
                    required: wgpu::BufferUsages::COPY_DST,
                    actual: output.buffer().usage(),
                });
            }
        }
        let resampled_bytes =
            produced
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "resampled byte length",
                })?;
        if resampled_bytes > self.bind.max_binding_size {
            return Err(Error::BufferTooLarge {
                name: "resampled",
                size: resampled_bytes,
                maximum: self.bind.max_binding_size,
            });
        }
        ensure_buffer(
            &mut self.resampled,
            device,
            resampled_bytes.max(COMPLEX_F32_BYTES),
            "tx resampled",
        )?;
        ensure_buffer(
            &mut self.shifted,
            device,
            resampled_bytes.max(COMPLEX_F32_BYTES),
            "tx shifted",
        )?;
        if produced > 0 {
            let resampled = self.resampled.as_ref().expect("resampled buffer allocated");
            let resampled_out =
                TypedBufferSlice::<Complex<f32>>::new(resampled.slice(..), [produced, 1, 1])?;
            self.resampler.flush(device, resampled_out, encoder)?;
            let shifted = self.shifted.as_ref().expect("shifted buffer allocated");
            let resampled_in =
                TypedBufferSlice::<Complex<f32>>::new(resampled.slice(..), [produced, 1, 1])?;
            let shifted_out =
                TypedBufferSlice::<Complex<f32>>::new(shifted.slice(..), [produced, 1, 1])?;
            self.shift
                .encode(device, resampled_in, shifted_out, encoder)?;
        } else {
            let dummy = TypedBufferSlice::<Complex<f32>>::new(self.dummy.slice(..), [0, 1, 1])?;
            self.resampler.flush(device, dummy, encoder)?;
        }
        if frames > 0 {
            let output_base = output.offset();
            let carried = self.pending_len.min(total);
            copy_complex(
                encoder,
                &self.pending,
                0,
                output.buffer(),
                output_base,
                carried,
            );
            if produced > 0 {
                let shifted = self.shifted.as_ref().expect("shifted buffer allocated");
                copy_complex(
                    encoder,
                    shifted,
                    0,
                    output.buffer(),
                    output_base + carried * COMPLEX_F32_BYTES,
                    produced,
                );
            }
            let padding = frames * self.frame_size - total;
            if padding > 0 {
                encoder.clear_buffer(
                    output.buffer(),
                    output_base + total * COMPLEX_F32_BYTES,
                    Some(padding * COMPLEX_F32_BYTES),
                );
            }
        }
        self.pending_len = 0;
        self.finished = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_decode(
        &mut self,
        device: &wgpu::Device,
        input: &TypedBufferSlice<'_, Complex<T>>,
        samples: u64,
        input_bytes: u64,
        aligned_slice: bool,
        start_sample: u64,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let decoded = self.decoded.as_ref().expect("decoded buffer allocated");
        let decoded_bytes = samples * COMPLEX_F32_BYTES;
        let decoded_output =
            TypedBufferSlice::<Complex<f32>>::new(decoded.slice(..), [samples, 1, 1])?;
        let output_binding = shared::bind_slice(&decoded_output, decoded_bytes);
        let (input_binding, sample_offset) = if aligned_slice {
            (shared::bind_slice(input, input_bytes), 0u32)
        } else {
            let whole = input.buffer().slice(..);
            (
                shared::bind_slice(&whole, input.buffer().size()),
                start_sample as u32,
            )
        };
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tx converter decode params"),
            contents: bytemuck::bytes_of(&sample_offset),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bind = shared::create_bind_group(
            device,
            &self.decode_layout,
            "tx converter decode",
            &[
                wgpu::BindingResource::Buffer(input_binding),
                wgpu::BindingResource::Buffer(output_binding),
                params.as_entire_binding(),
            ],
        );
        let workgroups = samples.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample count",
            });
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tx converter decode"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.decode_pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }
}

fn ensure_buffer(
    slot: &mut Option<wgpu::Buffer>,
    device: &wgpu::Device,
    bytes: u64,
    label: &str,
) -> Result<()> {
    let bytes = bytes.max(COMPLEX_F32_BYTES);
    if slot.as_ref().is_some_and(|buffer| buffer.size() >= bytes) {
        return Ok(());
    }
    *slot = Some(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
    Ok(())
}

fn copy_complex(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_sample: u64,
    destination: &wgpu::Buffer,
    destination_byte: u64,
    samples: u64,
) {
    if samples == 0 {
        return;
    }
    encoder.copy_buffer_to_buffer(
        source,
        source_sample * COMPLEX_F32_BYTES,
        destination,
        destination_byte,
        samples * COMPLEX_F32_BYTES,
    );
}

fn shape_product(shape: [u64; 3]) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::AddressOverflow {
            what: "input element count",
        })
}

fn decode_shader(input: InputKind) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: {src_type};
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

{reader}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let total = arrayLength(&dst);
    if (index >= total) {{
        return;
    }}
    dst[index] = read_input_sample(params[0] + index);
}}
"#,
        src_type = input.src_wgsl_type,
        reader = input.reader_wgsl(),
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shader_validates() {
        for input in [
            shared::F32_INPUT,
            shared::I8_INPUT,
            shared::i16_input(32768.0).unwrap(),
        ] {
            shared::validate_wgsl(&decode_shader(input));
        }
    }
}
