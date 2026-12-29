//! High-level GPU stages.
//!
//! The included stages are [`Stft`], [`Spectrogram`],
//! [`ReassignedSpectrogram`], [`Istft`], [`RealStft`], [`RealIstft`],
//! [`Resampler`], [`RealResampler`], [`RowPowerSum`], [`SpectrumAverager`],
//! [`RowQuantiles`], [`IqPowerPeak`], [`FmDemodulator`], [`AmDemodulator`],
//! [`RealGain`], [`ComplexPower`], [`CrossCorrelator`], [`PeakDetector`], [`Slicer`],
//! [`ByteCopy`], [`IqConvert`], [`SpectrumRegionEdit`], [`DcBlocker`],
//! [`SpectrogramLevels`], and [`TxConverter`].
//! They share FFT stage rendering, input readers, buffer validation, and other
//! low-level plumbing through the private helpers in this module.
//!
//! A stage owns every GPU resource that does not depend on a particular
//! input: compiled pipelines, bind-group layouts, twiddle tables, windows, and
//! run-to-run state. It is the primary API of the `sdr` crate.
//!
//! # Included stages
//!
//! | stage                    | input                          | output                            |
//! |--------------------------|--------------------------------|-----------------------------------|
//! | [`Stft`]                 | complex `i8`, `i16`, or `f32`  | DC-centered complex spectra (arbitrary length) |
//! | [`Spectrogram`]          | complex `i8`, `i16`, or `f32`  | real power per cell (`f32`)       |
//! | [`ReassignedSpectrogram`]| complex `i8`, `i16`, or `f32`  | `[x, y, power, confidence]` points |
//! | [`Istft`]                | DC-centered complex spectra    | complex time samples              |
//! | [`RealStft`]             | real `f32`                     | one-sided complex spectra         |
//! | [`RealIstft`]            | one-sided complex spectra      | real `f32` time samples           |
//! | [`Resampler`]            | complex `f32`                  | complex `f32` at a new rate       |
//! | [`RealResampler`]        | real `f32`                     | real `f32` at a new rate          |
//! | [`RowPowerSum`]          | complex `f32` block            | one real power per row            |
//! | [`SpectrumAverager`]     | real `f32` rows                | group-averaged real `f32` rows    |
//! | [`RowQuantiles`]         | real `f32` power rows          | low/high dB levels per row        |
//! | [`SpectrogramLevels`]    | `[low, high]` dB quantile rows | smoothed display min/max dB pair  |
//! | [`IqPowerPeak`]          | complex `i8`, `i16`, or `f32`  | k-th largest dB power per row     |
//! | [`FmDemodulator`]        | complex `f32` baseband         | real frequency deviation          |
//! | [`AmDemodulator`]        | complex `f32` baseband         | real magnitude                    |
//! | [`RealGain`]             | real `f32`                     | real `f32` with AGC and DC removal |
//! | [`ComplexPower`]         | complex `f32`                  | real squared magnitude per sample |
//! | [`FrequencyShift`]       | complex `f32`                  | complex `f32` multiplied by a streaming exponential |
//! | [`CrossCorrelator`]      | real `f32`                     | correlation against a fixed test signal |
//! | [`PeakDetector`]         | real `f32`                     | indices of threshold-triggered window maxima |
//! | [`Slicer`]               | real `f32` + `i32` offsets     | fixed-length slices at those offsets |
//! | [`DcBlocker`]            | complex `i8`, `i16`, or `f32`  | complex samples with tracked DC removed |
//! | [`TxConverter`]          | complex `i8`, `i16`, or `f32`  | resampled, frequency-shifted fixed frames |
//!
//! Complex input stages accept `f32`, `i8` (two bytes per sample,
//! normalized by dividing by 128), or `i16` (four bytes per sample, normalized
//! by dividing by a construction-time `full_scale`).
//!
//! Each stage's module documentation has an overview, an example, and its
//! exact buffer contract.
//!
//! # Conventions
//!
//! Every stage follows the same shape.
//!
//! - **Construction.** A constructor takes the operation's configuration plus
//!   the `&wgpu::Device` (and `&wgpu::Queue` only when uploading initial data
//!   requires it), and builds all pipelines. It returns [`crate::Result`] so
//!   invalid configurations are reported rather than deferred to shader
//!   compilation.
//! - **Scratch sizing.** If the operation needs scratch memory, it exposes a
//!   `scratch_size(input_chunks)` method describing each required scratch
//!   buffer. The size is a function of the input length, and scratch contents
//!   are never read before being written, so scratch buffers may be shared
//!   with other stages. A stage may require several *distinct* scratch
//!   buffers; this keeps source and destination bindings disjoint within a
//!   dispatch.
//! - **Encoding.** `encode(&mut self, device, input, output, scratch, &mut
//!   CommandEncoder)` validates the caller's buffer slices and records every
//!   dispatch into the provided encoder. Input and output are typed
//!   [`TypedBufferSlice`](crate::TypedBufferSlice)s, so the element type and
//!   three-dimensional shape are checked by the type system and by `encode`;
//!   scratch stays raw [`wgpu::BufferSlice`]s. `&mut self` leaves room for
//!   CPU-side bookkeeping such as output-size counts. Nothing is submitted,
//!   which
//!   keeps the crate equally usable on native and on the web. Stages do
//!   not retain the device or queue; callers pass them in where needed, and
//!   the device must match the one used at construction.
//! - **Purity.** Unless a method explicitly says otherwise, input slices are
//!   never written, so the same input can feed several stages. Scratch is
//!   considered dead after the call. Persistent state lives in buffers owned
//!   by the stage; it is set up in the constructor and is not part of the
//!   `encode` signature.
//!
//! Stages bind the caller's slices directly. Slice byte offsets must
//! therefore be aligned to the device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
//! (256 bytes on baseline WebGPU), and the used region must fit within the
//! device's maximum storage-buffer binding size. Shader indices are relative
//! to the bound slice.
//!
//! # Validation and limits
//!
//! Each `encode` method validates input shapes, slice sizes, alignment, buffer
//! usages, and 32-bit indexing limits, and returns [`crate::Error`] rather than
//! recording a broken dispatch.
//!
//! The frame index is carried in the dispatch's `y` dimension, so a single
//! call may produce at most
//! [`max_compute_workgroups_per_dimension`](wgpu::Limits::max_compute_workgroups_per_dimension)
//! frames (65535 on baseline WebGPU). Split longer captures into several
//! calls; the persistent overlap state makes the split seamless. Each bound
//! region must also fit within the device's
//! [`max_storage_buffer_binding_size`](wgpu::Limits::max_storage_buffer_binding_size).

pub mod am;
pub mod byte_copy;
pub mod complex_power;
pub mod cross_correlation;
pub mod dc_block;
mod ema;
pub mod fm;
pub mod frequency_shift;
pub mod gain;
pub mod iq_convert;
pub mod iq_power_peak;
pub mod istft;
pub mod peak_detector;
pub mod real_istft;
pub mod real_stft;
pub mod reassigned;
pub mod resampler;
pub mod row_power;
pub mod row_quantiles;
mod shared;
pub mod slicer;
pub mod spectrogram;
pub mod spectrogram_levels;
pub mod spectrum_average;
pub mod spectrum_edit;
pub mod spectrum_paste;
pub mod stft;
pub mod tx_converter;

pub use am::AmDemodulator;
pub use byte_copy::ByteCopy;
pub use complex_power::ComplexPower;
pub use cross_correlation::{CrossCorrelator, normalize_signal_in_place, normalized_signal};
pub use dc_block::DcBlocker;
pub use fm::FmDemodulator;
pub use frequency_shift::FrequencyShift;
pub use gain::RealGain;
pub use iq_convert::IqConvert;
pub use iq_power_peak::IqPowerPeak;
pub use istft::Istft;
pub use peak_detector::PeakDetector;
pub use real_istft::RealIstft;
pub use real_stft::RealStft;
pub use reassigned::ReassignedSpectrogram;
pub use resampler::{RealResampler, Resampler};
pub use row_power::RowPowerSum;
pub use row_quantiles::RowQuantiles;
pub use slicer::Slicer;
pub use spectrogram::{Spectrogram, SpectrogramPipelines};
pub use spectrogram_levels::{SpectrogramLevels, SpectrogramLevelsPipelines};
pub use spectrum_average::SpectrumAverager;
pub use spectrum_edit::{SpectrumEditConfig, SpectrumEditKind, SpectrumRegionEdit};
pub use spectrum_paste::SpectrumPaste;
pub use stft::Stft;
pub use tx_converter::TxConverter;
