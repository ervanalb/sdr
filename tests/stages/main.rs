//! Correctness tests for every GPU stage in `sdr::stages`, compared against
//! a CPU reference implementation.
//!
//! Run the whole group with `cargo test --test stages`; tests skip (and pass)
//! when no wgpu adapter is available. The matching isolated benchmarks live in
//! `benches/stages.rs` (`cargo bench --bench stages`).

#[path = "../common/mod.rs"]
mod common;

mod am;
mod byte_copy;
mod complex_power;
mod cross_correlation;
mod dc_block;
mod fm;
mod frequency_shift;
mod gain;
mod iq_convert;
mod iq_power_peak;
mod istft;
mod peak_detector;
mod real_istft;
mod real_stft;
mod reassigned;
mod resampler;
mod row_power;
mod row_quantiles;
mod slicer;
mod spectrogram;
mod spectrogram_levels;
mod spectrum_average;
mod spectrum_edit;
mod spectrum_paste;
mod stft;
mod tx_converter;
