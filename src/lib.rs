#![recursion_limit = "256"]

pub mod analysis;
pub mod audio;
pub mod band_info;
pub mod batch;
pub mod box_select;
pub mod channel_plan;
pub mod chunked_deque;
pub mod clip_convert;
pub mod clip_pipeline;
pub mod clipboard;
pub mod core;
pub mod document;
pub mod document_graphics;
#[doc(hidden)]
pub mod fm_perf;
pub mod format;
pub mod hardware;
pub mod history;
mod id_factory;
pub mod mcp;
pub mod preferences;
pub mod processor;
pub mod processor_graphics;
pub mod receive_meter;
pub mod spectrogram_config;
pub mod spectrogram_levels;
pub mod spectrogram_pipeline;
pub mod spectrogram_render;
pub mod state;
pub mod ui;
pub mod ui_glyphs;
pub mod waterfall_renderer;

pub mod error;
pub mod fft;
pub mod kernels;
pub mod slice;
pub mod stages;

pub use error::{Error, Result};
pub use num_complex::Complex;
pub use slice::{TypedBufferSlice, TypedElement};
pub use stages::{
    AmDemodulator, FmDemodulator, IqPowerPeak, Istft, RealGain, RealIstft, RealResampler, RealStft,
    ReassignedSpectrogram, Resampler, RowPowerSum, RowQuantiles, Spectrogram, SpectrogramPipelines,
    SpectrumAverager, Stft,
};
