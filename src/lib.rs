#![recursion_limit = "256"]
#![forbid(unsafe_code)]
//! Software-defined-radio application and GPU signal-processing library.
//!
//! The application modules provide the document, analysis, processor,
//! spectrogram, hardware, preferences, state, UI, and MCP layers. The always-
//! available GPU DSP modules ([`stages`], [`kernels`], [`fft`], and
//! [`slice`](mod@slice)) expose the stage API at the crate root.
//!
//! Feature flags control the heavier application parts: `app` (application
//! engine), `ui` (desktop UI, implies `audio`), `audio` (audio playback),
//! `mcp` (MCP stdio server), `hardware` (SoapySDR source), and `cli` (binary
//! runtime support). With default features disabled, the crate builds a
//! lightweight GPU DSP library without the application engine, UI, MCP, audio,
//! or SoapySDR.

#[cfg(feature = "app")]
pub mod aircraft;
#[cfg(feature = "app")]
pub mod analysis;
#[cfg(feature = "app")]
pub mod audio;
#[cfg(feature = "app")]
pub mod band_info;
#[cfg(feature = "app")]
pub mod batch;
#[cfg(feature = "app")]
pub mod box_select;
#[cfg(feature = "app")]
pub mod channel_plan;
#[cfg(feature = "app")]
pub mod chunked_deque;
#[cfg(feature = "app")]
pub mod clip_convert;
#[cfg(feature = "app")]
pub(crate) mod clip_gpu;
#[cfg(feature = "app")]
pub mod clip_pipeline;
#[cfg(feature = "app")]
pub mod clipboard;
#[cfg(feature = "app")]
pub mod core;
#[cfg(feature = "app")]
pub mod core_state;
#[cfg(feature = "app")]
pub mod document;
#[cfg(feature = "ui")]
pub mod document_graphics;
#[doc(hidden)]
#[cfg(feature = "app")]
pub mod fm_perf;
#[cfg(feature = "app")]
pub mod format;
#[cfg(feature = "app")]
pub mod hardware;
#[cfg(feature = "app")]
pub mod history;
#[cfg(feature = "app")]
mod id_factory;
#[cfg(feature = "app")]
pub mod map;
#[cfg(feature = "mcp")]
pub mod mcp;
#[cfg(feature = "app")]
pub mod preferences;
#[cfg(feature = "app")]
pub(crate) mod processing;
#[cfg(feature = "app")]
pub mod processor;
#[cfg(feature = "ui")]
pub mod processor_graphics;
#[cfg(feature = "app")]
pub mod receive_dc_block;
#[cfg(feature = "app")]
pub mod receive_meter;
#[cfg(feature = "app")]
pub mod spectrogram_config;
#[cfg(feature = "app")]
pub mod spectrogram_pipeline;
#[cfg(feature = "app")]
pub mod spectrogram_render;
#[cfg(feature = "app")]
pub mod state;
#[cfg(feature = "app")]
pub(crate) mod stream_chunk;
#[cfg(feature = "app")]
pub(crate) mod transmit;
#[cfg(feature = "ui")]
pub mod ui;
#[cfg(feature = "ui")]
pub mod ui_glyphs;
#[cfg(feature = "app")]
pub mod viewport;
#[cfg(feature = "ui")]
pub mod waterfall_renderer;

/// Test instrumentation counting `DocumentGraphics::process` calls. Core and
/// headless tests use it to prove document ticks do no graphics work.
#[cfg(feature = "app")]
pub static SPECTROGRAM_PROCESS_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Fresh wgpu test device for each test that needs to upload clip chunks or
/// run background engines. Keeping devices per-test avoids cross-test driver
/// context contention when the suite runs in parallel.
#[cfg(all(test, feature = "app"))]
pub(crate) mod test_gpu {
    pub(crate) fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr unit test device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()
    }
}

pub mod error;
pub mod fft;
pub mod kernels;
pub mod slice;
pub mod stages;

pub use error::{Error, Result};
pub use num_complex::Complex;
pub use slice::{TypedBufferSlice, TypedElement};
pub use stages::{
    AmDemodulator, ByteCopy, ComplexPower, CrossCorrelator, DcBlocker, FmDemodulator,
    FrequencyShift, IqConvert, IqPowerPeak, Istft, PeakDetector, RealGain, RealIstft,
    RealResampler, RealStft, ReassignedSpectrogram, Resampler, RowPowerSum, RowQuantiles, Slicer,
    Spectrogram, SpectrogramLevels, SpectrogramLevelsPipelines, SpectrogramPipelines,
    SpectrumAverager, SpectrumEditConfig, SpectrumEditKind, SpectrumPaste, SpectrumRegionEdit,
    Stft, TxConverter, normalize_signal_in_place, normalized_signal,
};
