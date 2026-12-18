# sdr

A software-defined-radio application and its GPU signal-processing library in a
single crate.

## Layout

- `src/` — the `sdr` library:
  - application modules: `core`, `document`, `analysis`, `processor`, `ui`,
    `mcp`, `hardware`, `spectrogram_*`, `preferences`, `state`, and helpers;
  - GPU DSP modules: `stages/` (the primary GPU operation API, re-exported
    from the crate root), `kernels.rs`, `fft.rs`, `slice.rs`, and `error.rs`;
  - binaries: `src/bin/main.rs` → `sdr-gui`, `src/bin/headless.rs` →
    `sdr-headless`, and the `fm_bench.rs` development helper.
- `docs/mcp.md` — the MCP tool reference and the GUI-to-tool coverage matrix.
- `docs/gpu-dsp.md` — the GPU DSP stage API guide and examples.
- `LICENSE-APACHE` and `LICENSE-MIT` — the dual licenses carried over from the
  original `wgpu-sdr` crate, which was developed in the separate
  [`ervanalb/wgpu-sdr`](https://github.com/ervanalb/wgpu-sdr) repository and is
  now integrated here.

## Feature flags

Default features (`app`, `ui`, `mcp`, `hardware`, `cli`) build the complete
application and all binaries. The GPU DSP stages and kernels are always
compiled; without `app` the crate is a lightweight GPU DSP library like the
former `wgpu-sdr` crate:

- `app` — the application library engine: documents, analysis, processors,
  spectrogram pipeline, preferences, state, and the hardware trait/synthetic
  source (no UI, MCP, SoapySDR, or audio output).
- `ui` — desktop UI modules and widgets (`eframe`/`egui`); implies `app` and
  `audio`.
- `audio` — `cpal` audio playback output; implies `app`.
- `mcp` — the MCP stdio server and tool surface; implies `app`.
- `hardware` — the SoapySDR-backed radio source; implies `app`.
- `cli` — native binary runtime support (logging, blocking GPU initialization,
  signal handling); implies `app`.

```console
# Lightweight GPU DSP library (no app engine, UI, MCP, audio, or SoapySDR)
cargo build --lib --no-default-features
# Application engine without UI or MCP
cargo build --lib --no-default-features --features app
# Headless binary with its required features
cargo build --no-default-features --bin sdr-headless --features mcp,hardware,cli
```

## Build and test

```console
cargo check --all-targets
cargo test
cargo test --lib --no-default-features
cargo check --lib --no-default-features --features app
cargo run --bin sdr-headless -- --source synthetic --mcp stdio
cargo run --bin sdr-gui
cargo fmt --all --check
cargo clippy --all-targets
```

The full binaries need SoapySDR, ALSA, and Wayland/X11 development headers at
build time (see `.github/workflows/ci.yml`). A real radio is not needed; tests
use `SyntheticSource`. GPU integration tests use any available wgpu adapter,
including software rasterizers, and skip themselves when no adapter is
available, so the suite stays runnable headless.
