# sdr

A software-defined-radio application and its GPU signal-processing library in a
single crate.

## Layout

- `src/` — the `sdr` library:
  - application modules: `core`, `core_state`, `document`, `analysis`,
    `processing`, `processor`, `ui`, `mcp`, `hardware`, `map`, `spectrogram_*`,
    `preferences`, `state`, and helpers;
  - GPU DSP modules: `stages/` (the primary GPU operation API, re-exported
    from the crate root), `kernels.rs`, `fft.rs`, `slice.rs`, and `error.rs`;
  - binaries: `src/bin/main.rs` → `sdr-gui` (the default `cargo run` app),
    `src/bin/headless.rs` → `sdr-headless` (MCP over stdio),
    `src/bin/cli.rs` → `sdr-cli` (ordered one-shot command stream), and the
    `fm_bench.rs` development helper.
- `docs/mcp.md` — the MCP tool reference and the GUI-to-tool coverage matrix.
- `docs/cli.md` — the `sdr-cli` command-stream reference and examples.
- `docs/gpu-dsp.md` — the GPU DSP stage API guide and examples.
- `benches/stages.rs` — isolated GPU benchmarks for every stage.
- `LICENSE-APACHE` and `LICENSE-MIT` — the crate's dual licenses, Apache-2.0 or
  MIT at your option.

## Feature flags

Default features (`app`, `ui`, `mcp`, `hardware`, `cli`) build the complete
application and all binaries. The GPU DSP stages and kernels are always
compiled; without `app` the crate is a lightweight GPU DSP library:

- `app` — the application library engine: documents, analysis, processors,
  spectrogram pipeline, preferences, state, the hardware trait/synthetic
  source, and Natural Earth map data/download/offscreen rendering (no UI, MCP,
  SoapySDR, or audio output). It includes the single core runtime thread and
  its own wgpu device; frontends and the GUI's eframe renderer own separate
  device instances, and one-shot GPU work is scheduled on the core thread's
  FIFO queue for both native and WebGPU/wasm portability.
- `ui` — desktop UI modules and widgets (`eframe`/`egui`); implies `app` and
  `audio`.
- `audio` — `cpal` audio playback output; implies `app`.
- `mcp` — the MCP stdio server and tool surface; implies `app`.
- `hardware` — the SoapySDR-backed radio source; implies `app`.
- `cli` — native binary runtime support (logging, signal handling); implies
  `app`.

```console
# Lightweight GPU DSP library (no app engine, UI, MCP, audio, or SoapySDR)
cargo build --lib --no-default-features
# Application engine without UI or MCP
cargo build --lib --no-default-features --features app
# Headless MCP server with its required features
cargo build --no-default-features --bin sdr-headless --features mcp,hardware,cli
# One-shot command-stream CLI without MCP or UI features
cargo build --no-default-features --bin sdr-cli --features hardware,cli
```

## Build and test

```console
cargo check --all-targets
cargo test
cargo test --test stages
cargo test --lib --no-default-features
cargo check --lib --no-default-features --features app
cargo run --bin sdr-headless -- --source synthetic
cargo run --bin sdr-cli -- --source synthetic record-for --seconds 1 \
  --output capture.sdr
cargo run
cargo fmt --all --check
cargo clippy --all-targets
```

`sdr-gui` is the default `cargo run` binary. `sdr-headless` serves only MCP
over stdio; its `--source` and `--synthetic-chunk-size` options select the
input source, and all workflow actions go through MCP tools. `sdr-cli` runs
commands directly against the core in argument order and exits; see
[`docs/cli.md`](docs/cli.md) for the command stream.

Isolated GPU stage benchmarks live in `benches/stages.rs`; each stage is timed
on roughly 15 ms of data for a stated strenuous plausible SDR use case (a
20 MSPS HackRF input, or a derived channel/audio rate) and prints per-call
time, real-time factor, throughput, and bandwidth; the use-case assumptions
are documented alongside each benchmark:

```console
cargo bench --bench stages
cargo bench --bench stages -- stft
```

The full binaries need SoapySDR, ALSA, and Wayland/X11 development headers at
build time (see `.github/workflows/ci.yml`). A real radio is not needed; tests
use `SyntheticSource` for receive and `SyntheticSink` for transmit. GPU integration tests use any available wgpu adapter,
including software rasterizers, and skip themselves when no adapter is
available, so the suite stays runnable headless.
