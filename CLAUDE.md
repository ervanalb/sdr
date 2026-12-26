# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A single Cargo crate (`sdr`) combining a software-defined-radio application and
its GPU signal-processing library:

- `src/` library: application modules (`core`, `document`, `analysis`,
  `processor`, `ui`, `mcp`, `hardware`, `spectrogram_*`, `preferences`,
  `state`) plus the GPU DSP modules (`stages/`, `kernels.rs`, `fft.rs`,
  `slice.rs`, `error.rs`).
- Binaries: `src/bin/main.rs` → `sdr-gui` (the default `cargo run` binary),
  `src/bin/headless.rs` → `sdr-headless` (MCP over stdio only),
  `src/bin/cli.rs` → `sdr-cli` (ordered one-shot command stream, no MCP), and
  the `fm_bench` development helper (`src/bin/fm_bench.rs`).
- Integration tests live in `tests/`, including the GPU DSP tests.
- `docs/gpu-dsp.md` documents the GPU DSP stages; `docs/mcp.md` is the
  checked-in source of truth for the MCP tool surface; `docs/cli.md` documents
  the `sdr-cli` command stream. `README.md` covers the layout, feature flags,
  and licenses (`LICENSE-APACHE` and `LICENSE-MIT`).

Feature flags (default: `app`, `ui`, `mcp`, `hardware`, `cli`):

- `app` — application library engine (documents, analysis, processors,
  spectrogram pipeline, preferences, state, hardware trait/synthetic source);
  no UI, MCP, SoapySDR, audio output, or binary runtime support.
- `ui` — desktop UI modules/widgets and GUI dependencies; implies `app` and
  `audio`.
- `audio` — `cpal` audio playback output; implies `app`.
- `mcp` — MCP stdio server and tool surface; implies `app`.
- `hardware` — SoapySDR-backed radio source; implies `app`.
- `cli` — native binary runtime deps (logging, pollster, signal handling);
  implies `app`.

The GPU DSP stages and kernels are always compiled; `--no-default-features`
builds the lightweight GPU DSP library (including wasm),
`--no-default-features --features app` adds the application engine without UI
or MCP. The application binaries declare the features they need in
`Cargo.toml` (`required-features`).

## How work is done in this repository

- Work directly on `main`; do not create feature branches or git worktrees.
  Commit changes to `main` as features are developed.
- Do not use sub-agents; do the work directly.
- Run `cargo fmt --all`, `cargo check --all-targets`, and the relevant tests
  before committing; also check `cargo check --lib --no-default-features` after
  feature-gated changes. Stage only the change's files; never commit `target/`,
  `old/`, captures, or rendered output.
- Do not write tests for UI changes. Update existing tests that no longer
  compile or encode superseded behavior, but do not add new coverage for
  layout, drawing, or interaction changes.
- Whenever implementing a UI element to pick a time or frequency, use the
  custom unit-aware widgets in `src/ui/mod.rs` (`frequency_drag_value` /
  `frequency_delta_drag_value` and `duration_drag_value` /
  `duration_delta_drag_value`) instead of raw sliders or numeric fields.
- Every automated GUI interaction must be self-contained: use
  `tools/gui-session view --workspace claude-gui <name>` for a capture or
  `script <file>` for MCP sequences, each of which starts and stops the app
  within one Bash call. Never use `start`/`call` across tool calls or leave a
  window open while reading output or editing code.
- Commit messages: imperative subject line ("Add row power processor"), body
  explaining what/why when non-obvious, ending with:

  ```text
  Co-Authored-By: Claude Code <noreply@anthropic.com>
  ```

- Do not push, force-push, or rewrite history unless explicitly asked.

## Commands

```console
cargo check --all-targets
cargo test
cargo fmt --all --check
cargo clippy --all-targets

cargo check --lib --no-default-features
cargo check --lib --no-default-features --features app
cargo test --lib --no-default-features
cargo test --test headless_mcp_stdio
cargo test --test cli
cargo test --test document_format v1_empty_fixture_loads   # single test
cargo test --test stft_gpu stft_complex_f32_all_chunk_sizes # single GPU test
cargo test --doc
cargo doc --no-deps

cargo run
cargo run --bin sdr-gui
cargo run --bin sdr-headless -- --source synthetic
cargo run --bin sdr-cli -- --source synthetic record-for --seconds 1 --output capture.sdr
cargo run --release --bin fm_bench -- --input FILE.sdr --seconds 1 --processors 1
```

Build requirements (see `.github/workflows/ci.yml`): `pkg-config`, `clang`,
ALSA (`libasound2-dev`), SoapySDR (`libsoapysdr-dev`), plus Wayland/X11
development headers. A real radio is not needed; tests use `SyntheticSource`.

GPU integration tests obtain an adapter through `tests/common/mod.rs`
and silently skip when none is available (including in CI, which has no GPU).
A skip is not a pass for new GPU behavior, but keep the suite runnable
headless. `[profile.dev] opt-level = 3` makes debug builds comparatively heavy.

## Architecture

### Core drive model

`Core` (`src/core.rs`) is the frontend-agnostic owner of the document,
preferences, playhead/playback state, the GUI viewport, and revision counters,
and holds the `Analysis` handle. It is synchronous and single-threaded (not
`Send`). Every frontend drives it through `tick_at` (`Core::tick_at`), which
applies events from the background processing runtime, mirrors authored
document/hardware-parameter changes and transport state to it, advances the
playhead, updates the document, bumps the generation if the clip count changed,
and publishes document updates for analysis. GPU-less cores (tests) keep an
inline `SignalSource` poll in the tick; with a GPU the core hands its source to
the background runtime at construction and the tick never polls hardware or
runs GPU work.

- GUI: eframe calls one `core.tick()` per frame (`src/bin/main.rs`). Capture,
  recording, analysis, spectrogram generation, expiry, and metering run on
  background threads independently of this hook.
- Headless: MCP commands are drained in a loop of `drain_commands` + tick +
  sleep (`src/bin/headless.rs`). Tick cadence is 5 ms while recording and 20 ms
  idle (`RECORDING_TICK` and `IDLE_TICK` in `src/core.rs`).
- CLI: `sdr-cli` (`src/bin/cli.rs`) executes its commands in argument order
  through `Core::execute` (and ticks during `record-for`) without using MCP.
- MCP runs on a separate thread and never touches `Core`. It sends
  `CoreCommand` values through `CoreHandle::call`; the owner executes them in
  `drain_commands` (`src/core.rs`). A timed-out/cancelled command is not
  applied late; the caller is told the outcome is unknown and must re-query.
  `drain_commands` routes queued commands through `Core::execute_queued`,
  which applies the GUI/MCP concurrency policy; direct `Core::execute` calls
  from the owning frontend are human actions and bypass that guard.
- System preferences are validated, normalized, applied, and persisted through
  `Core::set_preferences`; both the GUI and MCP use that path.
- GUI widgets do not edit `ActiveDocument` or `HardwareParams` directly. They
  return typed `DocumentEditIntent` / `HardwareEditIntent` values from
  `src/ui/canvas.rs` and `src/processor_graphics.rs`, and `src/bin/main.rs`
  applies them through `Core::apply_document_edit` /
  `Core::apply_hardware_edit`. Core owns the undo snapshot, generation bump,
  analysis invalidation, continuous-mode start-time rule, and hardware
  validation/defaulting for those edits.

`Analysis` (`src/analysis.rs`) is the core-side handle to the background
signal-processing runtime (`src/processing.rs`). It keeps processor histories
and authored processor lifecycle on the core thread, forwards document
snapshots, hardware settings, recording sessions, and transport/expiry state
to the runtime, and drains runtime recording events. The runtime threads are:

- **capture** (`sdr-capture`): owns the `SignalSource`, polls it on its own
  cadence (5 ms with active streams, 20 ms idle), publishes normalized
  `HardwareStatus`, and forwards new IQ chunks;
- **coordinator** (`sdr-processing`): owns the single incoming-work channel
  and a live document mirror, uploads and DC-blocks captured chunks, creates
  recording clips using shared document-scoped ID/name allocators, publishes
  recording batches/trims as events, handles runtime-owned continuous-window
  expiry, and dispatches snapshots to the engine threads without waiting.
  `wait_for_work` / `handle_work_batch` mark the idle/busy boundary for later
  fraction-of-realtime profiling;
- **processor** (`sdr-processor`) and **spectrogram** (`sdr-spectrogram`):
  independent snapshot queues running `ProcessorPipelineEngine`
  (`src/clip_pipeline.rs`) over per-clip processor streams and
  `SpectrogramEngine` publishing `ClipGraphics` views into the shared
  `SpectrogramStore` that the GUI reads. Separate queues let spectrogram
  generation outpace a slow processor catch-up. Each loop's `recv` wait is its
  idle window for profiling. A shared `ProcessingEpoch` lets workers abandon
  stale snapshots or work without submitting, then continue from the newest
  snapshot;
- **meter** (`sdr-meter`): owns `ReceiveMeter` and consumes a short
  drop-oldest queue of processed chunks, polling GPU readbacks and publishing
  filtered readings to a shared store. When the queue is full it discards the
  oldest batch instead of replaying a backlog.

Document changes are classified once in `analysis.rs`: unchanged clips,
forward expiry trims with matching overlap, and live recording clips' chunk
appends keep stream state, while descriptor or content discontinuities,
removed clips, and late-added processors restart or catch up. Late-joining
channels replay the retained span rather than re-running the whole clip.

### Documents and IDs

`ActiveDocument` (`src/document.rs`) wraps `Document` (BTreeMaps of `Arc<Clip>`
and processor parameters) plus runtime state: active clips, spectrogram
targets, id factories, recording bookkeeping. Clips are copy-on-write via
`Arc::make_mut`, so document snapshots cloned to the analysis worker share
unchanged clips.

- Chunks live in `ChunkedDeque<Chunk>` (`src/chunked_deque.rs`): fixed 256-slot
  arrays addressed by logical `isize` indices. `ClipDescriptor.chunk_size`
  (hardware samples per chunk) is unrelated to that internal 256. Each `Chunk`
  wraps an `Arc` holding a wgpu storage buffer with native-format IQ samples;
  clip samples are stored in VRAM exclusively. Hardware chunks are uploaded
  once when captured, loaded documents are uploaded once per stored chunk, and
  saving downloads each unique chunk once. All processing reads the buffers on
  the GPU (batch assembly, conversion, in-place edits, meter, and PNG export
  copy from them GPU-to-GPU). The byte-copy, format-conversion, and
  spectrum-region-edit stages are `ByteCopy`, `IqConvert`, and
  `SpectrumRegionEdit` in `src/stages/`; `src/clip_gpu.rs` adapts clip chunks
  to them. Runtime documents are converted to a serializable mirror only at
  save/load boundaries.
- Clip, processor, and recording IDs are document-scoped monotonic `usize` IDs;
  the document loader rejects IDs above 2^24. Hardware receive-stream IDs
  (`StreamId`) come from the hardware source. A recording is live based on an
  `Rc` canary, not on map membership.
- `generation` is the structural revision authority: every structural edit
  bumps it exactly once, and no-op edits do not advance it. MCP writes carry
  it; a mismatch returns `stale_document`. `document_epoch` bumps only when the
  document is replaced (IDs restart), and frontends reset per-document UI state
  on it.
- Document format v2 is a 16-byte header (`"SDR\0"`, version 2, flags/length)
  followed by a postcard payload, written atomically via temp file + fsync +
  rename. v1 is legacy bincode with three probed layouts. Preferences and
  channel plans are separate system JSON files, never stored in `.sdr`.

### Processors and GPU work

The `Processor` trait (`src/processor/mod.rs`) owns the per-clip GPU lifecycle
(`start_clip`, `begin_batch`, `flush_clip`, `reset`, `reset_clip`,
`end_clip`); `ProcessorHistory` and `ProcessorUi` supply per-type history and
UI. Processor type metadata (display name, stable key, and default
constructor) comes from one macro table in `src/processor/mod.rs`. Instances
are recreated when `specific_parameters`, `associated_clip`, `start_time`, or
`end_time` change; name and enabled changes keep state. A disabled processor
has no instance and never reports idle.

Clip conversion and in-place Zero/Noise region edits (`src/clip_convert.rs`)
run entirely on the GPU: input batches are copied from stored chunk buffers,
the spectrum mask or output sample-format conversion is a GPU kernel, and
results are written directly into new or copied chunk buffers without host
readbacks. Analysis batch streams (`src/clip_pipeline.rs`) assemble each
batch directly from the clip's GPU chunks.

The demodulation chain (`src/processor/demod.rs`, configured by parameter
types in `fm.rs` and `am.rs`) is STFT → per-channel work → ISTFT / resample.
All channels attached to a processor group and clip share one front-end STFT
through a `ClipChain` registry; batches are whole FFT frames sized by
`processing_batch_target_ms` (state owned by `src/batch.rs`; default 15 ms,
clamped 5–200), with one queue submission per batch. Late-joining channels
replay the retained span rather than re-running the whole clip.

### Spectrogram and GUI rendering

`Viewport` (`src/viewport.rs`, re-exported from `src/ui/mod.rs`) is the single
source of truth for time/frequency geometry (X = time, Y = negated frequency);
all canvas, overlay, and tile geometry is in figure-local pixels.

- Each GUI frame calls `DocumentGraphics::process` (`src/document_graphics.rs`)
  to sync the GUI's view from the worker-published `SpectrogramStore`; it
  performs no GPU compute. Spectrogram compute runs on the analysis worker's
  independent spectrogram engine at the configured batch target. Rebuilds
  resume across worker batches and report progress per clip; old tiles are
  released before replacements are allocated so memory accounting sees one
  tile set.
- Live clip pipeline (`src/spectrogram_pipeline.rs`, driven by
  `SpectrogramEngine` in `src/clip_pipeline.rs`): `Spectrogram` (from `src/stages`) →
  `SpectrumAverager` → `RowQuantiles` → app-specific `SpectrogramLevels`, then
  averaged rows are copied into per-clip tile segment buffers. Tiles hold 256
  rows and must fit `max_storage_buffer_binding_size`; a new tile's first row
  duplicates the previous tile's last row so segments stay continuous.
- Drawing uses an `egui_wgpu` paint callback into `WaterfallRenderer`
  (`src/waterfall_renderer/`), whose shader converts f32 power to dB with
  per-clip adaptive levels and applies the jet colormap. Per-device pipelines
  are cached in `PipelineCache` and shared across clips; per-canvas renderer
  resources are evicted after one unused frame.
- Headless has no spectrogram store or worker and does no spectrogram work
  while idle. PNG export (`spectrogram_render::render_clip_png`,
  `src/spectrogram_render.rs`) renders on demand and uses a CPU colormap that
  must match the shader jet.
- Spectrogram FFT size/averaging are baked per clip at creation from preference
  targets and clamped by the device limit; later preference changes only affect
  new clips. Per-clip settings edits apply all-or-nothing across a selection.
- egui temp IDs include `document_epoch` so stale drag/edit state cannot hit a
  replacement document. Non-ASCII UI glyphs must come from `ui_glyphs::ALL`
  (`src/ui_glyphs.rs`); a test scans all string literals for uncovered glyphs.

### MCP surface

`sdr-gui --mcp stdio` and `sdr-headless` (always MCP over stdio) serve the same
tools over newline-delimited JSON-RPC 2.0 on stdio (`src/mcp.rs`). The protocol
is hand-written, not the async SDK. `docs/mcp.md` documents every tool, the
stable error codes, and the GUI-to-tool coverage matrix; update it (and the
tool-list assertion in `tests/headless_mcp_stdio.rs`) whenever the surface
changes. `sdr-headless` accepts only startup arguments that select the input
source (`--source`, `--synthetic-chunk-size`; `--mcp stdio` is accepted for
compatibility); workflow flags live in MCP tools, not on `sdr-headless`.

Key conventions: long calls (`record_for`, `play_for`,
`processor_wait_until_idle`) are jobs; mutating tools return `busy` while a job
runs or, in the GUI, while a human transport action is active (the policy
applies to queued MCP commands, not direct GUI edits); read-only tools stay
available; errors are `isError: true` with a stable
`structuredContent.error.code`; `generation` guards stale writes. GUI-only
tools such as `viewport_set`, `selection_set`, and `canvas_clip_box_select`
return `unavailable` in headless. Headless creates its own wgpu device with no
window/eframe; in `sdr-gui --mcp stdio`, human-readable output goes to stderr
because stdout carries JSON-RPC.

## Testing and fixtures

- Unit tests are inline `#[cfg(test)]` modules. Integration tests are
  `tests/document_format.rs` (document serialization, fixtures built in memory;
  v2 byte output is asserted deterministic), `tests/headless_mcp_stdio.rs`
  (spawns the real `sdr-headless` binary against `--source synthetic`, isolates
  `XDG_CONFIG_HOME`, asserts the exact tool list, then opens/renders/records),
  and `tests/cli.rs` (spawns `sdr-cli` to verify ordered command execution).
- GPU integration tests are in `tests/` and skip without an adapter; see the
  GPU DSP section below.
- Tracked fixtures are `testing/fixtures/v1_empty.sdr` and
  `testing/fixtures/v1_one_cs8_clip.sdr`, loaded with `include_bytes!`. Large
  `.raw`/`.sdr`/`.png`/`.wav` captures and notebook output in `testing/` are
  untracked; do not commit them.
- `testing/*.py`, `src/bin/fm_bench.rs`, and the `tools/` directory are
  development helpers. `tools/fm_cpu_bench.rs` is a historical baseline that no
  longer compiles against this crate; do not build it.
- `bands.json` is embedded in the GUI at compile time with `include_str!`;
  editing it requires a rebuild and does not affect `sdr-headless`.
- `.gitignore` covers `/target`, `/old` (scratch history), and `.claude`.

## GPU DSP stages

The GPU DSP code in `src/stages/` (re-exported from the crate root) and the
supporting `src/kernels.rs`, `src/fft.rs`, `src/slice.rs`, and `src/error.rs`
modules are an unsafe-free, dependency-light layer with no external DSP
dependency. They always compile, including in `--no-default-features` library
builds. It has two layers:

- **Kernels** (`src/kernels.rs`): WGSL source assembled with
  `format!`. `IoFusion` splices custom input/output fragments into a stage;
  `StageOptions` bakes chunk size, workgroup size, and stage parameter into the
  shader as constants, so stages need no uniforms. Bindings are fixed at group
  0: src, dst, twiddles, window, state. `fft.rs` plans Stockham radix-4/2
  transforms (one radix-2 stage when log2 is odd) and Bluestein for arbitrary
  lengths.
- **Stages** (`src/stages/`): the primary GPU API. Each owns its pipelines,
  bind-group layouts, windows, twiddle tables, scratch requirements, and
  streaming state, and records work through `encode` into a caller-owned
  `CommandEncoder`.

The stage boundary: stages never create a device, submit, or read back; the
application (`core`, `analysis`, headless/GUI) owns devices/queues, buffer
allocation, batching, and every submission. This is why the same code path
works on native and wasm/WebGPU.

Stage API contract (also in `src/stages/mod.rs`):

- Constructors take `&Device` (and `&Queue` only for initial uploads), build
  everything input-independent, and return `Result`. Parameters are baked into
  shaders, so construction compiles them.
- `encode(&mut self, device, input, output, scratch…, &mut CommandEncoder)`
  records only. Inputs are never mutated, so one input may feed several
  stages. Scratch is uninitialized, dead after the call, and shareable
  across stages; distinct scratch arguments to one call must be distinct
  buffers. Run-to-run state is stage-owned, not an `encode` argument.
- `TypedBufferSlice` (`slice.rs`) carries the element type and a 3-D
  `[rows, columns, channels]` shape. Validation checks shape/size, `STORAGE`
  usage, `min_storage_buffer_offset_alignment`, and
  `max_storage_buffer_binding_size`, and rejects 32-bit addressing overflow.
  Route new checks through `stages::shared::BindLimits::check` and
  `stages::shared::bind_slice`.
- One stage instance is one stream: interleaved calls continue its overlap
  state; `reset_state(&mut self, encoder)` records a clear without submitting.
  `SpectrogramPipelines` shares compiled pipelines across independent streams,
  each with its own window/twiddle/overlap buffers. Query
  `chunk_bytes`/`output_size`/`scratch_size`/`flush_len` immediately before
  each call when state or remainders affect them.
- The frame index rides in dispatch `y`, so one call handles at most
  `max_compute_workgroups_per_dimension` frames (65535 baseline); persistent
  state makes splitting across calls seamless.

Signal conventions: complex data is interleaved f32 `[re, im, ...]`; complex
i8 input is normalized by 128 into `[-1, 1)`. The forward transform uses
`e^{-2πi…}` (inverse `e^{+2πi…}`, unnormalized), and the STFT store applies
`1/N`. Windows are periodic Hann. Contiguous `N`-sample chunks overlap 50%,
the first frame is prefixed with silence, `n` chunks produce `2n` frames, and
the trailing half-chunk is retained in state. Bins are DC-centered
(`(k + N/2) & (N-1)`). Spectrogram power is `|X|^2` with no log or clamp.
Chunk sizes are powers of two (`Stft`/`Spectrogram` need at least 2;
`RealStft` at least 4).

The stage set is `Stft`/`Spectrogram`/`ReassignedSpectrogram`/`Istft`,
`RealStft`/`RealIstft`, `Resampler`/`RealResampler`, `FmDemodulator`,
`AmDemodulator`, `RealGain`, `ByteCopy`, `IqConvert`, `SpectrumRegionEdit`,
and the FFT-free `RowPowerSum`/`SpectrumAverager`/`RowQuantiles`/`IqPowerPeak`.

### GPU DSP testing and docs

- The GPU DSP unit tests (FFT plans vs `rustfft`, every generated WGSL module
  validated with `naga`) run with `cargo test --lib`; the GPU integration tests
  in `tests/*_gpu.rs` compare against host references over chunk-size sweeps
  and skip when no adapter exists. CI has no GPU, so that part passes
  vacuously there; a skip is not a pass for new GPU behavior.
- Before finishing a GPU DSP change: `cargo fmt --all`,
  `cargo check --all-targets`, `cargo test`,
  `cargo test --doc`, `cargo doc --no-deps` (warning-free), and
  `cargo check --target wasm32-unknown-unknown --lib --no-default-features`
  (required locally, not CI-enforced).
- Documentation is part of every change. Stage rustdoc has a fixed
  overview / `# Example` / details / `# Buffer contract` order; the GPU DSP
  guide (`docs/gpu-dsp.md`) stays high-level (stage table, short examples,
  design notes). Public items need docs. Doc examples are `no_run` but must
  compile; escape `|` inside Markdown tables. Tests cited in docs must match
  the actual test code.
- Write docs and comments declaratively: describe what the code is and does
  now, not how it got there (no "previously"/"now uses" history). Apply the
  same style in the root crate.
