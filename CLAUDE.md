# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A Cargo workspace for a software-defined-radio application and the GPU signal
processing it is built on:

- Root `sdr` crate: the desktop app (`src/bin/main.rs` → `sdr-gui`), a headless
  frontend (`src/bin/headless.rs` → `sdr-headless`), the library, and
  integration tests.
- `wgpu-sdr/`: a self-contained GPU DSP library (WGSL kernels + processors) with
  its own manifest, docs, tests, and licenses. The two crates are versioned and
  published independently; `sdr` depends on it by path.

The workspace shares one root `target/` and one `Cargo.lock`. Do not add a
nested lockfile. `README.md` covers the layout and licenses; `docs/mcp.md` is
the checked-in source of truth for the MCP tool surface.

## How work is done in this repository

- Use sub-agents for substantial work, each isolated in its own git worktree
  (Claude Code keeps these under `.claude/worktrees/`, which is ignored).
- One ticket per branch, named `ticket/<id>-<slug>`, branched from `main` and
  merged back with a merge commit (see `git log --first-parent`). Keep a
  worktree to one coherent ticket; do not mix unrelated changes.
- Run `cargo fmt --all`, `cargo check --workspace`, and the relevant tests
  before committing. Stage only the change's files; never commit `target/`,
  `old/`, captures, or rendered output.
- Do not write tests for UI changes. Update existing tests that no longer
  compile or encode superseded behavior, but do not add new coverage for
  layout, drawing, or interaction changes.
- Whenever implementing a UI element to pick a time or frequency, use the
  custom unit-aware widgets in `src/ui.rs` (`frequency_drag_value` /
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
cargo check --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets

cargo test -p sdr
cargo test -p wgpu-sdr
cargo test -p sdr --test headless_mcp_stdio
cargo test -p sdr document_format::v1_empty_fixture_loads   # single test
cargo test -p wgpu-sdr stft_complex_f32_all_chunk_sizes      # single GPU test
cargo test --doc -p wgpu-sdr
cargo doc --no-deps -p wgpu-sdr

cargo run --bin sdr-gui
cargo run --bin sdr-headless -- --source synthetic --mcp stdio
cargo run --release --bin fm_bench -- --input FILE.sdr --seconds 1 --processors 1
```

Build requirements (see `.github/workflows/ci.yml`): `pkg-config`, `clang`,
ALSA (`libasound2-dev`), SoapySDR (`libsoapysdr-dev`), plus Wayland/X11
development headers. A real radio is not needed; tests use `SyntheticSource`.

GPU integration tests obtain an adapter through `wgpu-sdr/tests/common/mod.rs`
and silently skip when none is available (including in CI, which has no GPU).
A skip is not a pass for new GPU behavior, but keep the suite runnable
headless. `[profile.dev] opt-level = 3` makes debug builds comparatively heavy.

## Architecture

### Core drive model

`Core` (`src/core.rs:365`) is the frontend-agnostic owner of the hardware
source, `ActiveDocument`, `Analysis`, preferences, playhead/playback state, the
GUI viewport, and revision counters. It is synchronous and single-threaded (not
`Send`). Every frontend drives it through `tick_at` (`src/core.rs:489`), which
runs in this order: hardware poll → recording/document feed → playhead advance
→ document update → generation bump if the clip count changed → analysis
processing → loop expiry.

- GUI: eframe calls one `core.tick()` per frame (`src/bin/main.rs`).
- Headless: a loop of `drain_commands` + tick + sleep (`src/bin/headless.rs`).
  Tick cadence is 5 ms while recording and 20 ms idle (`src/core.rs:43`).
- MCP runs on a separate thread and never touches `Core`. It sends
  `CoreCommand` values through `CoreHandle::call`; the owner executes them in
  `drain_commands` (`src/core.rs:346`). A timed-out/cancelled command is not
  applied late; the caller is told the outcome is unknown and must re-query.

`Analysis` (`src/analysis.rs:389`) owns the GPU worker thread, a
`ProcessingEpoch`, and cursors. The owner bumps the epoch when a change
invalidates history; the worker checks it at chunk boundaries and before
flushes, abandons stale work without submitting, then restarts from the newest
snapshot. Cursors are per-clip (`Before`/`Index`/`After`) plus a shared
preprocessor cursor and private per-processor cursors. Deleted/expired clips,
descriptor changes, non-continuation edits, and late-added processors force
restarts (a new processor owes a catch-up pass from the document start).

### Documents and IDs

`ActiveDocument` (`src/document.rs:710`) wraps `Document` (BTreeMaps of
`Arc<Clip>` and processor parameters) plus runtime state: active clips,
spectrogram targets, id factories, recording bookkeeping. Clips are
copy-on-write via `Arc::make_mut`, so document snapshots cloned to the analysis
worker share unchanged clips.

- Chunks live in `ChunkedDeque<Chunk>` (`src/chunked_deque.rs`): fixed 256-slot
  arrays addressed by logical `isize` indices. `ClipDescriptor.chunk_size`
  (hardware samples per chunk) is unrelated to that internal 256.
- Clip/processor/recording/stream IDs are document-scoped monotonic `u64`s;
  the loader rejects IDs above 2^24. A recording is live based on an `Rc`
  canary, not on map membership.
- `generation` is the structural revision authority: every structural edit
  bumps it exactly once. MCP writes carry it; a mismatch returns
  `stale_document`. `document_epoch` bumps only when the document is replaced
  (IDs restart), and frontends reset per-document UI state on it.
- Document format v2 is a 16-byte header (`"SDR\0"`, version 2, flags/length)
  followed by a postcard payload, written atomically via temp file + fsync +
  rename. v1 is legacy bincode with three probed layouts. Preferences and
  channel plans are separate system JSON files, never stored in `.sdr`.

### Processors and GPU work

The `Processor` trait (`src/processor/mod.rs:161`) owns parameter
recombination and per-processor history. Instances are recreated when
type-specific parameters or the associated clip change; name/enabled changes
keep state. A disabled processor has no instance and never reports idle.

The FM chain (`src/processor/fm.rs`) is STFT → per-channel work → ISTFT /
resample. All channels attached to a processor group and clip share one
front-end STFT through a `ClipChain` registry; batches are whole FFT frames
sized by `processing_batch_target_ms` (default 15 ms, clamped 5–200), with one
queue submission per batch. Late-joining channels replay a bounded retained
span rather than re-running the whole clip.

### Spectrogram and GUI rendering

`Viewport` (`src/ui.rs:246`) is the single source of truth for time/frequency
geometry (X = time, Y = negated frequency); all canvas, overlay, and tile
geometry is in figure-local pixels.

- Each GUI frame calls `DocumentGraphics::process` (`src/document_graphics.rs:331`),
  the only per-frame spectrogram compute. Rebuilds are resumable with a 15 ms
  per-frame budget, at most four 15 ms units per frame, and old tiles are
  released before replacements are allocated so memory accounting sees one
  tile set.
- Live clip pipeline (in `document_graphics.rs`): `wgpu_sdr::Spectrogram` →
  `SpectrumAverager` → `RowQuantiles` → app-specific `SpectrogramLevels`, then
  rows are copied into a 4096-row segment buffer. Tiles hold 256 rows and must
  fit `max_storage_buffer_binding_size`; a new tile's first row duplicates the
  previous tile's last row so segments stay continuous.
- Drawing uses an `egui_wgpu` paint callback into `WaterfallRenderer`
  (`src/waterfall_renderer/`), whose shader converts f32 power to dB with
  per-clip adaptive levels and applies the jet colormap. Per-device pipelines
  are cached in `PipelineCache` and shared across clips; per-canvas renderer
  resources are evicted after one unused frame.
- Headless does no spectrogram work while idle. PNG export
  (`spectrogram_render::render_clip_png`, `src/spectrogram_render.rs:114`)
  renders on demand and uses a CPU colormap that must match the shader jet.
- Spectrogram FFT size/averaging are baked per clip at creation from preference
  targets and clamped by the device limit; later preference changes only affect
  new clips. Per-clip settings edits apply all-or-nothing across a selection.
- egui temp IDs include `document_epoch` so stale drag/edit state cannot hit a
  replacement document. Non-ASCII UI glyphs must come from `ui_glyphs::ALL`
  (`src/ui_glyphs.rs`); a test scans all string literals for uncovered glyphs.

### MCP surface

`sdr-gui --mcp stdio` and `sdr-headless --mcp stdio` serve the same tools over
newline-delimited JSON-RPC 2.0 on stdio (`src/mcp.rs`). The protocol is
hand-written, not the async SDK. `docs/mcp.md` documents every tool, the stable
error codes, and the GUI-to-tool coverage matrix; update it (and the tool-list
assertion in `tests/headless_mcp_stdio.rs`) whenever the surface changes.

Key conventions: long calls (`record_for`, `play_for`,
`processor_wait_until_idle`) are jobs; mutating tools return `busy` while a job
or human transport action is active while read-only tools stay available;
errors are `isError: true` with a stable `structuredContent.error.code`;
`generation` guards stale writes. `viewport_set` is GUI-only and returns
`unavailable` in headless. Headless creates its own wgpu device with no
window/eframe; under `--mcp stdio`, human-readable output goes to stderr.

## Testing and fixtures

- Unit tests are inline `#[cfg(test)]` modules. Integration tests are
  `tests/document_format.rs` (document serialization, fixtures built in memory;
  v2 byte output is asserted deterministic) and `tests/headless_mcp_stdio.rs`
  (spawns the real `sdr-headless` binary against `--source synthetic`, isolates
  `XDG_CONFIG_HOME`, asserts the exact tool list, then opens/renders/records).
- GPU integration tests are in `wgpu-sdr/tests/` and skip without an adapter;
  see the `wgpu-sdr` section below.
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

## wgpu-sdr

A self-contained, unsafe-free GPU DSP crate (`#![forbid(unsafe_code)]`,
`missing_docs` and `missing_debug_implementations` warnings) with no external
DSP dependency. It has two layers:

- **Kernels** (`wgpu-sdr/src/kernels.rs`): WGSL source assembled with
  `format!`. `IoFusion` (`kernels.rs:145`) splices custom input/output
  fragments into a stage; `StageOptions` (`kernels.rs:180`) bakes chunk size,
  workgroup size, and stage parameter into the shader as constants, so stages
  need no uniforms. Bindings are fixed at group 0: src, dst, twiddles, window,
  state. `fft.rs` plans Stockham radix-4/2 transforms (one radix-2 stage when
  log2 is odd) and Bluestein for arbitrary lengths.
- **Processors** (`wgpu-sdr/src/processors/`): the primary API. Each owns its
  pipelines, bind-group layouts, windows, twiddle tables, scratch
  requirements, and streaming state, and records work through `encode` into a
  caller-owned `CommandEncoder`.

The crate boundary: `wgpu-sdr` never creates a device, submits, or reads back;
the `sdr` app owns devices/queues, buffer allocation, batching, and every
submission. This is why the same code path works on native and wasm/WebGPU.

Processor API contract (also in `processors/mod.rs:34`):

- Constructors take `&Device` (and `&Queue` only for initial uploads), build
  everything input-independent, and return `Result`. Parameters are baked into
  shaders, so construction compiles them.
- `encode(&mut self, device, input, output, scratch…, &mut CommandEncoder)`
  records only. Inputs are never mutated, so one input may feed several
  processors. Scratch is uninitialized, dead after the call, and shareable
  across processors; distinct scratch arguments to one call must be distinct
  buffers. Run-to-run state is processor-owned, not an `encode` argument.
- `TypedBufferSlice` (`slice.rs:62`) carries the element type and a 3-D
  `[rows, columns, channels]` shape. Validation checks shape/size, `STORAGE`
  usage, `min_storage_buffer_offset_alignment`, and
  `max_storage_buffer_binding_size`, and rejects 32-bit addressing overflow.
  Route new checks through `processors::shared::check_bindable`/`bind_slice`.
- One processor instance is one stream: interleaved calls continue its overlap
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

The processor set is `Stft`/`Spectrogram`/`ReassignedSpectrogram`/`Istft`,
`RealStft`/`RealIstft`, `Resampler`/`RealResampler`, `FmDemodulator`,
`AmDemodulator`, `RealGain`, and the FFT-free
`RowPowerSum`/`SpectrumAverager`/`RowQuantiles`/`IqPowerPeak`.

### wgpu-sdr testing and docs

- `cargo test -p wgpu-sdr` runs unit tests (FFT plans vs `rustfft`, every
  generated WGSL module validated with `naga`) plus GPU integration tests that
  compare against host references over chunk-size sweeps and skip when no
  adapter exists. CI has no GPU, so that part passes vacuously there; a skip
  is not a pass for new GPU behavior.
- Before finishing a `wgpu-sdr` change: `cargo fmt --all`,
  `cargo check --all-targets`, `cargo test -p wgpu-sdr`,
  `cargo test --doc -p wgpu-sdr`, `cargo doc --no-deps -p wgpu-sdr`
  (warning-free), and `cargo check --target wasm32-unknown-unknown` (required
  locally, not CI-enforced).
- Documentation is part of every change. Processor rustdoc has a fixed
  overview / `# Example` / details / `# Buffer contract` order; the README
  stays high-level (processor table, short examples, design notes). Public
  items need docs. Doc examples are `no_run` but must compile; escape `|`
  inside Markdown tables. Tests cited in docs must match the actual test code.
- Write docs and comments declaratively: describe what the code is and does
  now, not how it got there (no "previously"/"now uses" history). Apply the
  same style in the root crate.
