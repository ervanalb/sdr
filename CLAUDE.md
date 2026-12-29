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
- `cli` — native binary runtime deps (logging, signal handling); implies
  `app`.

The GPU DSP stages and kernels are always compiled; `--no-default-features`
builds the lightweight GPU DSP library (including wasm),
`--no-default-features --features app` adds the application engine without UI
or MCP. The application binaries declare the features they need in
`Cargo.toml` (`required-features`).

## How work is done in this repository

- Backwards compatibility is not required. Change file formats, persisted
  state, JSON APIs, and Rust interfaces freely; do not add compatibility
  shims, migrations, or legacy parsing.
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
- All signal processing code belongs in the library as a stage under
  `src/stages/` (re-exported from the crate root); application modules and
  binaries compose stages rather than shipping their own kernels. Every stage
  has an isolated benchmark in `benches/stages.rs` and a CPU-reference
  correctness test in `tests/stages/<stage>.rs` (the single `stages` test
  target). When adding or changing a stage, update both and run
  `cargo test --test stages` and `cargo bench --bench stages` (filter by name
  substring after `--`).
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
cargo test --test stages
cargo test --test stages stft::stft_complex_f32_all_chunk_sizes # single stage test
cargo bench --bench stages
cargo bench --bench stages -- stft # filtered stage benchmark
cargo test --test document_format header_is_magic_version_3_with_declared_payload_length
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

### Core drive model and centralized state

`SharedState` (`src/core_state.rs`) owns `Mutex<CoreState>`. `CoreState` is
authoritative for the document, immutable chunk repository, undo/redo
snapshots, playback/playhead/recording state, hardware status, spectrogram
metadata and the latest-row handoff store, processed work, processor
histories, derived ADS-B aircraft state, meter readings, and monotonic ID
allocators. Processor histories live directly in `CoreState` (there are no
per-history mutexes); the UI reads them through `SharedState::with_history`,
which briefly takes the same state lock. `Core` (`src/core.rs`) holds an
`Arc<SharedState>` and a `DocumentView` frame snapshot (document metadata,
active clips, document ID, derived status) refreshed under a brief lock at
tick and mutation boundaries; frontends read that snapshot without locking and
take the state lock separately for processor history drawing.

A core tick mirrors direct UI/test control writes into shared state, forwards
hardware parameter/status updates to the coordinator through shared control
state, mirrors transport settings, and (for GPU-less tests only) polls an
inline source and advances the playhead. It never polls hardware, runs GPU
work, captures, generates spectrograms, or meters when the background runtime
is attached. `document_id` is allocated fresh on new/open; ordinary edits keep
it. There is no global document generation or epoch, and no `stale_document`
error.

- GUI: eframe calls one `core.tick()` per frame (`src/bin/main.rs`), then
  renders from the `Core` frame snapshot. Canvas/processor graphics take the
  shared state lock through `SharedState::with_history` while drawing a
  processor history and upload handed-off spectrogram rows to the UI-owned GPU
  buffers outside the lock.
- Headless: MCP commands are drained in a loop of `drain_commands` + tick +
  sleep (`src/bin/headless.rs`). Tick cadence is 5 ms while recording and 20 ms
  idle.
- CLI: `sdr-cli` (`src/bin/cli.rs`) executes its commands in argument order
  through `Core::execute` (and ticks during `record-for`) without using MCP.
- MCP runs on a separate thread and never touches `Core`. It sends
  `CoreCommand` values through `CoreHandle::call`; the owner executes them in
  `drain_commands` (`src/core.rs`). A timed-out/cancelled command is not
  applied late; a command that already started reports an unknown outcome.
- System preferences are validated, normalized, applied, and persisted through
  `Core::set_preferences`; both the GUI and MCP use that path, and batch target
  changes apply to subsequent work without resetting processing. Changing
  preferences, hardware configuration/activation/enumeration, active recording
  clip settings, or region edits on active recording clips is refused while a
  recording is active (`busy`). Transmit clip modifications (rename, move,
  direction, delete, cut, paste, convert, region edit, clip settings, and
  undo/redo touching transmit clips) are refused while playback is active.
- GUI widgets do not mutate the document or hardware directly. They return
  typed `DocumentEditIntent` / `HardwareEditIntent` values from
  `src/ui/canvas.rs` and `src/processor_graphics.rs`; `src/bin/main.rs`
  applies them through `Core::apply_document_edit` /
  `Core::apply_hardware_edit`. Core records undo snapshots, validates edits,
  performs localized invalidation, and wakes the core runtime.

`Analysis` (`src/analysis.rs`) is the core-side handle to the background
runtime in `src/processing.rs`. It holds clones of the GPU device/queue created
by the core thread's own WGPU instance (separate from the UI's eframe
instance), the shared-state handle, and the runtime control handle; hardware
status and runtime failure live in `CoreState`/`CoordinatorControl`. The
runtime threads are:

- **hardware RX workers**: one thread per active SoapySDR receive stream. Each
  worker reads raw samples, consolidates them into approximately
  `processing_batch_target_ms` chunks (nearest power of two), and delivers each
  chunk directly to the core thread as a single `StreamChunkEvent` through the
  source's chunk sink. Workers track normalized active streams through the
  source and always emit chunks while active; there is no capture-demand flag.
  Partial tails are not flushed on stop. `SyntheticSource` uses a single source
  worker with the same rechunking and direct delivery path.
- **core** (`core`): one thread owns the coordinator, `ProcessorEngine`, and
  `SpectrogramEngine` over the core GPU queue. Each loop iteration selects one
  work item from the first non-empty source in strict priority order: TX
  synthesis, queued RX chunks, spectrogram work, processor work, then one-shot
  frontend GPU requests. Control `Wake` messages preserve FIFO order behind
  already-delivered RX chunks. Housekeeping and source polling run on their
  timers before the selection. Headless and CLI modes clear
  `CoreState::spectrogram_handoff`, so the core skips spectrogram computation
  entirely instead of computing rows no UI will draw.
  The coordinator role owns the `SignalSource`, applies hardware parameter
  updates, enumerates/activates devices, and publishes normalized
  `HardwareStatus` on its source-poll cadence. Hardware devices and RX streams
  carry a requested `active` flag plus a runtime `state` enum of
  `inactive`/`active`/`error`. RX streams keep requested tuning fields separate
  from `HardwareRxStreamRuntime` (`state`, cached `RxStreamCapabilities`, and
  `reconfiguring`); the UI renders controls from requested parameters and cached
  capabilities, while the canvas draws bars only for reported-active streams.
  Activating a device reports `active` only after the device open, parameter
  normalization, and every requested-active stream worker activation complete.
  The runtime message enum has four variants: `CapturedWork` (one consolidated
  chunk), `Wake` (reconcile shared-state control requests), `Shutdown`, and
  `OneShot` (a frontend GPU job executed on the core thread at the lowest
  priority). Source attachment, hardware parameter revisions, reset requests,
  recording stops, and runtime failure reporting are written to
  `CoordinatorControl` and reconciled on `Wake`; recording start and stop are
  inferred from `SharedState` recording state, with synchronous stop results
  returned through the control condvar. Frontend-only GPU operations (document
  chunk upload/download, clip conversion, region edits, spectrogram and map PNG
  rendering) go through `Analysis::run_oneshot` so frontend threads never use
  the core device/queue. The UI and core may use different adapters; the GUI
  caps clip validation to the smaller storage-buffer binding limit of the two
  devices. Handled RX chunks upload and DC-block outside the state
  lock and mutate the authoritative document directly under short locks
  (creating recording clips/chunks/trims). The coordinator submits
  `ReceiveMeter` GPU work and blocks for each readback, advancing the filter by
  captured signal duration (sample count over stream sample rate) rather than
  wall-clock gaps between chunks, keeps the playhead at the maximum active
  recording clip extent while hardware streams are active (holding the
  recording start position before the first chunk), falls back to wall-clock
  advancement while recording only when no hardware stream is active, advances
  plain playback with wall-clock time, and on a housekeeping timer performs
  continuous-mode expiry. `Analysis::reset` requests core tracking/meter/DC
  reset through control state after a document replacement;
- **processor and spectrogram work**: `ProcessorEngine` and
  `SpectrogramEngine` (`src/clip_pipeline.rs`) are driven from the core loop
  with work inferred from the document. Each step locks state to compare
  document metadata and committed work records, copies one work item's inputs
  (descriptor/shape plus only the immutable chunk handles intersecting the
  item), unlocks, executes on the GPU, then re-locks to validate document ID,
  versions, consumed chunk IDs, work record, and processor/history instances
  before publishing. Invalidated results are discarded and localized derived
  work is deleted so processing resumes from an earlier valid point. GPU-heavy
  work stays outside the lock: spectrogram pipelines initialize lazily on
  first execution, processor `start_clip`/`end_clip`/reset/drop work and
  engine working-buffer growth run without the state lock, and document load
  takes pre-uploaded chunk handles. Processor histories are applied directly
  under the state lock (no per-history mutex).

### Core-thread GPU blocking (intentional)

The core thread is a coordination thread that schedules GPU work on its single
queue. Work items intentionally block on GPU completion or readback when they
need results (`device.poll(wait_indefinitely())`, `map_async` waits); the core
does not pipeline submissions asynchronously. A single-queue FIFO model is
required to target WebGPU/wasm, and making these waits async would not change
queue ordering or throughput — it would only complicate state validation. This
pattern is intentional and is frequently misreported in reviews; do not
refactor it to async without an explicit design change.

Localized invalidation is synchronous under the state lock: descriptor/content
edits clear only affected spectrogram metadata/batches/work and processor work/history for
that clip; processor parameter processing changes replace that processor's
history and detach its work; deletes remove linked processors and all derived
state; undo/redo restore metadata IDs/versions and clear incompatible derived
work. Removed GPU handles are queued and dropped after unlock.

### Documents, IDs, and serialization

`Document` (`src/document.rs`) is inline metadata: `HashMap<ClipId, Clip>` and
`HashMap<ProcessorId, ProcessorEntry>`, not `Arc<Clip>` or chunk payloads.
`Clip` holds a `ClipDescriptor`, a `ChunkedDeque<ChunkId>` reference list, and
runtime-only `ClipVersions` (`metadata`, `content`,
`processing_descriptor`, `spectrogram_descriptor`) with distinct bump
semantics. `ProcessorEntry` wraps `ProcessorParameters` with
`processing_version` and `display_version`; engines compare integers instead
of deep-comparing parameters. Loaded documents reset all versions to zero.

`ChunkRepository` stores immutable chunks under the full hierarchy
`(DocumentId, ChunkId)`. Chunks have no version: edits mint new chunk IDs, old
chunks remain while referenced by the live document or undo/redo snapshots,
and cleanup removes unreferenced handles only after history no longer
references them. Entity IDs (document, clip, processor, chunk, recording) are
monotonic and never reused within a process; undo restores prior IDs/versions,
paste allocates fresh ones, and new/open allocate a fresh document ID and
remap fresh IDs on load. Snapshot resolution (`ClipData` or engine
`ClipWindow`) copies only immutable chunk handles and metadata, never
`Arc<Clip>`/`Arc::make_mut`.

Chunks captured before a recording's start timestamp are ignored when
appending recording chunks, so queued capture messages from before
`RecordingStart` cannot join the new clip. The loader receives pre-uploaded
chunk handles (`CoreState::upload_stored_chunks` runs in the core one-shot
queue) and performs no GPU work under the state lock.

Serialization is a separate schema (`StoredDocument`/`StoredClip`/
`StoredChunk`) in format v3: a 16-byte `"SDR\0"` version-3 header plus a
postcard payload, written atomically via temp file + fsync + rename. It stores
metadata and raw chunk payloads, never runtime versions or document IDs; the
loader validates descriptors/device limits, assigns fresh IDs, remaps
associations, and constructs processor histories. There is no legacy v1/v2
compatibility. Preferences and channel plans are separate system JSON files,
never stored in `.sdr`.

### Processors and GPU work

`ProcessorHistory` slots live directly in `CoreState` (`ProcessorHistorySlot
{ history: Box<dyn ProcessorHistory>, instance_id }`) behind the shared state
mutex; creation is synchronous when a processor is added or its processing
version changes, and UI drawing accesses them through
`SharedState::with_history`. `SpecificProcessorParameters::create_processor`
runs on the core thread (engine-owned hot processors), while `create_history`
runs in state. Processor outputs are buffered during a work item and published
through `ProcessorHistory::apply_output` only after validity checks under the
state lock; reset/clear methods keep history consistent with localized
invalidation.

The `Processor` trait (`src/processor/mod.rs`) owns the per-clip GPU lifecycle
(`start_clip`, `begin_batch`, `flush_clip`, `reset`, `reset_clip`,
`end_clip`) and exposes `take_outputs`. `ProcessorHistory` and `ProcessorUi`
supply per-type history/UI. Processor type metadata (display name, stable key,
and default constructor) comes from one macro table in
`src/processor/mod.rs`. `processing_version` changes (enabled, association,
start/end, specific parameters) recreate the engine processor and state
history; display-only name changes preserve state. A disabled processor has no
instance/history and never reports idle.

Clip conversion and in-place Zero/Noise region edits (`src/clip_convert.rs`)
run entirely on the GPU: input batches are copied from stored chunk buffers,
the spectrum mask or output sample-format conversion is a GPU kernel, and
results are written directly into new or copied chunk buffers without host
readbacks. Analysis batch streams (`src/clip_pipeline.rs`) assemble each batch
directly from the clip's GPU chunks copied through a windowed handle snapshot.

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

- The core and UI have separate WGPU instances and share no GPU buffers.
  `CoreState::spectrogram_views` holds CPU-only `SpectrogramViewMeta` records;
  the core spectrogram pipeline computes one ~15 ms batch and reads back
  averaged power rows plus adaptive levels into the shared
  `SpectrogramBatchStore` over system memory for GUI mode. The store keeps
  only the latest rows per clip, keyed by first row: a new generation replaces
  the clip's rows and overlapping batches replace the rows they cover, so
  memory stays bounded by the current spectrogram even when the UI is not
  polling. `Core::take_spectrogram_updates` moves the pending rows out under
  the lock, and `DocumentGraphics::process` uploads them to UI-owned GPU
  buffers after unlocking.
- Live clip pipeline (`src/spectrogram_pipeline.rs`, driven by
  `SpectrogramEngine` in `src/clip_pipeline.rs`): `Spectrogram` (from `src/stages`) →
  `SpectrumAverager` → `RowQuantiles` → `SpectrogramLevels`, then averaged
  rows and levels are read back for handoff. The UI `ClipGraphics`
  (`src/document_graphics.rs`) owns per-clip tile segment buffers (256 rows;
  a new tile's first row duplicates the previous tile's last row) and the
  levels buffer used by the waterfall shader.
- Drawing uses an `egui_wgpu` paint callback into `WaterfallRenderer`
  (`src/waterfall_renderer/`), whose shader converts f32 power to dB with
  per-clip adaptive levels and applies the jet colormap. Per-device pipelines
  are cached in `PipelineCache` and shared across clips; per-canvas renderer
  resources are evicted after one unused frame.
- Headless and CLI compute no spectrograms at all; PNG export runs on demand
  through `spectrogram_render::render_clip_png` (`src/spectrogram_render.rs`)
  on the core thread's one-shot queue from a resolved `ClipData` snapshot and
  uses a CPU colormap that must match the shader jet.
- Spectrogram FFT size/averaging are baked per clip at creation from preference
  targets and clamped by the device limit; later preference changes only affect
  new clips. Per-clip settings edits apply all-or-nothing across a selection.
- egui temp IDs include `document_id` so stale drag/edit state cannot hit a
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
runs, and in every mode dangerous mutations are refused with `busy` while
recording (preferences, hardware configuration/activation/enumeration, active
clip settings/region edits) or while playback is active and the command would
modify a transmit clip; in the GUI all mutating MCP commands return `busy`
while a human transport action is active (that policy applies to queued MCP
commands, not direct GUI edits); read-only tools stay available; errors are
`isError: true` with a stable `structuredContent.error.code`. Mutating tools address clip/processor IDs
directly and report `not_found` for missing entities; there is no document
generation or `stale_document` error. `processor_wait_until_idle` accepts an
optional caller-defined `target_revision` echoed in its result (default:
current document ID). GUI-only tools such as `viewport_set`, `selection_set`,
and `canvas_clip_box_select` return `unavailable` in headless. Headless
creates its own wgpu device with no window/eframe; in `sdr-gui --mcp stdio`,
human-readable output goes to stderr because stdout carries JSON-RPC.

## Testing and fixtures

- Unit tests are inline `#[cfg(test)]` modules. Integration tests are
  `tests/document_format.rs` (version-3 header/validation, in-memory round trips, fresh IDs, zeroed versions, typed load errors), `tests/headless_mcp_stdio.rs`
  (spawns the real `sdr-headless` binary against `--source synthetic`, isolates
  `XDG_CONFIG_HOME`, asserts the exact tool list, then opens/renders/records),
  and `tests/cli.rs` (spawns `sdr-cli` to verify ordered command execution).
- GPU stage correctness tests are grouped in `tests/stages/` as one
  integration test target (`tests/stages/main.rs` plus one module per stage,
  sharing `tests/common/mod.rs`). Each stage's module checks its outputs
  against a CPU reference algorithm and skips without a wgpu adapter. Run the
  whole group with `cargo test --test stages` or filter a single module/test
  by name. Isolated stage benchmarks live in `benches/stages.rs`; see the GPU
  DSP section below.
- Tracked fixture is `testing/fixtures/v3_one_cs8_clip.sdr` (version-3 format),
  opened by the headless integration test. v1/v2 documents are unsupported.
  Large `.raw`/`.sdr`/`.png`/`.wav` captures and notebook output in `testing/`
  are untracked; do not commit them.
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

All signal-processing algorithms live in the library as stages under
`src/stages/`; application code composes them instead of adding its own
kernels. The stage set is `Stft`/`Spectrogram`/`ReassignedSpectrogram`/`Istft`,
`RealStft`/`RealIstft`, `Resampler`/`RealResampler`, `FmDemodulator`,
`AmDemodulator`, `RealGain`, `ComplexPower`, `CrossCorrelator`,
`PeakDetector`, `Slicer`, `ByteCopy`, `IqConvert`, `SpectrumRegionEdit`,
`DcBlocker`, `SpectrogramLevels`, and the FFT-free
`RowPowerSum`/`SpectrumAverager`/`RowQuantiles`/`IqPowerPeak`. `DcBlocker`
and `SpectrogramLevels` share the EMA segment-scan WGSL helpers and geometry
in `src/stages/ema.rs`.

Every stage has two companions: a correctness test in
`tests/stages/<stage>.rs` that compares the GPU output against a CPU
algorithm (the whole group runs as the single `stages` test target via
`cargo test --test stages`), and an isolated benchmark entry in
`benches/stages.rs` (`cargo bench --bench stages`, optionally filtered by
name). Adding a stage means adding its module to `tests/stages/main.rs`, its
benchmark to `benches/stages.rs`, and updating `docs/gpu-dsp.md` and the
stage table in `src/stages/mod.rs`.

### GPU DSP testing and docs

- The GPU DSP unit tests (FFT plans vs `rustfft`, every generated WGSL module
  validated with `naga`) run with `cargo test --lib`; the GPU stage
  correctness tests in `tests/stages/` compare against CPU reference
  implementations over chunk-size sweeps and skip when no adapter exists. CI
  has no GPU, so that part passes vacuously there; a skip is not a pass for
  new GPU behavior. `benches/stages.rs` measures each stage in isolation on
  representative data.
- Before finishing a GPU DSP change: `cargo fmt --all`,
  `cargo check --all-targets`, `cargo test --test stages`, `cargo test`,
  `cargo bench --bench stages`, `cargo test --doc`, `cargo doc --no-deps`
  (warning-free), and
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
