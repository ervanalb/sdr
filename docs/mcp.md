# MCP surface and GUI coverage

This document is the checked-in source of truth for the MCP tool surface and
for how each GUI action is exposed to an agent. It accompanies tickets 0015
(core/headless/basic tools), 0016 (jobs and time-based tools), 0017/0081
(offscreen PNG rendering), and 0018 (coverage and stdio integration tests).

`sdr-headless` (MCP over stdio on startup) and `sdr-gui --mcp stdio` serve the
same tools over newline-delimited JSON-RPC 2.0 on stdio. Headless mode has no
window and computes no spectrograms at all; headless and CLI spectrograms are
computed only for an explicit `spectrogram_render_png` call (the GUI computes
waterfall spectrograms for display). For one-shot commands without MCP, use
[`sdr-cli`](cli.md).

## Conventions

- Clip, processor, and document IDs are monotonically allocated `u64` values
  that are never reused; loading or creating a document allocates a fresh
  document ID and remaps loaded clip/processor IDs to fresh IDs. Undo restores
  previous IDs/versions; paste allocates fresh IDs. Mutating document tools act
  on the named current entities and report `not_found` if an entity vanished.
- Long calls (`record_for`, `play_for`, `processor_wait_until_idle`) wait for
  completion by default and return a job result. `job_status` and `job_cancel`
  poll or abort them; `notifications/cancelled` is honored.
- While a job runs, mutating tools are refused with `busy`; read-only tools
  remain available. In every mode, preferences, hardware configuration,
  stream activation, and hardware enumeration are refused while recording;
  edits to active recording clips and region edits on them are refused; and
  edits to transmit clips (rename, move, direction, delete, cut, paste,
  convert, region edit, and undo/redo that touches them) are refused while
  playback is active. In GUI mode all mutating tools are additionally refused
  with `busy` while a human playback/recording action is active.
- A transport job stops only the action it started. While it owns the
  transport, the GUI Record and Play controls are refused (they cannot join an
  agent action). The GUI Stop button is allowed: it takes ownership and ends
  the action, after which the job reports the observed state without stopping
  anything newer. `record_for` still returns the clips finalized by that
  external stop.
- A failed tool call returns MCP `isError: true`, with the structured error in
  `structuredContent.error` and a JSON text block.

### Error codes

`code` is stable API. Additional context fields may accompany it.

| Code | Meaning |
|---|---|
| `invalid_argument` | Missing, malformed, or out-of-range argument. |
| `not_found` | Unknown clip, processor, device, stream, or job. |
| `busy` | A transport action, a recording/playback-time restriction, or another long-running job is active. |
| `unavailable` | The requested capability is absent (for example no GPU). |
| `hardware` | The hardware source reported a failure. |
| `io` | A document or PNG path could not be read or written. |
| `recording_not_finalized` | A document switch could not finalize the capture. |

## Tool surface

### Application

| Tool | Arguments | Result |
|---|---|---|
| `app_status` | none | `mode`, `document_id`, document counts, playback, hardware, analysis, preferences, and `running_jobs`. |
| `app_shutdown` | none | Stops capture, saves preferences, and ends the session. |
| `ping` | none | `{ "pong": true }`. |

### Hardware

| Tool | Arguments | Result |
|---|---|---|
| `hardware_enumerate` | none | Requests a fresh scan on the next core tick; returns `{ "enumerate_requested": true }`. Refused with `busy` while recording. |
| `hardware_list` | none | Hardware state (alias of `hardware_get_state`). |
| `hardware_get_state` | none | Devices, RX and TX streams, active RX streams, and the last hardware error. Each device reports its `id`, a minimal unambiguous display `name`, identity fields (`device_type`, `product`, `serial`), a requested `active` flag, and a runtime `state`: `"inactive"`, `"active"`, or `{"error": "..."}`. Each RX stream reports requested parameters (including `active`, `frequency`, `sample_rate`, `bandwidth`, `gains`, `sample_format`, `full_scale`, and `dc_block`) plus a runtime `state`: `"inactive"`, `"active"`, or `{"error": "..."}`. Each TX stream reports the same requested parameters except `dc_block`, plus its runtime `state`; activating a TX stream tunes the device channel and starts its dedicated transmit worker thread, which opens the stream on the first queued packet, keeps it active while queued or buffered samples play at the stream sample rate, and deactivates it once they drain. The coordinator fills the transmit buffer ahead of the playhead from transmit-direction clips. Cached capabilities remain under `capabilities` (`sample_rate_min`/`max`, `frequency_min`/`max`, `bandwidth_min`/`max`, `native_sample_format`, `native_full_scale`, `available_sample_formats`, and gain ranges), and `reconfiguring` is true while a requested restart is being applied. |
| `hardware_configure` | `device_id?`, `direction?` (`rx` default, `tx`), `stream_index?`, `frequency?`, `sample_rate?`, `bandwidth?`, `gains?` (name to dB), `sample_format?` (`i8`/`i16`/`f32`), `full_scale?` (positive normalization value), `dc_block?` (RX only), `active?` | Validated hardware state. All values are checked before any field changes. A stream is initializing when `active` is true and `state` is `"inactive"`; cached capabilities are available under `capabilities` once the device has been opened, and `reconfiguring` marks an in-progress stream restart. `dc_block` is rejected for TX streams. Refused with `busy` while recording. |
| `hardware_set_active` | `device_id?`, `direction?` (`rx` default, `tx`), `stream_index?`, `active` (required) | Hardware state. With no `stream_index`, targets the device. Refused with `busy` while recording. |

Hardware settings for known radios and the user's preferences are persisted in
`state.json` beside `preferences.json` in the user config directory and
restored at startup; hardware settings are restored when a radio is
enumerated at startup or reconnects. Saved devices and enumerated devices are
matched at the lowest unambiguous identity tier: device type, then device type
and product, then device type, product, and serial; the same minimal
unambiguous form names devices in the GUI. The file records each device's
identity, active flag, and per-stream active state, frequency, sample rate,
bandwidth, gains, sample format, full scale, and DC block, along with the
mirrored preferences; the synthetic headless source does not read or write the
hardware state.

### Viewport

The viewport is GUI canvas state. The visible frequency range is saved to
`state.json` on shutdown and restored at startup (suppressing the startup
hardware-channel auto-fit); the time range is not persisted. `sdr-headless`
advertises the same tools but `viewport_set` returns `unavailable`, and
center/span fields are omitted from `viewport_get` because no canvas is drawn.

| Tool | Arguments | Result |
|---|---|---|
| `viewport_get` | none | `mode`, the raw transform (`translation_x/y`, `scale_x/y`), and `center_time`, `time_span`, `center_frequency`, `frequency_span` once the GUI canvas has drawn. |
| `viewport_set` | `center_frequency?`, `frequency_span?`, `center_time?`, `time_span?` | Updated viewport. Omitted fields keep their current values, so zooming does not retune and retuning does not zoom. Spans are positive document-unit ranges across the canvas. |

### Map

The pop-out map panel is GUI-only view state stored on the core. Opening it
parses the downloaded Natural Earth 1:10m layers (Admin 0, Admin 1, populated
places, lakes, rivers, and roads) on a background thread into GPU buffers;
closing it frees both CPU labels and GPU buffers. The panel renders an
orthographic north-up globe: north is up at the view center, the whole sphere
and its curvature are visible, and the far hemisphere is clipped. The view
`scale` is logical pixels per degree at the globe center. Place labels, roads,
and rivers use Natural Earth `MIN_ZOOM` values so they thin out when zoomed
out; line segments are filtered in the GPU line shader from a per-segment zoom
buffer. The map archives live in `<config>/sdr/maps/` beside `state.json`. Map data loading, downloading, and
`map_render_png` are available in both GUI and headless modes; the panel
open/view tools are GUI only and return `unavailable` in headless. Aircraft
derived from ADS-B output are listed in a left panel of the map, drawn with
always-on traces and labels, and summarized in a right detail panel when
selected; clicking a detail field or trace dot selects the associated ADSB
message, and clicking a trace seeks the playhead while stopped.

| Tool | Arguments | Result |
|---|---|---|
| `map_get_state` | none | `mode`, `open` (false in headless), `downloaded_files`, `load_status` (`closed`/`missing`/`loading`/`loaded`/`failed`), optional `load_error`, `memory_bytes`, `view` (`center_lon`, `center_lat`, `scale`, `zoom`; scale/zoom are null before the panel draws), and `download` (`status` `idle`/`running`/`completed`/`failed`, plus `layer_index`, `layer_count`, `layer`, `downloaded_bytes`, `layer_downloaded_bytes`, `layer_total_bytes`, `fraction` while running, or `error` on failure). |
| `map_set_open` | `open` | Opens or closes the pop-out map panel; returns the map state. GUI only. |
| `map_set_view` | `center_lon?` (-180..180), `center_lat?` (-90..90), `scale?` (0.01..65536 logical pixels per degree at the globe center) | Updates any supplied view fields (omitted fields keep their values) and returns the map state. GUI only. |
| `map_download` | none | Starts downloading or re-downloading all six Natural Earth archives; returns the map state plus `started`. Progress is reported by `map_get_state`. |
| `map_render_png` | `bounds?` (`[min_lon, min_lat, max_lon, max_lat]` in degrees), `width?` (16..4096, default 1024), `height?` (16..4096, default 512), `output?` (optional PNG path) | Returns an MCP `image` content block (`image/png`) plus metadata: `width`, `height`, `bounds`, `center_lon`, `center_lat`, `scale` (logical pixels per degree at the globe center), `radius_px`, `png_bytes`, and `output` when saved. Renders the same orthographic globe as the panel, centered on the bounds midpoint and zoomed so the bounds fit; with bounds omitted it uses the current GUI view when the map panel is open and drawn, otherwise a whole-world globe. Populated-place dots are included but text labels are omitted. |

### Selection

Canvas selection is GUI view state. `selection_get` returns the current sorted
clip IDs and a selection revision (empty in headless). The mutating selection
tools are GUI-only and fail with `unavailable` in headless; the GUI-only
`canvas_clip_box_bounds`, `canvas_clip_box_select`, and
`clip_edit_dialog_get_state` tools fail the same way, while `convert_dialog_get_state`
and `clip_region_get` are read-only and remain available.

| Tool | Arguments | Result |
|---|---|---|
| `selection_get` | none | `clip_ids`, `selection_revision`. |
| `selection_set` | `clip_ids` | Replaces the selection; returns `clip_ids` and `selection_revision`. |
| `canvas_box_select` | `start_time`, `start_frequency`, `end_time`, `end_frequency` (document corners), `additive?` | Updates the selection with the same box-selection predicate as the canvas. A vertical-only drag ignores time, a horizontal-only drag ignores frequency; dragging down-and-right selects only fully enclosed clips, other directions select touching clips. Returns `clip_ids`, `time_range`, `frequency_range`, and `fully_inside`. |
| `canvas_clip_box_bounds` | `clip_id`, `start_time`, `start_frequency`, `end_time`, `end_frequency` (document corners) | Computes the conversion-dialog bounds for a within-clip box drag. A vertical-only drag returns `time_range: null`; a horizontal-only drag returns `frequency_range: null`. |
| `canvas_clip_box_select` | `clip_id`, `start_time`, `start_frequency`, `end_time`, `end_frequency` (document corners) | Applies a within-clip box drag and persists the resulting selection region on the clip; an axis-only drag uses the clip's edge for the missing axis. Returns the same bounds plus `region_set`. The region is drawn draggable on the canvas and pre-fills the clip's Convert, Zero, and Noise dialogs. |
| `clip_region_get` | none | `{ regions: [{ clip_id, time_start, time_end, frequency_low, frequency_high }] }` for the clips that have a persisted selection region. |
| `convert_dialog_get_state` | none | `{ open, clip_id?, time_start?, time_end?, frequency_low?, frequency_high?, delta_t?, stft_size?, datatype?, full_scale?, keep_original?, error?, dialogs }`. Top-level fields mirror the first open dialog (by clip id) for compatibility; `dialogs` lists every open conversion dialog with those fields. Open dialogs always report concrete numeric time and frequency bounds; clearing a bound field restores the corresponding clip edge. `delta_t` is the time offset applied to the new clip's placement. |
| `clip_edit_dialog_get_state` | none | `{ open, kind?, clip_id?, time_start?, time_end?, frequency_low?, frequency_high?, stft_size?, error?, dialogs }` for the GUI Zero/Noise in-place edit dialogs. `kind` is `zero` or `noise`; `dialogs` lists every open edit dialog. GUI only. |

### Document

| Tool | Arguments | Result |
|---|---|---|
| `document_new` | none | New document state. |
| `document_open` | `path` | Loaded document state. |
| `document_save` | `path` | `{ saved }`. |
| `document_get_state` | none | `document_id`, clips, processors, spectrogram targets, playback, `can_undo`, `can_redo`, `clipboard_clip_count`. |
| `document_list_clips` | none | `clips`, each with its `direction` (`receive`/`transmit`). |
| `document_get_clip` | `clip_id` | One clip descriptor (including `direction`) and chunk/time range. |
| `document_delete_clips` | `clip_ids` | `{ deleted }`. Active recording clips are refused; transmit clips are refused while playback is active. Transmit clips are ineligible for processor analysis. |
| `document_copy_clips` | `clip_ids` | `{ copied, clipboard_count }`. Copies into the session clipboard without changing the document. |
| `document_cut_clips` | `clip_ids` | `{ cut, clipboard_count }`. Active recording clips are refused; transmit clips are refused while playback is active. |
| `document_paste_clips` | `time?` | `{ pasted, clips }`. Pastes the clipboard with the earliest copied clip's retained start at `time` (default: playhead), preserving relative timing. Pasting transmit clips is refused while playback is active. |
| `document_undo` | none | `{ undone, can_undo, can_redo }`. Reverts the previous whole-document snapshot. Refused while recording or while playback is active and the undo would touch a transmit clip. |
| `document_redo` | none | `{ redone, can_undo, can_redo }`. Refused while recording or while playback is active and the redo would touch a transmit clip. |
| `document_set_clip_name` | `clip_id`, `name` | `{ clip_id, name }`. Renaming a transmit clip is refused while playback is active. |
| `document_set_clip_direction` | `clip_id`, `direction` (`receive`/`transmit`) | `{ clip_id, direction }`. Changes the clip's receive/transmit role; active recording clips are refused, and changing a transmit clip (or to transmit) is refused while playback is active. Recording clips are created with `receive`; converted clips inherit the source clip's direction. Receive clips are eligible for processor analysis; transmit clips are excluded and their derived processor work/history is invalidated. Switching back to receive re-runs analysis. |
| `document_move_clips` | `clip_ids`, `time_delta?`, `frequency_delta?` | `{ moved, clips }`. Moves every named clip by the same delta; active recording clips are refused, and transmit clips are refused while playback is active. |
| `document_convert_clip` | `clip_id`, `time_range?` (`[start?, end?]`, each entry or the whole range may be `null`), `frequency_range?` (`[low?, high?]`, same nullable bounds), `stft_size?` (power of two, defaults to the clip FFT size), `datatype?` (`i8`/`i16`/`f32`, default `f32`), `full_scale?` (for `i16`, default 32768; 2048 for 12-bit, 512 for 10-bit), `keep_original?` (default true), `delta_t?` (time offset in seconds for the new clip's placement, default 0) | Creates a converted clip on top of the selected time/frequency range and returns `{ clip_id, clip, keep_original, deleted_original, conversion }`. Conversion runs an STFT, selects the requested bins and time frames, and inverse-STFTs the selected band; the new clip's center frequency is the selected bin center, its sample rate is the selected bandwidth, and its time bounds snap to the STFT hop, with `delta_t` shifting its placement. Converting a transmit clip is refused while playback is active; active recording clips are refused unless `keep_original` is true. The new clip inherits the source clip's direction. Time/frequency bounds omitted or null extend to the clip edges; bounds may extend beyond the clip, and samples outside the retained time range or spectral bins outside the source band are zero-filled. `conversion` reports the STFT size, bin count/width, snapped ranges, output center frequency/sample rate, format, and full scale. |
| `document_zero_clip_region` | `clip_id`, `time_range?`, `frequency_range?` (same nullable bounds), `stft_size?` | Replaces the selected time/frequency region of the clip in place with zeros using a full-band STFT and returns `{ clip_id, clip, edit }`. The clip descriptor, duration, chunk layout, and sample format are unchanged; the edit metadata reports kind, STFT size, bin count/width, and snapped time/frequency ranges. Active recording clips are refused; region edits to transmit clips are refused while playback is active. |
| `document_noise_clip_region` | `clip_id`, `time_range?`, `frequency_range?` (same nullable bounds), `stft_size?` | Same as `document_zero_clip_region`, but fills the selected region with white noise. |
| `document_get_processors` | none | `processors`. |
| `document_set_processor` | `processor_id?`, `type?`, `name?`, `enabled?`, `associated_clip?` (null clears), `start_time?` (null clears), `end_time?` (null clears) | `{ processor_id, processor }`. Omit `processor_id` to add; `type` accepts FM Demodulator, AM Demodulator, or ADSB Receiver and defaults to FM Demodulator. New processors start without an explicit name; `name` in processor results is the display title, generated from the type and current center frequency (for example `FM - 100 MHz`) unless an explicit name is set. |

### Recording, playback, and jobs

| Tool | Arguments | Result |
|---|---|---|
| `record_for` | `seconds`, `start_time?`, `name?`, `output?`, `wait_for_processing?`, `timeout_s?` | Job result; on completion the job result has the finalized clips, time range, and saved path. |
| `play_for` | `seconds`, `start_time?`, `timeout_s?` | Job result; playback stops with the GUI stop cleanup. |
| `processor_wait_until_idle` | `processor_id?`, `target_revision?` (optional tag echoed back), `timeout_s?` | Job result; completes when cursors pass the captured target and queued GPU work is flushed. |
| `job_status` | `job_id?` | One job, or all jobs when `job_id` is omitted. |
| `job_cancel` | `job_id` | Cancels a job; it still finalizes through the core stop path. |

Job states are `running`, `completed`, `failed`, `cancelled`, and `timed_out`.
`record_for` defaults to a timeout of `seconds + 30`; other jobs default to 30 s.
`seconds` and `timeout_s` must be positive and at most 1,000,000 (about 11.6
days); out-of-range values fail with `invalid_argument` before a job starts.

### Rendering

| Tool | Arguments | Result |
|---|---|---|
| `spectrogram_render_png` | `clip_id`, `output`, `time_range?` (`[start, end]` document seconds), `frequency_range?` (`[low, high]` Hz), `width?`, `height?`, `db_range?` (`[min, max]` dB) | Metadata with `clip_id`, clip name, output path, `width`, `height`, time/frequency mapping, dB range, sample rate, center frequency, FFT size, averaging count, and display rows. |

Defaults are the clip's retained range, the clip band, 1024x512, and adaptive
dB quantiles. Rendering uses the waterfall jet colormap, reuses classic
spectrogram settings, and needs a GPU device but no window or eframe. Missing
GPU support fails with `unavailable`. The reassigned mode from ticket 0006 is
not implemented; the optional `mode` field from ticket 0017 is not accepted.

### Preferences

| Tool | Arguments | Result |
|---|---|---|
| `preferences_get` | none | Preferences, including the averaging count, its retained-row data rate, the processor front-end STFT target bin width, the effective bounded processing cadence target shared by the independent processor and spectrogram streams, the continuous-mode recording window, and the transmit sample buffer size. |
| `preferences_set` | `target_bin_width_hz?`, `averaging_count?`, `processor_target_bin_width_hz?`, `processing_batch_target_ms?`, `continuous_recording_duration_seconds?`, `transmit_buffer_size_ms?` | Updated preferences. `processor_target_bin_width_hz` and `continuous_recording_duration_seconds` must be finite and positive; changing the processor target bin width rebuilds existing processors. `processing_batch_target_ms` is clamped to 5-200 ms. `transmit_buffer_size_ms` is the transmit lookahead buffer (default 100 ms) and is clamped to 1-10000 ms. Refused with `busy` while recording. |

## GUI-to-tool coverage matrix

Every GUI control and keyboard action is either mapped to a tool or listed as an
intentional gap with a reason. A mapping may be equivalent rather than
one-for-one (for example, MCP takes an explicit path instead of opening a file
picker).

### Menus and preferences

| GUI action | Location | MCP coverage | Status |
|---|---|---|---|
| File > New | `src/bin/main.rs` | `document_new` | Covered |
| File > Open... | `src/bin/main.rs` | `document_open` (explicit path instead of a picker) | Covered |
| File > Save As... | `src/bin/main.rs` | `document_save` (explicit path) | Covered |
| File > Exit | `src/bin/main.rs` | `app_shutdown` | Covered |
| Edit > Undo / Redo | `src/bin/main.rs` | `document_undo`, `document_redo` | Covered for document state; undo/redo inside a focused text field is text-widget editing. |
| Edit > Clear undo stack | `src/bin/main.rs` | none | Intentional gap: no MCP tool clears history; `document_get_state` reports `can_undo`/`can_redo`. |
| Edit > Cut / Copy / Paste (clips) | `src/bin/main.rs` | `document_cut_clips`, `document_copy_clips`, `document_paste_clips` | Covered; MCP takes explicit clip IDs where the GUI uses the canvas selection. |
| Edit > Cut / Copy / Paste (focused text field) | text fields | none (system clipboard) | Covered by the focused text widget's native text editing; text is not document state, so there is no MCP equivalent. |
| Edit > Preferences... | `src/bin/main.rs` preferences window | `preferences_get`, `preferences_set` | Covered |
| Target bin width input | preferences window | `preferences_set.target_bin_width_hz` | Covered |
| Averaging window selector | preferences window | `preferences_set.averaging_count` | Covered |
| Processor target bin width input | preferences window | `preferences_set.processor_target_bin_width_hz` | Covered |
| Latency input | preferences window | `preferences_set.processing_batch_target_ms` | Covered |
| Continuous recording duration input | preferences window | `preferences_set.continuous_recording_duration_seconds` | Covered |
| Transmit buffer size input | preferences window | `preferences_set.transmit_buffer_size_ms` | Covered |
| Map data download / re-download button and progress bar | preferences window | `map_download`, `map_get_state` | Covered; both the panel and preferences share the same download progress and progress-bar widget. |
| View menu (placeholder) | `src/bin/main.rs` | none | Intentional gap: the menu has no action. |

### Hardware sidebar

| GUI action | Location | MCP coverage | Status |
|---|---|---|---|
| Enumerate Devices | hardware sidebar | `hardware_enumerate` | Covered |
| Device Active checkbox | hardware sidebar | `hardware_set_active` (no `stream_index`) | Covered |
| RX stream Active checkbox (inbox icon) | hardware sidebar | `hardware_set_active` with `stream_index` | Covered |
| TX stream Active checkbox (outbox icon) | hardware sidebar | `hardware_set_active` with `direction: "tx"` and `stream_index` | Covered |
| Frequency slider and drag value | hardware sidebar | `hardware_configure.frequency` | Covered |
| Sample rate slider and drag value | hardware sidebar | `hardware_configure.sample_rate` | Covered |
| Bandwidth slider and drag value | hardware sidebar | `hardware_configure.bandwidth` | Covered |
| Per-gain sliders | hardware sidebar | `hardware_configure.gains` | Covered |
| RX/TX stream Sample format selector (native marked) | hardware sidebar | `hardware_configure.sample_format`; active state reports `native_sample_format` | Covered |
| RX/TX stream Full scale value (i16, 10/12-bit) | hardware sidebar | `hardware_configure.full_scale` | Covered |
| RX stream Block DC checkbox (shows dither noise for the sample format) | hardware sidebar | `hardware_configure.dc_block` | Covered |
| RX/TX stream bar drags on canvas (retune, sample rate, bandwidth) | `src/ui/canvas.rs` | `hardware_configure.frequency`, `.sample_rate`, `.bandwidth` | Covered |

### Transport and canvas

| GUI action | Location | MCP coverage | Status |
|---|---|---|---|
| Previous (seek to earliest clip) | transport bar | none (use `play_for.start_time`) | Gap: no persistent seek tool; `play_for` starts at a time but does not move the GUI playhead. |
| Next (seek to latest clip) | transport bar | none (use `play_for.start_time`) | Gap: same as Previous. |
| Record toggle (start/stop) | transport bar | `record_for` | Covered as a bounded job. Toggle-off is implicit at the end of the duration. |
| Stop | transport bar | `job_cancel` (for a running MCP job) | Partial: the GUI Stop button ends an MCP transport job (the job reports the observed state); no tool stops a human GUI transport action. |
| Play toggle (start/stop) | transport bar | `play_for` | Covered as a bounded job. |
| Loop toggle | transport bar | none | Gap: no `playback_set_loop`; bounded jobs do not loop. |
| Clip click / shift-click / ctrl-click select | canvas | `selection_get`, `selection_set` | Covered; a primary click on a clip's unoccluded body also clears that clip's persisted selection region. |
| Canvas box-select drag (time/frequency rectangle, axis-only, enclosure/touch directions) | canvas | `canvas_box_select` | Covered through the same document-space predicate; the GUI gesture itself is view input. Dragging on the X time-axis strip starts a time-only selection and dragging on the Y frequency-axis strip starts a frequency-only selection. |
| Within-clip box-select drag persists a selection region on release | canvas | `canvas_clip_box_bounds`, `canvas_clip_box_select`, `clip_region_get` | Covered for the computed bounds (axis-only rules included), persistence, and use as dialog defaults; the drag gesture itself is view input. |
| Drag selection-region boundary or corner on canvas | canvas | `clip_region_get`, `convert_dialog_get_state`, `clip_edit_dialog_get_state` | Covered for persisted region and dialog bounds; dragging a region handle also selects its clip. |
| Right-click clip or processor band (body or titlebar) > Convert... | canvas | `document_convert_clip` | Covered with explicit bounds/format/full_scale/keep-original/delta_t arguments; the GUI dialog pre-fills from the clip's persisted region and draws a ghost outline of the new clip while open. Processor band bodies and titlebars share the same context menu. |
| Right-click clip outside its ROI | canvas | `clip_region_get` | Covered; the clip context menu offers Cut clip / Copy clip, and right-clicking outside the persisted ROI clears it. Right-clicking the ROI offers Copy region with no Cut entry. |
| Right-click clip > Zero... / Noise... | canvas | `document_zero_clip_region`, `document_noise_clip_region`, `clip_edit_dialog_get_state` | Covered for in-place region edits and dialog state; the GUI dialogs pre-fill from the clip's persisted region. |
| Right-click clip > Change direction to receive / Change direction to transmit | canvas | `document_set_clip_direction` | Covered; the menu toggles the clip direction, records it in the undo stack, and the title bar shows the inbox (receive) or outbox (transmit) icon before the clip name. Transmit clips are excluded from processor analysis, and switching back to receive reruns it. Active recording clips are refused. |
| Right-click clip > Spectrogram settings... | canvas | none | Gap: same per-clip settings gap as above. |
| Right-click canvas, clip, or region > channel preset entry (creates a processor) | `src/ui/canvas.rs` | none | Gap: channel plans create an FM/AM/ADSB processor with plan frequency, bandwidth, and type-specific settings; `document_set_processor` exposes only common processor fields. Region menus offer every plan center inside the region's frequency range. |
| Clip head drag (move together with selection) | canvas | `document_move_clips` | Covered as a document edit; GUI drag uses the same time/frequency deltas and keeps relative offsets across the selection. |
| Playhead click in timeline or drag on the canvas to scrub | canvas | none | Gap: no `playback_seek`; `play_for.start_time` is the closest equivalent. |
| Delete/Backspace on selected clips | canvas | `document_delete_clips` | Covered |
| Ctrl+X / Ctrl+C / Ctrl+V on selected clips | canvas and app shortcuts | `document_cut_clips`, `document_copy_clips`, `document_paste_clips` | Covered; pasted clips start at the playhead. When a selected clip has a persisted selection region, copy and cut put that region on the clipboard by reference (cut also deletes the source clip), and paste opens the convert dialog with the clipboard region and a playhead-aligned delta-T; accepting the dialog performs the conversion. A selected processor band acts as its clip/time/frequency region for copy, and processor band context menus copy that region. |
| Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z (document) | app shortcuts | `document_undo`, `document_redo` | Covered; skipped while a text field has focus, where widgets handle their own undo. |
| Clip/canvas context menu Cut/Copy/Paste | canvas | `document_cut_clips`, `document_copy_clips`, `document_paste_clips` | Covered; follows the same selection-region convert behavior as the keyboard shortcuts. |
| Pan: wheel scroll, middle-drag, two-finger | canvas | `viewport_set` (center and span) | Covered as a final view, not a continuous gesture. |
| Zoom: ctrl-wheel, right-drag, pinch | canvas | `viewport_set` (center and span) | Covered as a final view, not a continuous gesture. |
| Background click clears selection | canvas | `selection_set` with `clip_ids: []` | Covered |
| Drag delta popup Apply/Cancel, Enter/Escape | canvas | `document_move_clips` | Covered as the resulting edit; the popup's unit-aware editing gesture is UI input. |
| Status bar (clip count/memory, undo-stack memory, spectrogram GPU memory) | status bar | `map_get_state.memory_bytes` covers map memory; other counters are GUI diagnostics | Partial: map memory is exposed; clip/undo/spectrogram allocation counters are GUI diagnostics. |

### Map panel

| GUI action | Location | MCP coverage | Status |
|---|---|---|---|
| Map toggle button (pop out / collapse) | `src/bin/main.rs` | `map_set_open` | Covered |
| Drag rotate globe on map canvas | map panel | `map_set_view` (`center_lon`, `center_lat`) | Covered as a final view. |
| Wheel / pinch zoom around pointer on globe | map panel | `map_set_view` (`scale`) | Covered as a final view. |
| Download map data button (when files are missing) | map panel | `map_download`, `map_get_state` | Covered; progress is reported by `map_get_state.download`. |
| Map data re-download button and progress bar | preferences window | `map_download`, `map_get_state` | Covered |
| Map image capture for an agent | map panel / headless | `map_render_png` | Covered; returns a PNG image content block (labels omitted). |
| Map memory usage display | status bar | `map_get_state.memory_bytes` | Covered while the panel is open. |
| Map labels rendered over GPU geometry | map panel | none | Intentional gap: label overlay is visual rendering, not state. |
| Aircraft icons, traces, labels, update dots, aircraft list/detail panels, and message selection | map panel | none | Intentional gap: derived ADS-B aircraft overlay and side panels are GUI visual rendering and playhead-relative selection; `map_render_png` renders the base map only. |

### Processors

| GUI action | Location | MCP coverage | Status |
|---|---|---|---|
| Add processor menu (FM Demodulator / AM Demodulator / ADSB Receiver) | `src/processor_graphics.rs` | `document_set_processor` (omit `processor_id`) | Covered |
| Enabled checkbox | processor header | `document_set_processor.enabled` | Covered |
| Click name, edit, Enter to accept | processor header | `document_set_processor.name` | Covered; newly added processors are not put into rename mode automatically. |
| Escape / focus loss cancels rename | processor header | none | Intentional gap: editing gesture, not a document action. |
| Clip association combo ("All matching clips" or one clip) | processor header | `document_set_processor.associated_clip` | Covered; a processor only runs on a clip whose frequency range contains the processor center. |
| Processor time range controls | processor header | `document_set_processor.start_time` / `end_time` | Covered |
| Clear association (missing clip) | processor header | `document_set_processor.associated_clip: null` | Covered |
| Setup toggle and FM/AM frequency field | FM/AM setup | `document_set_processor` has no type-specific fields | Gap: frequency is not exposed. |
| FM/AM bandwidth field | FM/AM setup | none | Gap: processor parameters not exposed. |
| AM gain up/down and DC time constants, target max amplitude | AM setup | none | Gap: processor parameters not exposed. |
| Delete processor | processor header, canvas processor region context menu, or Delete/Backspace with region selected | none | Gap: no `processor_remove` tool. |
| Filter > enabled checkbox | processor panel | none | Intentional gap: view filter only. |
| Transmission list and click-to-inspect/play | FM/AM history | none | Gap: no `processor_get_transmissions`. |
| Inspector previous/play/pause/next | FM/AM history | none | Gap: transmission playback is not exposed. |
| Processor band / transmission right-click menu | canvas | `document_convert_clip`, `document_copy_clips`, `document_paste_clips` | Processor band titlebar/body and transmission overlays share the ROI menu items (with region copy) plus Export audio... and Export IQ data...; exports remain a GUI-only file action with no MCP equivalent. |

## Known gaps versus the 0007 tool list

The surface above deliberately differs from the original 0007 list in these
ways. These are coverage gaps to schedule, not silent omissions.

- `hardware_configure_device` and `hardware_configure_rx_stream` are merged
  into `hardware_configure`; `hardware_close` is absent (shutdown closes
  streams).
- `playback_stop`, `playback_seek`, `playback_set_loop`, and
  `playback_get_state` are absent. `play_for`/`record_for` are bounded jobs,
  and playback state is included in `app_status` and `document_get_state`.
- `processor_list_types`, `processor_add`, `processor_update`,
  `processor_remove`, `processor_get_status`, `processor_get_transmissions`,
  `processor_export_iq`, and `processor_export_audio` are absent.
  `document_set_processor` covers add/update of common fields only;
  `processor_wait_until_idle` covers waiting.
- `spectrum_get` is absent.
- `spectrogram_render_png` accepts classic rendering only; the reassigned mode
  depends on ticket 0006.
