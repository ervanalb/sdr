# `sdr-cli` command stream

`sdr-cli` runs a sequence of commands in argument order against a `Core` and
exits. It does not use the MCP server or the MCP tool surface. Each command is
executed in argument order, and each result is printed as one JSON line on
stdout. Errors go to stderr and exit with status 1.

For an interactive or agent session over JSON-RPC, use `sdr-headless` (MCP over
stdio) or `sdr-gui --mcp stdio`; see [`docs/mcp.md`](mcp.md).

## Invocation

```text
sdr-cli [--source hardware|synthetic] [--synthetic-chunk-size N] <command>...
```

Startup options must precede the first command:

- `--source hardware|synthetic` selects the input source (default `hardware`).
- `--synthetic-chunk-size N` sets the chunk size for the synthetic source when
  no `record-for` command is present (default `256`). A run containing
  `record-for` uses real-time synthetic chunks so the recorded duration matches
  the requested wall-clock duration.

Commands execute strictly left to right. Flags belong to the immediately
preceding command, and a startup option placed after a command is rejected.
Command and flag names accept both kebab-case (`hardware-configure`,
`--clip-id`) and the MCP snake_case spelling (`hardware_configure`, `--clip_id`).

## Commands

### Application and hardware

| Command | Arguments | Result |
|---|---|---|
| `app-status` | none | Application status JSON, matching the MCP `app_status` result. |
| `hardware-enumerate` | none | Requests a fresh hardware scan, ticks once, and returns `{ "enumerate_requested": true }`. Refused while a recording is active. |
| `hardware-list` / `hardware-get-state` | none | Ticks once and returns the current hardware state. |
| `hardware-configure` | `--device-id ID`, `--direction rx\|tx`, `--stream-index N`, `--frequency HZ`, `--sample-rate HZ`, `--bandwidth HZ`, `--gain NAME=DB` (repeatable), `--sample-format i8\|i16\|f32`, `--full-scale N`, `--dc-block true\|false`, `--active true\|false`; all optional (`--direction` defaults to `rx`, and `--dc-block` is receive-only) | Waits up to two seconds for the requested device/stream when a field changes, applies the same validation as MCP `hardware_configure`, and returns the hardware state. Refused while a recording is active. |
| `hardware-set-active` | `--active true\|false` (required), `--device-id ID`, `--direction rx\|tx`, `--stream-index N` | Waits for the target and activates or deactivates the device or the selected receive/transmit stream. Refused while a recording is active. |
| `preferences-get` | none | Current preferences. |
| `preferences-set` | `--target-bin-width-hz HZ`, `--averaging-count N`, `--processor-target-bin-width-hz HZ`, `--processing-batch-target-ms MS`, `--continuous-recording-duration-seconds S`, `--transmit-buffer-size-ms MS`; all optional | Validated, persisted preferences. Changing the processor target bin width rebuilds existing processors. Refused while a recording is active. |

### Documents

| Command | Arguments | Result |
|---|---|---|
| `document-new` | none | New document state. |
| `document-open` | `--path FILE` (required) | Loaded document state. |
| `document-save` | `--path FILE` (required) | `{ "saved": PATH }`. |
| `document-get-state` | none | Document state JSON. |
| `document-list-clips` | none | `{ "clips": [...] }`. |

### Recording and rendering

| Command | Arguments | Result |
|---|---|---|
| `record-for` | `--seconds S` (required), `--start-time S`, `--name NAME`, `--output PATH` (`--save` is an alias) | Records for the wall-clock duration, stops, optionally names and saves the document, and returns the finalized recording result. |
| `spectrogram-render-png` | `--clip-id ID` (required), `--output PATH` (required), `--time-range START:END`, `--frequency-range LOW:HIGH`, `--width N`, `--height N`, `--db-range MIN:MAX` | Renders the clip through the offscreen GPU path and returns render metadata. Width and height default to `1024x512`; the time range defaults to the retained clip range, the frequency range to the clip band, and the dB range to adaptive quantiles. Requires a GPU adapter. |

## Examples

Configure and activate the synthetic source, then record and save a capture:

```console
sdr-cli --source synthetic \
  hardware-configure \
    --frequency 110000000 --sample-rate 20000000 --bandwidth 20000000 \
    --gain LNA=24 --active true --stream-index 0 \
  record-for --seconds 2 --name Capture --output capture.sdr
```

Open the document, list its clips, and render clip `0` to a PNG:

```console
sdr-cli --source synthetic \
  document-open --path capture.sdr \
  document-list-clips \
  spectrogram-render-png --clip-id 0 --output capture.png \
    --width 800 --height 600
```

`record-for` creates the document clip before `document-list-clips` runs, and a
command that fails stops the stream with a non-zero exit status. GPU
initialization failures are reported on stderr, and `spectrogram-render-png`
fails with an `unavailable` error when no GPU adapter is present; document and
hardware commands still run in that case. `sdr-cli` does not compute
spectrograms for recording or display; offscreen rendering is the only
spectrogram path.
