# sdr

A Cargo workspace for a software-defined-radio application and the GPU signal
processing it is built on.

## Layout

- `sdr` (repository root): the desktop application, including the `sdr-gui`
  binary in `src/bin/main.rs` and its tests.
- `wgpu-sdr/`: the GPU-accelerated signal-processing library, with its own
  manifest, public API, tests, README, and licenses.
- `docs/mcp.md`: the MCP tool reference and the GUI-to-tool coverage matrix.

The two crates are versioned and published independently. `sdr` depends on
`wgpu-sdr` through the in-repository path `wgpu-sdr`, so a single checkout
builds both.

`wgpu-sdr` was originally developed in the separate
[`ervanalb/wgpu-sdr`](https://github.com/ervanalb/wgpu-sdr) repository. Its
full history is imported here under `wgpu-sdr/`, and this workspace is the
canonical source for the crate going forward; the old repository is superseded.

## Build and test

Workspace-wide:

```console
cargo check --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

One crate at a time:

```console
cargo test -p wgpu-sdr
cargo test -p sdr
cargo build -p sdr
```

The workspace shares a single `target/` directory and a single `Cargo.lock` at
the repository root. Do not add a nested lockfile.

The `sdr` application needs SoapySDR and ALSA development headers at build
time. `wgpu-sdr`'s GPU integration tests use any available wgpu adapter,
including software rasterizers, and skip themselves when no adapter is
available, so the suite stays runnable headless.

## Licenses

`wgpu-sdr` is dual-licensed under either the Apache License, Version 2.0 or the
MIT license, at your option; see `wgpu-sdr/LICENSE-APACHE` and
`wgpu-sdr/LICENSE-MIT`. The `sdr` application does not declare a license yet.
