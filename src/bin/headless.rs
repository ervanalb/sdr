//! Headless MCP stdio server.
//!
//! Creates its own wgpu device without eframe/winit, owns a [`Core`] on the
//! main thread, and serves MCP over newline-delimited JSON-RPC on stdio. The
//! only command-line options select the input source; all document, hardware,
//! recording, and rendering actions go through MCP tools. No window or
//! swapchain exists, and the headless runtime has no spectrogram store or
//! spectrogram worker. With a GPU, capture, recording, processor analysis,
//! and expiry run on the background signal-processing runtime; the core tick
//! applies its events and mirrors document edits. Without a GPU the core
//! polls its inline source in the tick loop.

use sdr::core::{AppMode, Core, CoreHandle, drain_commands};
use sdr::hardware::{Hardware, SignalSource, SyntheticSource};
use sdr::preferences::PreferencesStore;
use sdr::state::StateStore;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

fn main() {
    env_logger::init();
    if let Err(error) = run() {
        eprintln!("sdr-headless: {error}");
        std::process::exit(1);
    }
}

struct Options {
    synthetic: bool,
    synthetic_chunk_size: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            synthetic: false,
            synthetic_chunk_size: 256,
        }
    }
}

fn parse_args() -> Result<Options, String> {
    parse_args_from(std::env::args().skip(1))
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_args_from(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            // MCP over stdio is always enabled; accept the former selector for
            // compatibility.
            "--mcp" => {
                let transport = next_value(&mut args, "--mcp")?;
                if transport != "stdio" {
                    return Err(format!(
                        "unsupported MCP transport {transport:?}; only stdio is implemented"
                    ));
                }
            }
            "--source" => {
                let source = next_value(&mut args, "--source")?;
                match source.as_str() {
                    "hardware" => options.synthetic = false,
                    "synthetic" => options.synthetic = true,
                    other => return Err(format!("unknown source {other:?}")),
                }
            }
            "--synthetic-chunk-size" => {
                let value = next_value(&mut args, "--synthetic-chunk-size")?;
                options.synthetic_chunk_size = value
                    .parse()
                    .map_err(|_| "--synthetic-chunk-size must be a positive integer".to_string())?;
                if options.synthetic_chunk_size == 0 {
                    return Err("--synthetic-chunk-size must be positive".to_string());
                }
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: sdr-headless [--source hardware|synthetic] \
                     [--synthetic-chunk-size N]\n\
                     Serves the MCP tool surface over stdio; use sdr-cli for one-shot commands."
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!(
                    "unknown argument {other:?}; sdr-headless serves MCP over stdio and accepts \
                     only --source and --synthetic-chunk-size"
                ));
            }
        }
    }
    Ok(options)
}

/// Run GPU initialization, treating a panic (for example from a broken EGL
/// context) as a structured initialization failure instead of crashing.
fn catch_init_panic<T>(init: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match catch_unwind(AssertUnwindSafe(init)) {
        Ok(result) => result,
        Err(payload) => {
            let message = if let Some(message) = payload.downcast_ref::<&str>() {
                (*message).to_string()
            } else if let Some(message) = payload.downcast_ref::<String>() {
                message.clone()
            } else {
                "unknown panic payload".to_string()
            };
            Err(format!("GPU initialization panicked: {message}"))
        }
    }
}

/// Create the headless wgpu device and queue.
fn init_gpu() -> Result<(wgpu::Device, wgpu::Queue), String> {
    catch_init_panic(|| {
        // An instance without a display handle, the default adapter, and the
        // adapter's limits (matching the GUI device descriptor).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|error| format!("no GPU adapter available for headless mode: {error}"))?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr headless wgpu device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|error| format!("could not create headless wgpu device: {error}"))
    })
}

/// Install a handler for SIGINT and SIGTERM that requests a clean shutdown.
fn install_signal_handler() -> Result<Arc<AtomicBool>, String> {
    let requested = Arc::new(AtomicBool::new(false));
    let handler_requested = requested.clone();
    ctrlc::set_handler(move || {
        handler_requested.store(true, Ordering::SeqCst);
    })
    .map_err(|error| format!("could not install SIGINT/SIGTERM handler: {error}"))?;
    Ok(requested)
}

fn run() -> Result<(), String> {
    let options = parse_args()?;

    let signal_shutdown = install_signal_handler()?;

    let (analysis, analysis_error) = match init_gpu() {
        Ok((device, queue)) => (Some(sdr::analysis::Analysis::new(device, queue)), None),
        Err(error) => (None, Some(error)),
    };
    if let Some(error) = &analysis_error {
        eprintln!("sdr-headless: GPU analysis unavailable: {error}");
    }

    let source: Box<dyn SignalSource> = if options.synthetic {
        Box::new(SyntheticSource::new(options.synthetic_chunk_size))
    } else {
        Box::new(Hardware::new())
    };

    // The synthetic source is a deterministic stand-in for tests and offline
    // runs; only a real hardware source reads and writes the hardware state.
    let state_store = if options.synthetic {
        None
    } else {
        StateStore::system()
    };
    let mut core = Core::new(
        AppMode::Headless,
        Some(source),
        analysis,
        PreferencesStore::system(),
        state_store,
    );
    if let Some(error) = analysis_error {
        // Keep the process running (hardware, document, and MCP still work)
        // but report the structured `unavailable` analysis state.
        core.mark_analysis_unavailable(error);
    }

    let (job_sender, job_receiver) = mpsc::channel();
    let closed = Arc::new(AtomicBool::new(false));
    let handle = CoreHandle::new(job_sender);
    let closed_thread = closed.clone();
    std::thread::Builder::new()
        .name("sdr-mcp-stdio".to_string())
        .spawn(move || sdr::mcp::serve_stdio(handle, closed_thread))
        .map_err(|error| format!("could not start MCP server: {error}"))?;

    while !core.shutdown_requested
        && !closed.load(Ordering::SeqCst)
        && !signal_shutdown.load(Ordering::SeqCst)
    {
        drain_commands(&job_receiver, &mut core);
        core.tick();
        std::thread::sleep(core.tick_interval());
    }

    if signal_shutdown.load(Ordering::SeqCst) {
        log::info!("received SIGINT/SIGTERM; shutting down cleanly");
    }

    // Same clean shutdown as `app_shutdown`: stop streams, save preferences.
    core.shutdown();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_init_errors_are_preserved() {
        let result = catch_init_panic(|| Err::<(), _>("no GPU adapter available".to_string()));
        assert_eq!(result.unwrap_err(), "no GPU adapter available".to_string());
    }

    #[test]
    fn gpu_init_panics_become_structured_errors() {
        let result = catch_init_panic(|| -> Result<(), String> {
            panic!("eglMakeCurrent failed");
        });
        let error = result.unwrap_err();
        assert!(
            error.contains("GPU initialization panicked") && error.contains("eglMakeCurrent"),
            "unexpected error: {error}"
        );
    }

    fn parse(values: &[&str]) -> Result<Options, String> {
        parse_args_from(values.iter().map(|value| value.to_string()))
    }

    #[test]
    fn parses_source_selection_and_legacy_mcp_selector() {
        let defaults = parse(&[]).unwrap();
        assert!(!defaults.synthetic);
        assert_eq!(defaults.synthetic_chunk_size, 256);

        let synthetic = parse(&[
            "--source",
            "synthetic",
            "--synthetic-chunk-size",
            "512",
            "--mcp",
            "stdio",
        ])
        .unwrap();
        assert!(synthetic.synthetic);
        assert_eq!(synthetic.synthetic_chunk_size, 512);

        assert!(parse(&["--source", "other"]).is_err());
        assert!(parse(&["--synthetic-chunk-size", "0"]).is_err());
        assert!(parse(&["--mcp", "tcp"]).is_err());
    }

    #[test]
    fn rejects_removed_workflow_flags() {
        for args in [
            &["--open", "file.sdr"][..],
            &["--frequency", "100000000"][..],
            &["--sample-rate", "2400000"][..],
            &["--gain", "LNA=24"][..],
            &["--activate"][..],
            &["--list-hardware"][..],
            &["--record-seconds", "1"][..],
            &["--render-png", "out.png"][..],
        ] {
            assert!(
                parse(args).is_err(),
                "removed workflow flag must be rejected: {args:?}"
            );
        }
    }

    #[test]
    fn headless_idle_ticks_do_no_spectrogram_work() {
        // The GUI frontend is the only place that computes spectrogram tiles;
        // headless idling (including live captures) must leave the counter
        // untouched. This is the headless-binary counterpart to the core's
        // `tick_does_not_compute_spectrograms` test.
        let before = sdr::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        let mut core = Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        let start = core.prev_time;
        for i in 1..=20 {
            core.tick_at(start + chrono::Duration::milliseconds(20 * i));
        }
        let after = sdr::SPECTROGRAM_PROCESS_CALLS.load(Ordering::Relaxed);
        assert_eq!(before, after, "headless idle must not touch graphics");
    }
}
