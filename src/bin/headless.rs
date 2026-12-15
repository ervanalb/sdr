//! Headless SDR runner.
//!
//! Creates its own wgpu device without eframe/winit, owns a [`Core`] on the
//! main thread, and serves MCP over stdio when `--mcp stdio` is given. No
//! window, swapchain, or spectrogram work exists in this process; the core
//! tick runs hardware, recording, document, analysis, and expiry only.

use sdr::core::{AppMode, Core, CoreCommand, CoreHandle, drain_commands};
use sdr::hardware::{Hardware, SignalSource, SyntheticSource};
use sdr::preferences::PreferencesStore;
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
    mcp_stdio: bool,
    synthetic: bool,
    synthetic_chunk_size: usize,
    open: Option<std::path::PathBuf>,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        mcp_stdio: false,
        synthetic: false,
        synthetic_chunk_size: 256,
        open: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mcp" => {
                let transport = args
                    .next()
                    .ok_or_else(|| "--mcp requires a transport (stdio)".to_string())?;
                if transport != "stdio" {
                    return Err(format!(
                        "unsupported MCP transport {transport:?}; only stdio is implemented"
                    ));
                }
                options.mcp_stdio = true;
            }
            "--source" => {
                let source = args
                    .next()
                    .ok_or_else(|| "--source requires 'hardware' or 'synthetic'".to_string())?;
                match source.as_str() {
                    "hardware" => options.synthetic = false,
                    "synthetic" => options.synthetic = true,
                    other => return Err(format!("unknown source {other:?}")),
                }
            }
            "--synthetic-chunk-size" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--synthetic-chunk-size requires a number".to_string())?;
                options.synthetic_chunk_size = value
                    .parse()
                    .map_err(|_| "--synthetic-chunk-size must be a positive integer".to_string())?;
                if options.synthetic_chunk_size == 0 {
                    return Err("--synthetic-chunk-size must be positive".to_string());
                }
            }
            "--open" => {
                let path = args
                    .next()
                    .ok_or_else(|| "--open requires a path".to_string())?;
                options.open = Some(path.into());
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: sdr-headless [--mcp stdio] [--source hardware|synthetic] \
                     [--synthetic-chunk-size N] [--open FILE.sdr]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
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

/// Install a handler for SIGINT and SIGTERM that requests the same clean
/// shutdown as the `app_shutdown` command.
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

    let mut core = Core::new(
        AppMode::Headless,
        Some(source),
        analysis,
        PreferencesStore::system(),
    );
    if let Some(error) = analysis_error {
        // Keep the process running (hardware, document, and MCP still work)
        // but report the structured `unavailable` analysis state.
        core.mark_analysis_unavailable(error);
    }

    if let Some(path) = &options.open {
        core.execute(CoreCommand::DocumentOpen { path: path.clone() })
            .map_err(|error| format!("could not open {}: {error:?}", path.display()))?;
    }

    let (job_sender, job_receiver) = mpsc::channel();
    let closed = Arc::new(AtomicBool::new(false));
    if options.mcp_stdio {
        let handle = CoreHandle::new(job_sender);
        let closed = closed.clone();
        std::thread::Builder::new()
            .name("sdr-mcp-stdio".to_string())
            .spawn(move || sdr::mcp::serve_stdio(handle, closed))
            .map_err(|error| format!("could not start MCP server: {error}"))?;
    }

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
}
