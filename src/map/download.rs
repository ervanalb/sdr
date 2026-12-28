//! Background download of the Natural Earth map archives.
//!
//! Downloads run sequentially into `.part` files next to the final archives,
//! then rename all five files into place together. Progress is shared through
//! an `Arc<Mutex<...>>` so both the map panel and the preferences window can
//! display the same progress bar.

use super::{MAP_LAYERS, data_dir};
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Snapshot of an in-progress map download.
#[derive(Clone, Debug, PartialEq)]
pub struct MapDownloadProgress {
    pub layer_index: usize,
    pub layer_count: usize,
    pub layer_name: String,
    pub layer_downloaded_bytes: u64,
    pub layer_total_bytes: Option<u64>,
    pub total_downloaded_bytes: u64,
}

impl MapDownloadProgress {
    /// Fraction of all layers downloaded, in `0.0..=1.0`.
    pub fn fraction(&self) -> f32 {
        if self.layer_count == 0 {
            return 0.0;
        }
        let current = match self.layer_total_bytes {
            Some(total) if total > 0 => {
                (self.layer_downloaded_bytes as f64 / total as f64).clamp(0.0, 1.0) as f32
            }
            _ => 0.0,
        };
        ((self.layer_index as f32) + current) / self.layer_count as f32
    }

    /// Human-readable text for the progress bar.
    pub fn label(&self) -> String {
        let layer = format!(
            "{} ({}/{})",
            self.layer_name,
            self.layer_index + 1,
            self.layer_count
        );
        match self.layer_total_bytes {
            Some(total) if total > 0 => format!(
                "{layer}: {:.1} / {:.1} MB",
                self.layer_downloaded_bytes as f64 / 1e6,
                total as f64 / 1e6
            ),
            _ => format!(
                "{layer}: {:.1} MB",
                self.layer_downloaded_bytes as f64 / 1e6
            ),
        }
    }
}

/// Current state of the shared downloader.
#[derive(Clone, Debug, PartialEq)]
pub enum MapDownloadStatus {
    Idle,
    Running(MapDownloadProgress),
    Completed,
    Failed(String),
}

/// Shared handle to the map downloader. Cheap to read from UI code; starting a
/// download spawns a detached worker thread.
#[derive(Clone)]
pub struct MapDownloadState {
    status: Arc<Mutex<MapDownloadStatus>>,
    completed_serial: Arc<AtomicU64>,
}

impl Default for MapDownloadState {
    fn default() -> Self {
        Self::new()
    }
}

impl MapDownloadState {
    pub fn new() -> Self {
        Self {
            status: Arc::new(Mutex::new(MapDownloadStatus::Idle)),
            completed_serial: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn status(&self) -> MapDownloadStatus {
        lock_status(&self.status).clone()
    }

    pub fn is_running(&self) -> bool {
        matches!(self.status(), MapDownloadStatus::Running(_))
    }

    /// Monotonic counter incremented after each successful download.
    pub fn completed_serial(&self) -> u64 {
        self.completed_serial.load(Ordering::Relaxed)
    }

    /// Start downloading all map archives into `dir`. Does nothing when a
    /// download is already running.
    pub fn start(&self) {
        if self.is_running() {
            return;
        }
        let Some(dir) = data_dir() else {
            *lock_status(&self.status) =
                MapDownloadStatus::Failed("no user config directory is available".to_string());
            return;
        };
        if let Err(error) = fs::create_dir_all(&dir) {
            *lock_status(&self.status) =
                MapDownloadStatus::Failed(format!("could not create {}: {error}", dir.display()));
            return;
        }
        let initial = MapDownloadProgress {
            layer_index: 0,
            layer_count: MAP_LAYERS.len(),
            layer_name: MAP_LAYERS[0].display_name.to_string(),
            layer_downloaded_bytes: 0,
            layer_total_bytes: None,
            total_downloaded_bytes: 0,
        };
        *lock_status(&self.status) = MapDownloadStatus::Running(initial);

        let status = Arc::clone(&self.status);
        let completed_serial = Arc::clone(&self.completed_serial);
        let spawn = std::thread::Builder::new()
            .name("sdr-map-download".to_string())
            .spawn(move || {
                let result = download_all(&dir, &status);
                let mut guard = lock_status(&status);
                match result {
                    Ok(()) => {
                        completed_serial.fetch_add(1, Ordering::Relaxed);
                        *guard = MapDownloadStatus::Completed;
                    }
                    Err(error) => {
                        *guard = MapDownloadStatus::Failed(error);
                    }
                }
            });
        if let Err(error) = spawn {
            *lock_status(&self.status) =
                MapDownloadStatus::Failed(format!("could not start download thread: {error}"));
        }
    }
}

fn lock_status(
    status: &Arc<Mutex<MapDownloadStatus>>,
) -> std::sync::MutexGuard<'_, MapDownloadStatus> {
    status
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn part_path(dir: &std::path::Path, archive_name: &str) -> PathBuf {
    dir.join(format!("{archive_name}.part"))
}

fn download_all(
    dir: &std::path::Path,
    status: &Arc<Mutex<MapDownloadStatus>>,
) -> Result<(), String> {
    let result = download_all_parts(dir, status);
    if result.is_err() {
        for layer in &MAP_LAYERS {
            let _ = fs::remove_file(part_path(dir, layer.archive_name));
        }
    }
    result
}

fn download_all_parts(
    dir: &std::path::Path,
    status: &Arc<Mutex<MapDownloadStatus>>,
) -> Result<(), String> {
    let agent = ureq::AgentBuilder::new()
        .user_agent("sdr-map-downloader/0.1")
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(60))
        .build();

    let layer_count = MAP_LAYERS.len();
    let mut total_downloaded_bytes = 0u64;
    for (layer_index, layer) in MAP_LAYERS.iter().enumerate() {
        let response = agent
            .get(layer.url)
            .call()
            .map_err(|error| format!("{}: {error}", layer.display_name))?;
        let layer_total_bytes = response
            .header("Content-Length")
            .and_then(|value| value.trim().parse::<u64>().ok());
        {
            let mut guard = lock_status(status);
            *guard = MapDownloadStatus::Running(MapDownloadProgress {
                layer_index,
                layer_count,
                layer_name: layer.display_name.to_string(),
                layer_downloaded_bytes: 0,
                layer_total_bytes,
                total_downloaded_bytes,
            });
        }

        let path = part_path(dir, layer.archive_name);
        let mut file = fs::File::create(&path)
            .map_err(|error| format!("could not create {}: {error}", path.display()))?;
        let mut reader = response.into_reader();
        let mut buffer = [0u8; 64 * 1024];
        let mut layer_downloaded_bytes = 0u64;
        loop {
            let read = reader.read(&mut buffer).map_err(|error| {
                format!("{}: download read failed: {error}", layer.display_name)
            })?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])
                .map_err(|error| format!("could not write {}: {error}", path.display()))?;
            layer_downloaded_bytes += read as u64;
            total_downloaded_bytes += read as u64;
            let mut guard = lock_status(status);
            *guard = MapDownloadStatus::Running(MapDownloadProgress {
                layer_index,
                layer_count,
                layer_name: layer.display_name.to_string(),
                layer_downloaded_bytes,
                layer_total_bytes,
                total_downloaded_bytes,
            });
        }
        file.sync_all()
            .map_err(|error| format!("could not sync {}: {error}", path.display()))?;
    }

    for layer in &MAP_LAYERS {
        let part = part_path(dir, layer.archive_name);
        let destination = dir.join(layer.archive_name);
        fs::rename(&part, &destination).map_err(|error| {
            format!(
                "could not move {} to {}: {error}",
                part.display(),
                destination.display()
            )
        })?;
    }
    Ok(())
}
