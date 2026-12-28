//! Core-owned map panel state: open flag, view, load status, memory usage,
//! and the shared map-data downloader.

use super::download::{MapDownloadState, MapDownloadStatus};
use super::{data_dir, files_present};
use serde_json::{Value, json};

/// Largest allowed map scale in logical points per degree.
pub const MAX_MAP_SCALE: f64 = 2048.0;
/// Smallest allowed map scale in logical points per degree.
pub const MIN_MAP_SCALE: f64 = 0.01;
const FIT_MARGIN: f64 = 0.96;

/// Saved map view center and scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapViewState {
    pub center_lon: f64,
    pub center_lat: f64,
    /// Logical points per degree; `0.0` until the panel has drawn once.
    pub scale: f64,
    pub has_scale: bool,
}

impl Default for MapViewState {
    fn default() -> Self {
        Self {
            center_lon: 0.0,
            center_lat: 0.0,
            scale: 0.0,
            has_scale: false,
        }
    }
}

impl MapViewState {
    pub fn fit_scale(width: f32, height: f32) -> f64 {
        let width = width.max(1.0) as f64;
        let height = height.max(1.0) as f64;
        ((width / 360.0).min(height / 180.0)).max(0.001) * FIT_MARGIN
    }

    /// Fit the whole world once the panel has a size. A center set by MCP
    /// before the first draw is preserved.
    pub fn ensure_initialized(&mut self, width: f32, height: f32) {
        if !self.has_scale {
            self.scale = Self::fit_scale(width, height);
            self.has_scale = true;
        }
    }

    pub fn clamp_center(&mut self) {
        self.center_lon = self.center_lon.clamp(-180.0, 180.0);
        self.center_lat = self.center_lat.clamp(-90.0, 90.0);
    }

    pub fn project(&self, lon: f32, lat: f32, width: f32, height: f32) -> (f32, f32) {
        (
            ((lon as f64 - self.center_lon) * self.scale + width as f64 * 0.5) as f32,
            ((self.center_lat - lat as f64) * self.scale + height as f64 * 0.5) as f32,
        )
    }

    pub fn lon_lat_at(&self, local_x: f32, local_y: f32, width: f32, height: f32) -> (f64, f64) {
        let lon = self.center_lon + (local_x as f64 - width as f64 * 0.5) / self.scale;
        let lat = self.center_lat - (local_y as f64 - height as f64 * 0.5) / self.scale;
        (lon, lat)
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        if self.scale <= 0.0 {
            return;
        }
        self.center_lon -= delta_x as f64 / self.scale;
        self.center_lat += delta_y as f64 / self.scale;
        self.clamp_center();
    }

    pub fn zoom(
        &mut self,
        factor: f64,
        anchor_x: f32,
        anchor_y: f32,
        width: f32,
        height: f32,
        min_scale: f64,
    ) {
        if !factor.is_finite() || factor <= 0.0 || self.scale <= 0.0 {
            return;
        }
        let (anchor_lon, anchor_lat) = self.lon_lat_at(anchor_x, anchor_y, width, height);
        let new_scale = (self.scale * factor).clamp(min_scale.min(MAX_MAP_SCALE), MAX_MAP_SCALE);
        if new_scale == self.scale {
            return;
        }
        self.scale = new_scale;
        self.center_lon = anchor_lon - (anchor_x as f64 - width as f64 * 0.5) / self.scale;
        self.center_lat = anchor_lat + (anchor_y as f64 - height as f64 * 0.5) / self.scale;
        self.clamp_center();
    }

    /// Effective Natural Earth label zoom, with the panel-zoom bias applied.
    pub fn zoom_level(&self) -> Option<f32> {
        if !self.has_scale || self.scale <= 0.0 {
            return None;
        }
        Some(((self.scale * 360.0 / 256.0).log2() + 1.5) as f32)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum MapLoadStatus {
    #[default]
    Closed,
    Missing,
    Loading,
    Loaded,
    Failed(String),
}

impl MapLoadStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            MapLoadStatus::Closed => "closed",
            MapLoadStatus::Missing => "missing",
            MapLoadStatus::Loading => "loading",
            MapLoadStatus::Loaded => "loaded",
            MapLoadStatus::Failed(_) => "failed",
        }
    }
}

/// Memory reporting for the bottom status bar while the map panel is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapMemoryStatus {
    NotLoaded,
    Loading,
    Loaded(u64),
}

/// Core-owned state for the GUI map panel.
#[derive(Default)]
pub struct MapState {
    pub open: bool,
    pub view: MapViewState,
    pub download: MapDownloadState,
    pub load_status: MapLoadStatus,
    pub memory_bytes: u64,
    /// Map panel viewport size in logical points while it is drawn.
    pub viewport_size: Option<(f32, f32)>,
}

impl MapState {
    pub fn set_open(&mut self, open: bool) {
        if open && !self.open {
            self.load_status = MapLoadStatus::Loading;
        }
        if !open {
            self.load_status = MapLoadStatus::Closed;
            self.memory_bytes = 0;
            self.viewport_size = None;
        }
        self.open = open;
    }

    /// Update any supplied view fields. Omitted fields keep their values.
    pub fn set_view(
        &mut self,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
        scale: Option<f64>,
    ) -> Result<(), String> {
        if center_lon.is_none() && center_lat.is_none() && scale.is_none() {
            return Err("no map view fields were provided to set".to_string());
        }
        if let Some(value) = center_lon
            && (!value.is_finite() || !(-180.0..=180.0).contains(&value))
        {
            return Err("center_lon must be between -180 and 180".to_string());
        }
        if let Some(value) = center_lat
            && (!value.is_finite() || !(-90.0..=90.0).contains(&value))
        {
            return Err("center_lat must be between -90 and 90".to_string());
        }
        if let Some(value) = scale
            && (!value.is_finite() || !(MIN_MAP_SCALE..=MAX_MAP_SCALE).contains(&value))
        {
            return Err(format!(
                "scale must be between {MIN_MAP_SCALE} and {MAX_MAP_SCALE} pixels per degree"
            ));
        }
        if let Some(value) = center_lon {
            self.view.center_lon = value;
        }
        if let Some(value) = center_lat {
            self.view.center_lat = value;
        }
        if let Some(value) = scale {
            self.view.scale = value;
            self.view.has_scale = true;
        }
        Ok(())
    }

    /// Memory usage for the bottom status bar, present only while open.
    pub fn memory_status(&self) -> Option<MapMemoryStatus> {
        if !self.open {
            return None;
        }
        Some(match self.load_status {
            MapLoadStatus::Loaded => MapMemoryStatus::Loaded(self.memory_bytes),
            MapLoadStatus::Loading => MapMemoryStatus::Loading,
            MapLoadStatus::Closed | MapLoadStatus::Missing | MapLoadStatus::Failed(_) => {
                MapMemoryStatus::NotLoaded
            }
        })
    }

    /// Shared download widget used by the map panel and the preferences
    /// window. Shows the download/re-download button, progress bar, and any
    /// error or completion status.
    #[cfg(feature = "ui")]
    pub fn download_ui(&mut self, ui: &mut egui::Ui) {
        let status = self.download.status();
        let has_files = data_dir().is_some_and(|dir| files_present(&dir));
        match &status {
            MapDownloadStatus::Running(progress) => {
                ui.add(
                    egui::ProgressBar::new(progress.fraction())
                        .text(progress.label())
                        .animate(true),
                );
            }
            MapDownloadStatus::Completed => {
                ui.label("Map data downloaded.");
                let label = if has_files {
                    "Re-download map data"
                } else {
                    "Download map data"
                };
                if ui.button(label).clicked() {
                    self.download.start();
                }
            }
            MapDownloadStatus::Failed(error) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("Map download failed: {error}"),
                );
                let label = if has_files {
                    "Re-download map data"
                } else {
                    "Download map data"
                };
                if ui.button(label).clicked() {
                    self.download.start();
                }
            }
            MapDownloadStatus::Idle => {
                let label = if has_files {
                    "Re-download map data"
                } else {
                    "Download map data"
                };
                if ui.button(label).clicked() {
                    self.download.start();
                }
            }
        }
    }

    /// JSON state reported by `map_get_state`.
    pub fn state_json(&self) -> Value {
        let downloaded_files = data_dir().is_some_and(|dir| files_present(&dir));
        let mut value = json!({
            "open": self.open,
            "downloaded_files": downloaded_files,
            "load_status": self.load_status.as_str(),
            "memory_bytes": self.memory_bytes,
            "view": {
                "center_lon": self.view.center_lon,
                "center_lat": self.view.center_lat,
                "scale": if self.view.has_scale { json!(self.view.scale) } else { Value::Null },
                "zoom": self.view.zoom_level().map_or(Value::Null, |zoom| json!(zoom)),
            },
            "download": download_state_json(&self.download),
        });
        if let MapLoadStatus::Failed(error) = &self.load_status {
            value["load_error"] = json!(error);
        }
        value
    }
}

fn download_state_json(download: &MapDownloadState) -> Value {
    match download.status() {
        MapDownloadStatus::Idle => json!({ "status": "idle" }),
        MapDownloadStatus::Running(progress) => json!({
            "status": "running",
            "layer_index": progress.layer_index,
            "layer_count": progress.layer_count,
            "layer": progress.layer_name,
            "layer_downloaded_bytes": progress.layer_downloaded_bytes,
            "layer_total_bytes": progress.layer_total_bytes,
            "downloaded_bytes": progress.total_downloaded_bytes,
            "fraction": progress.fraction(),
        }),
        MapDownloadStatus::Completed => json!({ "status": "completed" }),
        MapDownloadStatus::Failed(error) => json!({ "status": "failed", "error": error }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_fit_zoom_and_projection_roundtrip() {
        let mut view = MapViewState::default();
        view.ensure_initialized(720.0, 360.0);
        assert!(view.has_scale);
        assert!((view.scale - 1.92).abs() < 1e-9);

        let (x, y) = view.project(0.0, 0.0, 720.0, 360.0);
        assert!((x - 360.0).abs() < 1e-4);
        assert!((y - 180.0).abs() < 1e-4);
        let (lon, lat) = view.lon_lat_at(x, y, 720.0, 360.0);
        assert!(lon.abs() < 1e-9 && lat.abs() < 1e-9);

        view.ensure_initialized(720.0, 360.0);
        assert!((view.scale - 1.92).abs() < 1e-9);

        let before = view.lon_lat_at(100.0, 200.0, 720.0, 360.0);
        view.zoom(2.0, 100.0, 200.0, 720.0, 360.0, 0.1);
        let after = view.lon_lat_at(100.0, 200.0, 720.0, 360.0);
        assert!((before.0 - after.0).abs() < 1e-6);
        assert!((before.1 - after.1).abs() < 1e-6);
    }

    #[test]
    fn set_view_validates_and_updates_fields() {
        let mut state = MapState::default();
        assert!(
            state
                .set_view(None, None, None)
                .unwrap_err()
                .contains("no map view fields")
        );
        assert!(state.set_view(Some(181.0), None, None).is_err());
        assert!(state.set_view(None, Some(-91.0), None).is_err());
        assert!(state.set_view(None, None, Some(0.0)).is_err());
        assert!(
            state
                .set_view(None, None, Some(MAX_MAP_SCALE + 1.0))
                .is_err()
        );

        state.set_view(Some(10.0), Some(45.0), Some(2.0)).unwrap();
        assert_eq!(state.view.center_lon, 10.0);
        assert_eq!(state.view.center_lat, 45.0);
        assert!((state.view.scale - 2.0).abs() < 1e-9);
        assert!(state.view.has_scale);
        state.set_view(Some(-5.0), None, None).unwrap();
        assert_eq!(state.view.center_lon, -5.0);
        assert_eq!(state.view.center_lat, 45.0);
        assert!((state.view.scale - 2.0).abs() < 1e-9);
    }

    #[test]
    fn open_state_tracks_memory_and_close_clears_it() {
        let mut state = MapState::default();
        assert_eq!(state.memory_status(), None);
        state.set_open(true);
        state.load_status = MapLoadStatus::Loaded;
        state.memory_bytes = 1234;
        assert_eq!(state.memory_status(), Some(MapMemoryStatus::Loaded(1234)));
        state.viewport_size = Some((100.0, 100.0));
        state.set_open(false);
        assert_eq!(state.load_status, MapLoadStatus::Closed);
        assert_eq!(state.memory_bytes, 0);
        assert_eq!(state.viewport_size, None);
        assert_eq!(state.memory_status(), None);
    }
}
