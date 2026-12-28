//! Core-owned map panel state: open flag, view, load status, memory usage,
//! and the shared map-data downloader.

use super::download::{MapDownloadState, MapDownloadStatus};
use super::{data_dir, files_present};
use serde_json::{Value, json};

/// Largest allowed map scale in logical points per degree.
pub const MAX_MAP_SCALE: f64 = 65536.0;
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
    /// Logical points per degree at the globe center for a fit of the whole
    /// sphere in the panel.
    pub fn fit_scale(width: f32, height: f32) -> f64 {
        let width = width.max(1.0) as f64;
        let height = height.max(1.0) as f64;
        let radius = width.min(height) * 0.5 * FIT_MARGIN;
        (radius * std::f64::consts::PI / 180.0).max(0.001)
    }

    /// Fit the whole globe once the panel has a size. A center set by MCP
    /// before the first draw is preserved.
    pub fn ensure_initialized(&mut self, width: f32, height: f32) {
        if !self.has_scale {
            self.scale = Self::fit_scale(width, height);
            self.has_scale = true;
        }
    }

    pub fn clamp_center(&mut self) {
        self.center_lon = wrap_lon_deg(self.center_lon);
        self.center_lat = self.center_lat.clamp(-90.0, 90.0);
    }

    /// Center the view on a geographic point, keeping the current scale.
    pub fn center_on(&mut self, longitude: f64, latitude: f64) {
        self.center_lon = wrap_lon_deg(longitude);
        self.center_lat = latitude.clamp(-90.0, 90.0);
    }

    fn radius_px(&self) -> f64 {
        self.scale * 180.0 / std::f64::consts::PI
    }

    /// Orthographic projection of a point on the globe to panel-local logical
    /// pixels. Returns `None` when the point is on the far hemisphere or too
    /// close to the limb to label.
    pub fn project(&self, lon: f32, lat: f32, width: f32, height: f32) -> Option<(f32, f32)> {
        let (east, north, forward) = view_rows(self.center_lon, self.center_lat);
        let point = sphere_point(lon as f64, lat as f64);
        let visibility = dot(forward, point);
        if visibility <= 0.02 {
            return None;
        }
        let x = dot(east, point);
        let y = dot(north, point);
        let radius = self.radius_px();
        Some((
            (width as f64 * 0.5 + x * radius) as f32,
            (height as f64 * 0.5 - y * radius) as f32,
        ))
    }

    /// Screen-space angle in degrees clockwise from screen-up for an object at
    /// `(lon, lat)` moving along true heading `heading_deg`, accounting for the
    /// orthographic projection's local tangent basis.
    pub fn project_heading(&self, lon: f32, lat: f32, heading_deg: f64) -> f64 {
        let (east, north, _) = view_rows(self.center_lon, self.center_lat);
        let lon = (lon as f64).to_radians();
        let lat = (lat as f64).to_radians();
        let north_tangent = [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()];
        let east_tangent = [-lon.sin(), lon.cos(), 0.0];
        let heading = heading_deg.to_radians();
        let sin_heading = heading.sin();
        let cos_heading = heading.cos();
        let direction = [
            cos_heading * north_tangent[0] + sin_heading * east_tangent[0],
            cos_heading * north_tangent[1] + sin_heading * east_tangent[1],
            cos_heading * north_tangent[2] + sin_heading * east_tangent[2],
        ];
        let view_x = dot(east, direction);
        let view_y = dot(north, direction);
        view_x.atan2(view_y).to_degrees()
    }

    /// Drag panning: rotating the globe under the pointer while keeping the
    /// north direction up at the view center.
    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        if self.scale <= 0.0 {
            return;
        }
        let radius = self.radius_px();
        if radius <= 0.0 {
            return;
        }
        let cos_lat = self.center_lat.to_radians().cos().abs().max(0.15);
        let delta_lon = -(delta_x as f64) / (radius * cos_lat);
        let delta_lat = delta_y as f64 / radius;
        self.center_lon = wrap_lon_deg(self.center_lon + delta_lon.to_degrees());
        self.center_lat = (self.center_lat + delta_lat.to_degrees()).clamp(-90.0, 90.0);
    }

    /// Zoom around a panel-local pointer anchor, keeping the globe point under
    /// the anchor at the same screen position when both disks contain it.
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
        let old_scale = self.scale;
        let new_scale = (old_scale * factor).clamp(min_scale.min(MAX_MAP_SCALE), MAX_MAP_SCALE);
        if new_scale == old_scale {
            return;
        }
        let old_radius = old_scale * 180.0 / std::f64::consts::PI;
        let new_radius = new_scale * 180.0 / std::f64::consts::PI;
        let offset_x = anchor_x as f64 - width as f64 * 0.5;
        let offset_y = anchor_y as f64 - height as f64 * 0.5;
        let distance_sq = offset_x * offset_x + offset_y * offset_y;

        if old_radius > 0.0
            && new_radius > 0.0
            && distance_sq <= old_radius * old_radius
            && distance_sq <= new_radius * new_radius
        {
            let view_x = offset_x / old_radius;
            let view_y = -offset_y / old_radius;
            let view_z = (1.0 - view_x * view_x - view_y * view_y).max(0.0).sqrt();
            let (east, north, forward) = view_rows(self.center_lon, self.center_lat);
            let point = [
                east[0] * view_x + north[0] * view_y + forward[0] * view_z,
                east[1] * view_x + north[1] * view_y + forward[1] * view_z,
                east[2] * view_x + north[2] * view_y + forward[2] * view_z,
            ];
            let target_x = offset_x / new_radius;
            let target_y = -offset_y / new_radius;
            let target_z = (1.0 - target_x * target_x - target_y * target_y)
                .max(0.0)
                .sqrt();
            if let Some((lon, lat)) =
                center_for_anchor(point, target_x, target_y, target_z, self.center_lon)
            {
                self.scale = new_scale;
                self.center_lon = lon;
                self.center_lat = lat;
                self.clamp_center();
                return;
            }
        }
        self.scale = new_scale;
    }

    /// Effective Natural Earth label zoom, with the panel-zoom bias applied.
    pub fn zoom_level(&self) -> Option<f32> {
        if !self.has_scale || self.scale <= 0.0 {
            return None;
        }
        Some(((self.scale * 360.0 / 256.0).log2() + 1.5) as f32)
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn wrap_lon_deg(lon: f64) -> f64 {
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

fn sphere_point(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    let cos_lat = lat.cos();
    [cos_lat * lon.cos(), cos_lat * lon.sin(), lat.sin()]
}

/// Orthographic view basis for a center point: east, north tangent, and the
/// direction toward the viewer (the center point itself).
fn view_rows(center_lon_deg: f64, center_lat_deg: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let lon = center_lon_deg.to_radians();
    let lat = center_lat_deg.to_radians();
    let east = [-lon.sin(), lon.cos(), 0.0];
    let forward = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    let north = [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()];
    (east, north, forward)
}

/// Find a north-up view center that maps the ECEF sphere point `point` to
/// the desired view coordinates `(target_x, target_y, target_z)`.
fn center_for_anchor(
    point: [f64; 3],
    target_x: f64,
    target_y: f64,
    target_z: f64,
    current_lon_deg: f64,
) -> Option<(f64, f64)> {
    let rho = (point[0] * point[0] + point[1] * point[1]).sqrt();
    if rho < 1e-7 {
        // A pole has no horizontal longitude component; keep the current
        // longitude and solve latitude from the projected y/z coordinates.
        if target_x.abs() > 1e-5 {
            return None;
        }
        let pz = point[2];
        let sin_lat = (target_z / pz).clamp(-1.0, 1.0);
        let cos_lat = (target_y / pz).clamp(-1.0, 1.0);
        if cos_lat < 0.0 {
            return None;
        }
        let lat = sin_lat.atan2(cos_lat).to_degrees();
        return Some((current_lon_deg, lat));
    }
    let denominator = target_y * target_y + target_z * target_z;
    if denominator < 1e-12 {
        return None;
    }
    let x_abs = (rho * rho - target_x * target_x).max(0.0).sqrt();
    let cos_lat_pos = (target_z * x_abs + target_y * point[2]) / denominator;
    let x = if cos_lat_pos >= 0.0 { x_abs } else { -x_abs };
    let cos_lat = (target_z * x + target_y * point[2]) / denominator;
    let sin_lat = (target_z * point[2] - target_y * x) / denominator;
    if cos_lat < 0.0 {
        return None;
    }
    let lat = sin_lat.atan2(cos_lat);
    let delta = (-target_x).atan2(x);
    let alpha = point[1].atan2(point[0]);
    Some(((alpha + delta).to_degrees(), lat.to_degrees()))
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
    fn view_fit_projection_and_visibility() {
        let mut view = MapViewState::default();
        view.ensure_initialized(720.0, 360.0);
        assert!(view.has_scale);
        let expected_radius = 360.0 * 0.5 * FIT_MARGIN;
        assert!((view.radius_px() - expected_radius).abs() < 1e-6);

        let (x, y) = view.project(0.0, 0.0, 720.0, 360.0).unwrap();
        assert!((x - 360.0).abs() < 1e-4);
        assert!((y - 180.0).abs() < 1e-4);
        // The far side of the globe is not projected.
        assert!(view.project(180.0, 0.0, 720.0, 360.0).is_none());

        view.ensure_initialized(720.0, 360.0);
        assert!((view.radius_px() - expected_radius).abs() < 1e-6);
    }

    #[test]
    fn zoom_keeps_the_anchor_point_under_the_pointer() {
        let mut view = MapViewState {
            center_lon: 10.0,
            center_lat: 45.0,
            scale: 4.0,
            has_scale: true,
        };
        let width = 800.0;
        let height = 400.0;
        let (anchor_x, anchor_y) = view.project(14.0, 49.0, width, height).unwrap();
        view.zoom(2.0, anchor_x, anchor_y, width, height, 0.1);
        let (new_x, new_y) = view.project(14.0, 49.0, width, height).unwrap();
        assert!((new_x - anchor_x).abs() < 0.05, "{new_x} vs {anchor_x}");
        assert!((new_y - anchor_y).abs() < 0.05, "{new_y} vs {anchor_y}");
        assert!((view.scale - 8.0).abs() < 1e-9);
    }

    #[test]
    fn pan_moves_the_center_on_the_globe() {
        let mut view = MapViewState {
            center_lon: 0.0,
            center_lat: 0.0,
            scale: 4.0,
            has_scale: true,
        };
        let radius = view.radius_px();
        view.pan(radius as f32, 0.0);
        assert!((view.center_lon + 180.0 / std::f64::consts::PI).abs() < 0.1);
        view.pan(0.0, radius as f32);
        assert!((view.center_lat - 180.0 / std::f64::consts::PI).abs() < 0.1);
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
