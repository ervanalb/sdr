//! GPU map panel scene lifecycle, interaction, and label overlay.

use super::data_dir;
use super::renderer::{MapCallback, MapGpuData, MapViewParams};
use super::source::{
    MapGeometry, PlaceLabel, files_present, labels_memory_bytes, load_map_geometry,
};
use super::state::{MapLoadStatus, MapState, MapViewState};
use eframe::egui;
use eframe::wgpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

const OCEAN_COLOR: egui::Color32 = egui::Color32::from_rgb(22, 38, 56);

enum SceneLoad {
    Missing,
    Loading {
        receiver: Receiver<Result<MapGeometry, String>>,
        cancel: Arc<AtomicBool>,
    },
    Loaded,
    Failed(String),
}

struct MapScene {
    load: SceneLoad,
    gpu: Option<Arc<MapGpuData>>,
    labels: Vec<PlaceLabel>,
    memory_bytes: u64,
}

impl MapScene {
    fn new() -> Self {
        Self {
            load: SceneLoad::Missing,
            gpu: None,
            labels: Vec::new(),
            memory_bytes: 0,
        }
    }

    fn cancel_load(&mut self) {
        if let SceneLoad::Loading { cancel, .. } = &self.load {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    fn release(&mut self) {
        self.cancel_load();
        self.gpu = None;
        self.labels.clear();
        self.memory_bytes = 0;
    }
}

enum PanelMode {
    Loading,
    Missing,
    Loaded,
    Failed(String),
}

/// GUI-owned GPU scene for the pop-out map panel. Open state, view, download
/// progress, and reported status live in the core's [`MapState`] so MCP
/// commands and the GUI share one source of truth.
pub struct MapPanel {
    scene: Option<MapScene>,
    seen_download_serial: u64,
}

impl Default for MapPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl MapPanel {
    pub fn new() -> Self {
        Self {
            scene: None,
            seen_download_serial: 0,
        }
    }

    /// Drop the GPU scene and cancel any load when the core reports the map
    /// panel closed, even though the closed panel is not drawn.
    pub fn sync_closed(&mut self, map_state: &mut MapState) {
        if map_state.open {
            return;
        }
        if let Some(mut scene) = self.scene.take() {
            scene.release();
        }
        map_state.load_status = MapLoadStatus::Closed;
        map_state.memory_bytes = 0;
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        map_state: &mut MapState,
    ) {
        if !map_state.open {
            if let Some(mut scene) = self.scene.take() {
                scene.release();
            }
            map_state.load_status = MapLoadStatus::Closed;
            map_state.memory_bytes = 0;
            return;
        }
        // Fill the panel's full available area in every state so the first
        // loading/missing frame does not shrink a resizable panel to its
        // minimum size.
        let full_size = ui.available_size();
        ui.set_min_size(full_size);

        let completed_serial = map_state.download.completed_serial();
        if completed_serial != self.seen_download_serial {
            self.seen_download_serial = completed_serial;
            if let Some(scene) = &mut self.scene {
                start_load(scene, map_state);
            }
        }
        if self.scene.is_none() {
            self.seen_download_serial = completed_serial;
            let mut scene = MapScene::new();
            start_load(&mut scene, map_state);
            self.scene = Some(scene);
        }

        self.poll_load(device, queue, target_format, map_state);

        let mode = match self.scene.as_ref().map(|scene| &scene.load) {
            Some(SceneLoad::Loaded) => PanelMode::Loaded,
            Some(SceneLoad::Loading { .. }) => PanelMode::Loading,
            Some(SceneLoad::Failed(error)) => PanelMode::Failed(error.clone()),
            Some(SceneLoad::Missing) | None => PanelMode::Missing,
        };
        match mode {
            PanelMode::Loaded => self.map_canvas_ui(ui, map_state),
            PanelMode::Loading => {
                centered_message(ui, |ui| {
                    ui.add(egui::Spinner::new());
                    ui.label("Loading map data...");
                });
            }
            PanelMode::Missing => {
                centered_message(ui, |ui| {
                    ui.label("Natural Earth 1:10m map data is not downloaded.");
                    ui.add_space(6.0);
                    map_state.download_ui(ui);
                });
            }
            PanelMode::Failed(error) => {
                centered_message(ui, |ui| {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        format!("Could not load map data: {error}"),
                    );
                    ui.add_space(6.0);
                    map_state.download_ui(ui);
                });
            }
        }
    }

    fn poll_load(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        map_state: &mut MapState,
    ) {
        let Some(scene) = &mut self.scene else {
            return;
        };
        let result = match &mut scene.load {
            SceneLoad::Loading { receiver, .. } => match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err("map loading thread stopped unexpectedly".to_string()))
                }
            },
            _ => None,
        };
        let Some(result) = result else {
            return;
        };
        match result {
            Ok(mut geometry) => {
                let labels = std::mem::take(&mut geometry.labels);
                let gpu = Arc::new(MapGpuData::new(device, queue, target_format, &geometry));
                let memory_bytes = gpu.memory_bytes() + labels_memory_bytes(&labels);
                drop(geometry);
                scene.gpu = Some(gpu);
                scene.labels = labels;
                scene.memory_bytes = memory_bytes;
                scene.load = SceneLoad::Loaded;
                map_state.load_status = MapLoadStatus::Loaded;
                map_state.memory_bytes = memory_bytes;
            }
            Err(error) => {
                scene.load = SceneLoad::Failed(error.clone());
                map_state.load_status = MapLoadStatus::Failed(error);
                map_state.memory_bytes = 0;
            }
        }
    }

    fn map_canvas_ui(&mut self, ui: &mut egui::Ui, map_state: &mut MapState) {
        let Some(scene) = self.scene.as_mut() else {
            return;
        };
        let Some(gpu) = scene.gpu.clone() else {
            return;
        };
        let available = ui.available_size();
        if available.x <= 1.0 || available.y <= 1.0 {
            return;
        }
        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        let size = rect.size();
        map_state.view.ensure_initialized(size.x, size.y);
        let min_scale = MapViewState::fit_scale(size.x, size.y) * 0.5;

        if response.dragged() {
            let delta = response.drag_delta();
            map_state.view.pan(delta.x, delta.y);
        }

        let pointer = ui.input(|input| input.pointer.hover_pos());
        let scroll = ui.input(|input| input.smooth_scroll_delta);
        let zoom_delta = ui.input(|input| input.zoom_delta());
        if response.hovered() {
            let anchor = pointer
                .map(|pointer| (pointer.x - rect.min.x, pointer.y - rect.min.y))
                .unwrap_or((size.x * 0.5, size.y * 0.5));
            if (zoom_delta - 1.0).abs() > 1e-4 {
                map_state.view.zoom(
                    zoom_delta as f64,
                    anchor.0,
                    anchor.1,
                    size.x,
                    size.y,
                    min_scale,
                );
            }
            if scroll.y != 0.0 {
                let factor = (scroll.y as f64 * 0.004).exp();
                map_state
                    .view
                    .zoom(factor, anchor.0, anchor.1, size.x, size.y, min_scale);
            }
        }
        if response.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }

        let pixels_per_point = ui.ctx().pixels_per_point();
        map_state.viewport_size = Some((size.x, size.y));
        let view_params = MapViewParams {
            center_lon: map_state.view.center_lon as f32,
            center_lat: map_state.view.center_lat as f32,
            scale_x: map_state.view.scale as f32,
            scale_y: map_state.view.scale as f32,
            pixels_per_point,
            viewport_width: size.x,
            viewport_height: size.y,
        };
        let zoom_level = map_state.view.zoom_level().unwrap_or(0.0);

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, OCEAN_COLOR);
        painter.add(egui_wgpu::Callback::new_paint_callback(
            rect,
            MapCallback {
                gpu,
                view: view_params,
            },
        ));

        // Place labels are kept on the CPU and only the visible subset is
        // submitted to egui; the dots and all map geometry are GPU-drawn.
        let font_id = egui::FontId::proportional(10.0);
        let label_color = egui::Color32::from_rgb(238, 236, 228);
        let shadow_color = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 190);
        for label in &scene.labels {
            if label.min_zoom > zoom_level - 0.5 {
                continue;
            }
            let local =
                map_state
                    .view
                    .project(label.position[0], label.position[1], size.x, size.y);
            let position = rect.min + egui::vec2(local.0, local.1);
            if !rect.expand(80.0).contains(position) {
                continue;
            }
            let anchor = egui::Align2::LEFT_CENTER;
            let text_position = position + egui::vec2(5.0, 0.0);
            painter.text(
                text_position + egui::vec2(1.0, 1.0),
                anchor,
                &label.name,
                font_id.clone(),
                shadow_color,
            );
            painter.text(
                text_position,
                anchor,
                &label.name,
                font_id.clone(),
                label_color,
            );
        }
    }
}

fn centered_message(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    let size = ui.available_size();
    ui.allocate_ui_with_layout(size, egui::Layout::top_down(egui::Align::Center), |ui| {
        ui.add_space((size.y * 0.3).max(8.0));
        add_contents(ui);
    });
}

fn start_load(scene: &mut MapScene, map_state: &mut MapState) {
    scene.release();
    map_state.memory_bytes = 0;

    let Some(dir) = data_dir() else {
        let error = "no user config directory is available".to_string();
        scene.load = SceneLoad::Failed(error.clone());
        map_state.load_status = MapLoadStatus::Failed(error);
        return;
    };
    if !files_present(&dir) {
        scene.load = SceneLoad::Missing;
        map_state.load_status = MapLoadStatus::Missing;
        return;
    }

    let (sender, receiver) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let thread_cancel = Arc::clone(&cancel);
    let spawn = std::thread::Builder::new()
        .name("sdr-map-load".to_string())
        .spawn(move || {
            let result = load_map_geometry(&dir, &thread_cancel);
            let _ = sender.send(result);
        });
    match spawn {
        Ok(_) => {
            scene.load = SceneLoad::Loading { receiver, cancel };
            map_state.load_status = MapLoadStatus::Loading;
        }
        Err(error) => {
            let error = format!("could not start map loader: {error}");
            scene.load = SceneLoad::Failed(error.clone());
            map_state.load_status = MapLoadStatus::Failed(error);
        }
    }
}
