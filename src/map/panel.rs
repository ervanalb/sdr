//! GPU map panel scene lifecycle, interaction, and label overlay.

use super::data_dir;
use super::renderer::{MapCallback, MapGpuData, MapViewParams};
use super::source::{
    MapGeometry, PlaceLabel, files_present, labels_memory_bytes, load_map_geometry,
};
use super::state::{MapLoadStatus, MapState, MapViewState};
use crate::aircraft::{AircraftId, AircraftState};
use crate::document::DocumentId;
use crate::ui_glyphs;
use eframe::egui;
use eframe::wgpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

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
    selected_aircraft: Option<AircraftId>,
    selected_aircraft_document: Option<DocumentId>,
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
            selected_aircraft: None,
            selected_aircraft_document: None,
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

    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        map_state: &mut MapState,
        aircraft: &AircraftState,
        playhead: f64,
        document_id: DocumentId,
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
            PanelMode::Loaded => self.map_canvas_ui(ui, map_state, aircraft, playhead, document_id),
            PanelMode::Loading => {
                centered_message(ui, |ui| {
                    ui.add(egui::Spinner::new());
                    ui.label("Loading map data...");
                });
            }
            PanelMode::Missing => {
                centered_message(ui, |ui| {
                    ui.label("Natural Earth 1:10m map data (countries, states, places, lakes, rivers, roads) is not downloaded.");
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

    #[allow(clippy::too_many_arguments)]
    fn map_canvas_ui(
        &mut self,
        ui: &mut egui::Ui,
        map_state: &mut MapState,
        aircraft: &AircraftState,
        playhead: f64,
        document_id: DocumentId,
    ) {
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
            scale: map_state.view.scale as f32,
            pixels_per_point,
            viewport_width: size.x,
            viewport_height: size.y,
        };
        let zoom_level = map_state.view.zoom_level().unwrap_or(0.0);
        // Natural Earth MIN_ZOOM values target web-map zoom levels; the panel
        // zoom has a +1.5 bias for place dots, so remove that bias here to
        // keep labels thinner when zoomed out.
        let label_zoom = zoom_level - 1.5;

        let painter = ui.painter_at(rect);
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
        let label_color = egui::Color32::WHITE;
        for label in &scene.labels {
            if label.min_zoom > label_zoom {
                continue;
            }
            let Some(local) =
                map_state
                    .view
                    .project(label.position[0], label.position[1], size.x, size.y)
            else {
                continue;
            };
            let position = rect.min + egui::vec2(local.0, local.1);
            if !rect.expand(80.0).contains(position) {
                continue;
            }
            let anchor = egui::Align2::LEFT_CENTER;
            let text_position = position + egui::vec2(5.0, 0.0);
            painter.text(
                text_position,
                anchor,
                &label.name,
                font_id.clone(),
                label_color,
            );
        }

        self.draw_aircraft_overlay(
            ui,
            &painter,
            rect,
            &response,
            map_state.view,
            aircraft,
            playhead,
            document_id,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_aircraft_overlay(
        &mut self,
        ui: &mut egui::Ui,
        painter: &egui::Painter,
        rect: egui::Rect,
        response: &egui::Response,
        view: MapViewState,
        aircraft_state: &AircraftState,
        playhead: f64,
        document_id: DocumentId,
    ) {
        const AIRCRAFT_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
        const TRACK_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
        const ICON_HIT_RADIUS: f32 = 14.0;

        if self.selected_aircraft_document != Some(document_id) {
            self.selected_aircraft_document = Some(document_id);
            self.selected_aircraft = None;
        }
        if self
            .selected_aircraft
            .is_some_and(|id| aircraft_state.get(id).is_none())
        {
            self.selected_aircraft = None;
        }

        let size = rect.size();
        let mut visible: Vec<(AircraftId, egui::Pos2, f64)> = Vec::new();
        for (&id, aircraft) in &aircraft_state.aircraft {
            let Some(position) = aircraft.position_at(playhead) else {
                continue;
            };
            let Some((local_x, local_y)) = view.project(
                position.longitude as f32,
                position.latitude as f32,
                size.x,
                size.y,
            ) else {
                continue;
            };
            let screen = rect.min + egui::vec2(local_x, local_y);
            if !rect.expand(24.0).contains(screen) {
                continue;
            }
            let heading = aircraft.heading_at(playhead).unwrap_or(0.0);
            let screen_heading =
                view.project_heading(position.longitude as f32, position.latitude as f32, heading);
            visible.push((id, screen, screen_heading));
        }

        if response.clicked()
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let nearest = visible
                .iter()
                .filter_map(|(id, screen, _)| {
                    let distance = screen.distance(pointer);
                    (distance <= ICON_HIT_RADIUS).then_some((distance, *id))
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            self.selected_aircraft = nearest.map(|(_, id)| id);
        }

        if let Some(selected_id) = self.selected_aircraft
            && let Some(selected) = aircraft_state.get(selected_id)
        {
            let mut previous: Option<egui::Pos2> = None;
            for sample in &selected.position.samples {
                let next = view
                    .project(
                        sample.value.longitude as f32,
                        sample.value.latitude as f32,
                        size.x,
                        size.y,
                    )
                    .map(|(x, y)| rect.min + egui::vec2(x, y));
                if let (Some(from), Some(to)) = (previous, next) {
                    painter.line_segment([from, to], egui::Stroke::new(2.0, TRACK_COLOR));
                }
                previous = next;
            }
        }

        let mut selected_screen = None;
        for (id, screen, heading) in &visible {
            let is_selected = self.selected_aircraft == Some(*id);
            draw_plane_icon(painter, *screen, *heading, is_selected);
            if is_selected {
                selected_screen = Some(*screen);
            }
        }

        if let Some(selected_id) = self.selected_aircraft
            && let Some(selected) = aircraft_state.get(selected_id)
            && let Some(anchor) = selected_screen
        {
            let title = match selected
                .flight_id_value()
                .map(str::trim)
                .filter(|name| !name.is_empty())
            {
                Some(name) => format!("{name} (ICAO {:06X})", selected.id),
                None => format!("ICAO {:06X}", selected.id),
            };
            let mut lines = Vec::new();
            if let Some(ground_speed) = selected.ground_speed_at(playhead) {
                lines.push(format!("Ground speed: {ground_speed:.0} kt"));
            } else if let Some(airspeed) = selected.airspeed_at(playhead) {
                lines.push(format!("Airspeed: {airspeed:.0} kt"));
            }
            if let Some(altitude) = selected.altitude_at(playhead) {
                let source = match altitude.source {
                    crate::aircraft::AltitudeSource::Barometric => "barometric",
                    crate::aircraft::AltitudeSource::Gnss => "GNSS",
                };
                lines.push(format!("Altitude: {:.0} ft ({source})", altitude.feet));
            }
            if let Some(heading) = selected.heading.value_at(playhead).copied() {
                lines.push(format!("Heading: {heading:.0}{}", ui_glyphs::DEGREE));
            }
            if let Some(track) = selected.track_at(playhead) {
                lines.push(format!("Track: {track:.0}{}", ui_glyphs::DEGREE));
            }
            if let Some(rate) = selected.vertical_rate_at(playhead) {
                lines.push(format!("Vertical rate: {rate:+.0} ft/min"));
            }
            if selected.on_ground_at(playhead) == Some(true) {
                lines.push("On ground".to_string());
            }
            if let Some(position) = selected.position_at(playhead) {
                lines.push(format!(
                    "Position: {:.4}, {:.4}",
                    position.latitude, position.longitude
                ));
            }
            if let Some(capabilities) = selected.capabilities() {
                if let Some(version) = capabilities.adsb_version {
                    lines.push(format!("ADS-B version: {version}"));
                } else if let Some(description) = &capabilities.ca_description {
                    lines.push(format!("Transponder: {description}"));
                }
            }

            let popup_pos = anchor + egui::vec2(16.0, 16.0);
            let popup_id = ui
                .scope_id()
                .with(("aircraft_popup", document_id, selected_id));
            egui::Area::new(popup_id)
                .order(egui::Order::Tooltip)
                .fixed_pos(popup_pos)
                .constrain_to(rect)
                .interactable(false)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width(220.0);
                        ui.label(egui::RichText::new(title).strong().color(AIRCRAFT_COLOR));
                        for line in lines {
                            ui.label(line);
                        }
                    });
                });
        }
    }
}

fn rotate_plane_point(
    center: egui::Pos2,
    point: egui::Vec2,
    heading_deg: f64,
    size: f32,
) -> egui::Pos2 {
    let angle = heading_deg.to_radians() as f32;
    let (sin, cos) = angle.sin_cos();
    let x = point.x * size;
    let y = point.y * size;
    center + egui::vec2(x * cos - y * sin, x * sin + y * cos)
}

fn draw_plane_icon(painter: &egui::Painter, center: egui::Pos2, heading_deg: f64, selected: bool) {
    const AIRCRAFT_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
    const SELECTED_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 178, 80);
    const OUTLINE: egui::Color32 = egui::Color32::from_rgb(110, 55, 0);

    let size = if selected { 11.0 } else { 9.0 };
    let color = if selected {
        SELECTED_COLOR
    } else {
        AIRCRAFT_COLOR
    };
    let stroke = if selected {
        egui::Stroke::new(1.0, egui::Color32::WHITE)
    } else {
        egui::Stroke::new(0.8, OUTLINE)
    };
    let parts: [&[(f32, f32)]; 5] = [
        // Fuselage
        &[
            (0.0, -1.0),
            (0.14, -0.1),
            (0.1, 0.85),
            (-0.1, 0.85),
            (-0.14, -0.1),
        ],
        // Left and right wings
        &[(-0.1, -0.16), (-0.95, 0.3), (-0.1, 0.08)],
        &[(0.1, -0.16), (0.1, 0.08), (0.95, 0.3)],
        // Left and right tail surfaces
        &[(-0.08, 0.72), (-0.38, 0.98), (-0.08, 0.98)],
        &[(0.08, 0.72), (0.08, 0.98), (0.38, 0.98)],
    ];
    for (index, part) in parts.iter().enumerate() {
        let points = part
            .iter()
            .map(|&(x, y)| rotate_plane_point(center, egui::vec2(x, y), heading_deg, size))
            .collect::<Vec<_>>();
        painter.add(egui::Shape::convex_polygon(
            points,
            color,
            if index == 0 {
                stroke
            } else {
                egui::Stroke::NONE
            },
        ));
    }
    if selected {
        painter.circle_stroke(
            center,
            size + 3.0,
            egui::Stroke::new(1.2, egui::Color32::WHITE),
        );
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
