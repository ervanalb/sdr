//! GPU map panel scene lifecycle, interaction, and label overlay.

use super::data_dir;
use super::renderer::{MapCallback, MapGpuData, MapViewParams};
use super::source::{
    MapGeometry, PlaceLabel, files_present, labels_memory_bytes, load_map_geometry,
};
use super::state::{MapLoadStatus, MapState, MapViewState};
use crate::aircraft::{
    AdsbCapabilities, Aircraft, AircraftId, AircraftState, AltitudeSource, PacketReference,
};
use crate::document::DocumentId;
use crate::ui_glyphs;
use eframe::egui;
use eframe::wgpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

const MAP_LIST_PANEL_DEFAULT_WIDTH: f32 = 212.0;
const MAP_LIST_PANEL_MIN_WIDTH: f32 = 120.0;
const MAP_LIST_PANEL_MAX_WIDTH: f32 = 460.0;
const MAP_DETAIL_PANEL_DEFAULT_WIDTH: f32 = 312.0;
const MAP_DETAIL_PANEL_MIN_WIDTH: f32 = 180.0;
const MAP_DETAIL_PANEL_MAX_WIDTH: f32 = 520.0;
const MAP_OVERLAY_PADDING: i8 = 6;
const MAP_RESIZE_HANDLE_WIDTH: f32 = 5.0;
const AIRCRAFT_STALE_EXTRAPOLATION_SECONDS: f64 = 10.0;
const AIRCRAFT_ICON_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
const AIRCRAFT_ICON_STALE_COLOR: egui::Color32 = egui::Color32::from_gray(130);

fn aircraft_icon_color(stale: bool) -> egui::Color32 {
    if stale {
        AIRCRAFT_ICON_STALE_COLOR
    } else {
        AIRCRAFT_ICON_COLOR
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverlaySide {
    Left,
    Right,
}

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

/// Actions requested by one frame of the aircraft map overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct MapPanelAction {
    /// Move the playhead to this document time when the transport is stopped.
    pub seek_time: Option<f64>,
    /// Select this ADS-B packet in its processor history.
    pub reveal_packet: Option<PacketReference>,
}

/// GUI-owned GPU scene for the pop-out map panel. Open state, view, download
/// progress, and reported status live in the core's [`MapState`] so MCP
/// commands and the GUI share one source of truth.
pub struct MapPanel {
    scene: Option<MapScene>,
    seen_download_serial: u64,
    selected_aircraft: Option<AircraftId>,
    selected_aircraft_document: Option<DocumentId>,
    list_panel_width: f32,
    detail_panel_width: f32,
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
            list_panel_width: MAP_LIST_PANEL_DEFAULT_WIDTH,
            detail_panel_width: MAP_DETAIL_PANEL_DEFAULT_WIDTH,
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
    ) -> MapPanelAction {
        let mut action = MapPanelAction::default();
        if !map_state.open {
            if let Some(mut scene) = self.scene.take() {
                scene.release();
            }
            map_state.load_status = MapLoadStatus::Closed;
            map_state.memory_bytes = 0;
            return action;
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

        if self.selected_aircraft_document != Some(document_id) {
            self.selected_aircraft_document = Some(document_id);
            self.selected_aircraft = None;
        }
        if self
            .selected_aircraft
            .is_some_and(|id| aircraft.get(id).is_none())
        {
            self.selected_aircraft = None;
        }

        let panel_rect = ui.available_rect_before_wrap();
        let previous_selected = self.selected_aircraft;
        let show_list = !aircraft.is_empty();
        let map_size = panel_rect.size();
        let map_view = map_state.view;
        if show_list {
            let left_inset = self.list_panel_width;
            let right_inset = if self.selected_aircraft.is_some() {
                self.detail_panel_width
            } else {
                0.0
            };
            let visible_map_rect = map_visible_area(map_size, left_inset, right_inset);
            let list_panel_width = &mut self.list_panel_width;
            let selected_aircraft = &mut self.selected_aircraft;
            map_overlay_panel(
                ui.ctx(),
                egui::Id::unique("map_aircraft_list_panel"),
                panel_rect,
                OverlaySide::Left,
                list_panel_width,
                MAP_LIST_PANEL_MIN_WIDTH,
                MAP_LIST_PANEL_MAX_WIDTH,
                |ui| {
                    aircraft_list_ui(
                        ui,
                        aircraft,
                        playhead,
                        map_view,
                        map_size,
                        visible_map_rect,
                        selected_aircraft,
                    )
                },
            );
        }

        if let Some(selected_id) = self.selected_aircraft
            && let Some(selected) = aircraft.get(selected_id)
        {
            let left_inset = if show_list {
                self.list_panel_width
            } else {
                0.0
            };
            let visible_map_rect = map_visible_area(map_size, left_inset, self.detail_panel_width);
            let icon_color = aircraft_icon_color(aircraft_icon_needs_gray(
                selected,
                playhead,
                map_view,
                map_size,
                visible_map_rect,
            ));
            map_overlay_panel(
                ui.ctx(),
                egui::Id::unique("map_aircraft_detail_panel"),
                panel_rect,
                OverlaySide::Right,
                &mut self.detail_panel_width,
                MAP_DETAIL_PANEL_MIN_WIDTH,
                MAP_DETAIL_PANEL_MAX_WIDTH,
                |ui| {
                    aircraft_detail_ui(
                        ui,
                        selected,
                        playhead,
                        icon_color,
                        &mut action.reveal_packet,
                    )
                },
            );
        }

        let selected_after_panels = self.selected_aircraft;
        maybe_pan_to_selected(
            previous_selected,
            selected_after_panels,
            aircraft,
            playhead,
            map_state,
            panel_rect,
            if show_list {
                self.list_panel_width
            } else {
                0.0
            },
            if selected_after_panels.is_some() {
                self.detail_panel_width
            } else {
                0.0
            },
        );

        let mode = match self.scene.as_ref().map(|scene| &scene.load) {
            Some(SceneLoad::Loaded) => PanelMode::Loaded,
            Some(SceneLoad::Loading { .. }) => PanelMode::Loading,
            Some(SceneLoad::Failed(error)) => PanelMode::Failed(error.clone()),
            Some(SceneLoad::Missing) | None => PanelMode::Missing,
        };
        match mode {
            PanelMode::Loaded => self.map_canvas_ui(ui, map_state, aircraft, playhead, &mut action),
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
        let final_selected = self.selected_aircraft;
        maybe_pan_to_selected(
            selected_after_panels,
            final_selected,
            aircraft,
            playhead,
            map_state,
            panel_rect,
            if !aircraft.is_empty() {
                self.list_panel_width
            } else {
                0.0
            },
            if final_selected.is_some() {
                self.detail_panel_width
            } else {
                0.0
            },
        );
        action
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

    fn map_canvas_ui(
        &mut self,
        ui: &mut egui::Ui,
        map_state: &mut MapState,
        aircraft: &AircraftState,
        playhead: f64,
        action: &mut MapPanelAction,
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
            action,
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
        action: &mut MapPanelAction,
    ) {
        const AIRCRAFT_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
        const SELECTED_AIRCRAFT_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 190, 100);
        const TRACK_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 150, 40);
        const ICON_HIT_RADIUS: f32 = 14.0;
        const DOT_HIT_RADIUS: f32 = 6.0;
        const TRACE_HIT_RADIUS: f32 = 6.0;

        struct PlaneMarker {
            id: AircraftId,
            screen: egui::Pos2,
            heading: f64,
            stale: bool,
        }
        struct TraceSegment {
            id: AircraftId,
            from: egui::Pos2,
            to: egui::Pos2,
            start_time: f64,
            end_time: f64,
        }
        struct TraceDot {
            id: AircraftId,
            screen: egui::Pos2,
            time: f64,
            packet: Option<PacketReference>,
        }

        let size = rect.size();
        let mut markers = Vec::new();
        let mut trace_segments = Vec::new();
        let mut trace_dots = Vec::new();

        for (&id, aircraft) in &aircraft_state.aircraft {
            let mut previous: Option<(egui::Pos2, f64)> = None;
            for sample in &aircraft.position.samples {
                let projected = view
                    .project(
                        sample.value.longitude as f32,
                        sample.value.latitude as f32,
                        size.x,
                        size.y,
                    )
                    .map(|(x, y)| (rect.min + egui::vec2(x, y), sample.time));
                if let (Some((from, start_time)), Some((to, end_time))) = (previous, projected) {
                    trace_segments.push(TraceSegment {
                        id,
                        from,
                        to,
                        start_time,
                        end_time,
                    });
                }
                previous = projected;
            }

            if let (Some(first), Some(last)) = (
                aircraft.position.samples.first(),
                aircraft.position.samples.last(),
            ) {
                for (time, packet) in aircraft.changing_updates() {
                    if time < first.time || time > last.time {
                        continue;
                    }
                    let Some(position) = aircraft.position_at(time) else {
                        continue;
                    };
                    let Some((x, y)) = view.project(
                        position.longitude as f32,
                        position.latitude as f32,
                        size.x,
                        size.y,
                    ) else {
                        continue;
                    };
                    let screen = rect.min + egui::vec2(x, y);
                    if !rect.expand(24.0).contains(screen) {
                        continue;
                    }
                    trace_dots.push(TraceDot {
                        id,
                        screen,
                        time,
                        packet,
                    });
                }
            }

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
            let stale = aircraft
                .position_extrapolation_seconds(playhead)
                .is_some_and(|seconds| seconds > AIRCRAFT_STALE_EXTRAPOLATION_SECONDS);
            markers.push(PlaneMarker {
                id,
                screen,
                heading: screen_heading,
                stale,
            });
        }

        if response.hovered()
            && !response.dragged()
            && let Some(pointer) = response.hover_pos()
        {
            let hovered_icon = markers
                .iter()
                .any(|marker| marker.screen.distance(pointer) <= ICON_HIT_RADIUS);
            let hovered_dot = trace_dots
                .iter()
                .any(|dot| dot.screen.distance(pointer) <= DOT_HIT_RADIUS);
            let hovered_trace = trace_segments.iter().any(|segment| {
                closest_point_on_segment(pointer, segment.from, segment.to).0 <= TRACE_HIT_RADIUS
            });
            if hovered_icon || hovered_dot || hovered_trace {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        }

        if response.clicked()
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let nearest_icon = markers
                .iter()
                .filter_map(|marker| {
                    let distance = marker.screen.distance(pointer);
                    (distance <= ICON_HIT_RADIUS).then_some((distance, marker.id))
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((_, id)) = nearest_icon {
                self.selected_aircraft = Some(id);
            } else {
                let nearest_dot = trace_dots
                    .iter()
                    .filter_map(|dot| {
                        let distance = dot.screen.distance(pointer);
                        (distance <= DOT_HIT_RADIUS).then_some((distance, dot))
                    })
                    .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                if let Some((_, dot)) = nearest_dot {
                    self.selected_aircraft = Some(dot.id);
                    action.seek_time = Some(dot.time);
                    if let Some(packet) = dot.packet {
                        action.reveal_packet = Some(packet);
                    }
                } else {
                    let nearest_trace = trace_segments
                        .iter()
                        .filter_map(|segment| {
                            let (distance, fraction) =
                                closest_point_on_segment(pointer, segment.from, segment.to);
                            (distance <= TRACE_HIT_RADIUS).then_some((distance, segment, fraction))
                        })
                        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    if let Some((_, segment, fraction)) = nearest_trace {
                        self.selected_aircraft = Some(segment.id);
                        action.seek_time = Some(
                            segment.start_time
                                + (segment.end_time - segment.start_time) * f64::from(fraction),
                        );
                    } else {
                        self.selected_aircraft = None;
                    }
                }
            }
        }

        for segment in &trace_segments {
            let selected = self.selected_aircraft == Some(segment.id);
            let color = if selected {
                TRACK_COLOR
            } else {
                egui::Color32::from_rgba_unmultiplied(255, 150, 40, 130)
            };
            let width = if selected { 2.0 } else { 1.4 };
            painter.line_segment([segment.from, segment.to], egui::Stroke::new(width, color));
        }
        for dot in &trace_dots {
            painter.circle_filled(dot.screen, 2.2, TRACK_COLOR);
        }
        for marker in &markers {
            let is_selected = self.selected_aircraft == Some(marker.id);
            draw_plane_icon(
                painter,
                marker.screen,
                marker.heading,
                is_selected,
                marker.stale,
            );
        }
        for marker in &markers {
            let Some(aircraft) = aircraft_state.get(marker.id) else {
                continue;
            };
            let is_selected = self.selected_aircraft == Some(marker.id);
            let color = if is_selected {
                SELECTED_AIRCRAFT_COLOR
            } else {
                AIRCRAFT_COLOR
            };
            let label_pos = marker.screen + egui::vec2(20.0, 0.0);
            painter.text(
                label_pos + egui::vec2(0.0, -4.0),
                egui::Align2::LEFT_BOTTOM,
                aircraft.identifier(),
                egui::FontId::proportional(11.0),
                color,
            );
            let airborne = aircraft.on_ground_at(playhead) != Some(true);
            if airborne {
                let mut details = Vec::new();
                if let Some(altitude) = aircraft.altitude_at(playhead) {
                    details.push(format!("{:.0} ft", altitude.feet));
                }
                if let Some(rate) = aircraft.vertical_rate_at(playhead) {
                    details.push(format!("{rate:+.0} fpm"));
                }
                if !details.is_empty() {
                    painter.text(
                        label_pos + egui::vec2(0.0, 4.0),
                        egui::Align2::LEFT_TOP,
                        details.join("  "),
                        egui::FontId::proportional(10.0),
                        color,
                    );
                }
            }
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

fn draw_plane_icon(
    painter: &egui::Painter,
    center: egui::Pos2,
    heading_deg: f64,
    selected: bool,
    stale: bool,
) {
    let size = if selected { 12.0 } else { 10.0 };
    let color = aircraft_icon_color(stale);
    draw_plane_icon_sized(painter, center, heading_deg, size, color, selected);
}

fn draw_plane_icon_sized(
    painter: &egui::Painter,
    center: egui::Pos2,
    heading_deg: f64,
    size: f32,
    color: egui::Color32,
    selected: bool,
) {
    let parts: [&[(f32, f32)]; 5] = [
        // Fuselage
        &[
            (0.0, -1.0),
            (0.2, -0.12),
            (0.13, 0.86),
            (-0.13, 0.86),
            (-0.2, -0.12),
        ],
        // Left and right wings
        &[(-0.13, -0.2), (-0.98, 0.32), (-0.98, 0.52), (-0.13, 0.18)],
        &[(0.13, -0.2), (0.13, 0.18), (0.98, 0.52), (0.98, 0.32)],
        // Left and right tail surfaces
        &[(-0.11, 0.66), (-0.46, 0.96), (-0.46, 1.08), (-0.11, 0.88)],
        &[(0.11, 0.66), (0.11, 0.88), (0.46, 1.08), (0.46, 0.96)],
    ];
    for part in &parts {
        let points = part
            .iter()
            .map(|&(x, y)| rotate_plane_point(center, egui::vec2(x, y), heading_deg, size))
            .collect::<Vec<_>>();
        painter.add(egui::Shape::convex_polygon(
            points,
            color,
            egui::Stroke::NONE,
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

fn closest_point_on_segment(point: egui::Pos2, from: egui::Pos2, to: egui::Pos2) -> (f32, f32) {
    let segment_x = to.x - from.x;
    let segment_y = to.y - from.y;
    let length_sq = segment_x * segment_x + segment_y * segment_y;
    if length_sq <= f32::EPSILON {
        return (point.distance(from), 0.0);
    }
    let offset_x = point.x - from.x;
    let offset_y = point.y - from.y;
    let fraction = ((offset_x * segment_x + offset_y * segment_y) / length_sq).clamp(0.0, 1.0);
    let closest = egui::pos2(from.x + segment_x * fraction, from.y + segment_y * fraction);
    (point.distance(closest), fraction)
}

fn map_visible_area(map_size: egui::Vec2, left_inset: f32, right_inset: f32) -> egui::Rect {
    if map_size.x - right_inset > left_inset {
        egui::Rect::from_min_max(
            egui::pos2(left_inset, 0.0),
            egui::pos2(map_size.x - right_inset, map_size.y),
        )
    } else {
        egui::Rect::from_min_size(egui::Pos2::ZERO, map_size)
    }
}

fn aircraft_icon_needs_gray(
    aircraft: &Aircraft,
    playhead: f64,
    view: MapViewState,
    map_size: egui::Vec2,
    visible_rect: egui::Rect,
) -> bool {
    !aircraft_visible_on_map(aircraft, playhead, view, map_size, visible_rect)
        || aircraft
            .position_extrapolation_seconds(playhead)
            .is_some_and(|seconds| seconds > AIRCRAFT_STALE_EXTRAPOLATION_SECONDS)
}

fn aircraft_visible_on_map(
    aircraft: &Aircraft,
    playhead: f64,
    view: MapViewState,
    map_size: egui::Vec2,
    visible_rect: egui::Rect,
) -> bool {
    if !view.has_scale {
        return false;
    }
    let Some(position) = aircraft.position_at(playhead) else {
        return false;
    };
    let Some((x, y)) = view.project(
        position.longitude as f32,
        position.latitude as f32,
        map_size.x,
        map_size.y,
    ) else {
        return false;
    };
    visible_rect.contains(egui::pos2(x, y))
}

#[allow(clippy::too_many_arguments)]
fn aircraft_list_ui(
    ui: &mut egui::Ui,
    aircraft_state: &AircraftState,
    playhead: f64,
    map_view: MapViewState,
    map_size: egui::Vec2,
    visible_map_rect: egui::Rect,
    selected: &mut Option<AircraftId>,
) {
    let panel_rect = ui.max_rect().expand(f32::from(MAP_OVERLAY_PADDING));
    let _background = ui.interact(
        panel_rect,
        ui.scope_id().with("aircraft_list_background"),
        egui::Sense::click(),
    );
    let mut clicked_aircraft = false;

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.heading("Aircraft");
        ui.label(format!("({})", aircraft_state.len()));
    });
    ui.separator();
    if aircraft_state.is_empty() {
        ui.label("No aircraft.");
    } else {
        let mut entries: Vec<(String, AircraftId)> = aircraft_state
            .aircraft
            .iter()
            .map(|(&id, aircraft)| (aircraft.identifier(), id))
            .collect();
        entries.sort();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (identifier, id) in entries {
                    let is_selected = *selected == Some(id);
                    let desired_size =
                        egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
                    let (rect, response) =
                        ui.allocate_exact_size(desired_size, egui::Sense::click());
                    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
                    if response.clicked() {
                        *selected = Some(id);
                        clicked_aircraft = true;
                    }
                    if ui.is_rect_visible(rect) {
                        let visuals = if response.hovered() {
                            &ui.visuals().widgets.hovered
                        } else {
                            &ui.visuals().widgets.inactive
                        };
                        let (fill, stroke, text_color) = if is_selected {
                            (
                                ui.visuals().selection.bg_fill,
                                egui::Stroke::NONE,
                                ui.visuals().selection.stroke.color,
                            )
                        } else {
                            (
                                visuals.weak_bg_fill,
                                visuals.bg_stroke,
                                visuals.text_color(),
                            )
                        };
                        ui.painter().rect(
                            rect,
                            ui.visuals().widgets.inactive.corner_radius,
                            fill,
                            stroke,
                            egui::StrokeKind::Inside,
                        );
                        let icon_center = egui::pos2(rect.left() + 11.0, rect.center().y);
                        let needs_gray = aircraft_state.get(id).is_some_and(|aircraft| {
                            aircraft_icon_needs_gray(
                                aircraft,
                                playhead,
                                map_view,
                                map_size,
                                visible_map_rect,
                            )
                        });
                        let icon_color = aircraft_icon_color(needs_gray);
                        draw_plane_icon_sized(
                            ui.painter(),
                            icon_center,
                            0.0,
                            7.0,
                            icon_color,
                            false,
                        );
                        ui.painter().text(
                            egui::pos2(rect.left() + 22.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            identifier,
                            egui::FontId::proportional(14.0),
                            text_color,
                        );
                    }
                }
            });
    }

    let clicked_position = ui.input(|input| {
        if input.pointer.primary_clicked() {
            input.pointer.interact_pos()
        } else {
            None
        }
    });
    if !clicked_aircraft && clicked_position.is_some_and(|position| panel_rect.contains(position)) {
        *selected = None;
    }
}

struct DetailField {
    label: &'static str,
    value: String,
    packet: Option<PacketReference>,
}

fn aircraft_detail_ui(
    ui: &mut egui::Ui,
    aircraft: &Aircraft,
    playhead: f64,
    icon_color: egui::Color32,
    reveal: &mut Option<PacketReference>,
) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let (icon_rect, _) = ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::hover());
        draw_plane_icon_sized(
            ui.painter(),
            icon_rect.center(),
            0.0,
            12.0,
            icon_color,
            false,
        );
        ui.heading(aircraft.identifier());
    });
    ui.separator();

    let mut fields: Vec<DetailField> = Vec::new();
    let last_message = aircraft.last_message_at(playhead);
    let first_message = if last_message.is_none() {
        aircraft.first_message_at_or_after(playhead)
    } else {
        None
    };
    if let Some(message) = last_message {
        let elapsed = (playhead - message.time).max(0.0);
        fields.push(DetailField {
            label: "Time since last message",
            value: format_elapsed(elapsed),
            packet: Some(message.packet),
        });
    } else if let Some(message) = first_message {
        let wait = (message.time - playhead).max(0.0);
        fields.push(DetailField {
            label: "Time until first message",
            value: format_elapsed(wait),
            packet: Some(message.packet),
        });
    } else {
        fields.push(DetailField {
            label: "Time until first message",
            value: "no message at playhead".to_string(),
            packet: None,
        });
    }
    fields.push(DetailField {
        label: "ICAO",
        value: format!("{:06X}", aircraft.id),
        packet: last_message.or(first_message).map(|message| message.packet),
    });
    if let Some(entry) = &aircraft.emitter_category {
        fields.push(DetailField {
            label: "Emitter category",
            value: entry.value.clone(),
            packet: entry.packet,
        });
    }
    if let Some(entry) = &aircraft.transceiver_capabilities {
        let text = capabilities_text(&entry.value);
        if !text.is_empty() {
            fields.push(DetailField {
                label: "Transceiver",
                value: text,
                packet: entry.packet,
            });
        }
    }

    if let Some(sample) = aircraft.position.sample_at(playhead) {
        let position = aircraft.position_at(playhead).unwrap_or(sample.value);
        fields.push(DetailField {
            label: "Position",
            value: format!("{:.5}, {:.5}", position.latitude, position.longitude),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.altitude.sample_at(playhead) {
        let source = match sample.value.source {
            AltitudeSource::Barometric => "barometric",
            AltitudeSource::Gnss => "GNSS",
        };
        fields.push(DetailField {
            label: "Altitude",
            value: format!("{:.0} ft ({source})", sample.value.feet),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.ground_speed.sample_at(playhead) {
        fields.push(DetailField {
            label: "Ground speed",
            value: format!("{:.0} kt", sample.value),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.track.sample_at(playhead) {
        fields.push(DetailField {
            label: "Track",
            value: format!("{:.0}{}", sample.value, ui_glyphs::DEGREE),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.heading.sample_at(playhead) {
        fields.push(DetailField {
            label: "Heading",
            value: format!("{:.0}{}", sample.value, ui_glyphs::DEGREE),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.airspeed.sample_at(playhead) {
        fields.push(DetailField {
            label: "Airspeed",
            value: format!("{:.0} kt", sample.value),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.vertical_rate.sample_at(playhead) {
        fields.push(DetailField {
            label: "Vertical rate",
            value: format!("{:+.0} ft/min", sample.value),
            packet: sample.packet,
        });
    }
    if let Some(sample) = aircraft.on_ground.sample_at(playhead) {
        fields.push(DetailField {
            label: "On ground",
            value: if sample.value { "yes" } else { "no" }.to_string(),
            packet: sample.packet,
        });
    }

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            detail_table_ui(ui, &fields, reveal);
        });
}

fn detail_table_ui(
    ui: &mut egui::Ui,
    fields: &[DetailField],
    reveal: &mut Option<PacketReference>,
) {
    let table_width = ui.available_width().max(40.0);
    let label_width = (table_width * 0.4).clamp(70.0, 140.0);
    let border_color = ui.visuals().widgets.noninteractive.bg_stroke.color;
    let border = egui::Stroke::new(1.0, border_color);
    let old_spacing = ui.spacing().item_spacing;
    ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);
    let mut table_left = None;
    let mut table_right = None;
    let mut table_bottom = None;
    let value_color = ui.visuals().text_color();

    for field in fields {
        let row = egui::Frame::new()
            .inner_margin(egui::Margin::symmetric(4, 3))
            .show(ui, |ui| {
                ui.set_width((table_width - 8.0).max(0.0));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.allocate_ui_with_layout(
                        egui::vec2(label_width, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_min_width(label_width);
                            ui.set_max_width(label_width);
                            detail_cell_ui(
                                ui,
                                field.label,
                                egui::Color32::WHITE,
                                field.packet,
                                reveal,
                            );
                        },
                    );
                    let value_width = (table_width - 8.0 - label_width - 4.0).max(20.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(value_width, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_min_width(value_width);
                            ui.set_max_width(value_width);
                            detail_cell_ui(ui, &field.value, value_color, field.packet, reveal);
                        },
                    );
                });
            });
        let rect = row.response.rect;
        let painter = ui.painter();
        painter.hline(rect.x_range(), rect.top(), border);
        painter.vline(rect.left(), rect.y_range(), border);
        painter.vline(rect.right(), rect.y_range(), border);
        let separator_x = rect.left() + 4.0 + label_width + 2.0;
        painter.vline(separator_x, rect.y_range(), border);
        table_left = Some(rect.left());
        table_right = Some(rect.right());
        table_bottom = Some(rect.bottom());
    }
    if let (Some(left), Some(right), Some(bottom)) = (table_left, table_right, table_bottom) {
        ui.painter().hline(left..=right, bottom, border);
    }
    ui.spacing_mut().item_spacing = old_spacing;
}

fn detail_cell_ui(
    ui: &mut egui::Ui,
    text: &str,
    color: egui::Color32,
    packet: Option<PacketReference>,
    reveal: &mut Option<PacketReference>,
) {
    let label = egui::Label::new(egui::RichText::new(text).color(color)).wrap();
    let Some(packet) = packet else {
        ui.add(label);
        return;
    };
    let response = ui.add(label.sense(egui::Sense::click()));
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if response
        .on_hover_text("Select the associated ADS-B message")
        .clicked()
    {
        *reveal = Some(packet);
    }
}

fn capabilities_text(capabilities: &AdsbCapabilities) -> String {
    let mut parts = Vec::new();
    if let Some(code) = capabilities.ca {
        let mut text = format!("CA {code}");
        if let Some(description) = &capabilities.ca_description {
            text.push(' ');
            text.push_str(description);
        }
        parts.push(text);
    }
    if let Some(code) = capabilities.cf {
        let mut text = format!("CF {code}");
        if let Some(description) = &capabilities.cf_description {
            text.push(' ');
            text.push_str(description);
        }
        parts.push(text);
    }
    if let Some(version) = capabilities.adsb_version {
        parts.push(format!("ADS-B version {version}"));
    }
    if let Some(status) = &capabilities.operational_status {
        parts.push(format!(
            "Op status subtype {} class {} mode {} NACp {} GVA {} SIL {} NIC-A {} NIC-B {} HRD {} SIL-S {}",
            status.subtype,
            status.capability_class,
            status.operational_mode,
            status.nac_p,
            status.gva,
            status.sil,
            yes_no(status.nic_supplement_a),
            yes_no(status.nic_supplement_b),
            yes_no(status.hrd),
            yes_no(status.sil_supplement),
        ));
    }
    parts.join("; ")
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn format_elapsed(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    if seconds < 1.0 {
        format!("{:.0} ms", seconds * 1000.0)
    } else if seconds < 60.0 {
        format!("{seconds:.2} s")
    } else {
        let total = seconds.floor() as u64;
        format!("{}m {:02}s", total / 60, total % 60)
    }
}

fn map_overlay_panel(
    ctx: &egui::Context,
    id: egui::Id,
    panel_rect: egui::Rect,
    side: OverlaySide,
    width: &mut f32,
    min_width: f32,
    max_width: f32,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let max_width = max_width.min(panel_rect.width().max(min_width));
    let panel_width = width.clamp(min_width, max_width);
    *width = panel_width;
    let padding = f32::from(MAP_OVERLAY_PADDING);
    let content_width = (panel_width - 2.0 * padding).max(0.0);
    let content_height = (panel_rect.height() - 2.0 * padding).max(0.0);
    let position = match side {
        OverlaySide::Left => egui::pos2(panel_rect.left(), panel_rect.top()),
        OverlaySide::Right => egui::pos2(panel_rect.right() - panel_width, panel_rect.top()),
    };
    let panel_screen_rect =
        egui::Rect::from_min_size(position, egui::vec2(panel_width, panel_rect.height()));
    let frame = egui::Frame::new()
        .fill(egui::Color32::from_rgba_unmultiplied(28, 28, 28, 238))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_gray(70)))
        .inner_margin(egui::Margin::same(MAP_OVERLAY_PADDING));
    egui::Area::new(id)
        .order(egui::Order::Foreground)
        .fixed_pos(position)
        .default_size(egui::vec2(panel_width, panel_rect.height()))
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_min_size(egui::vec2(content_width, content_height));
                ui.set_max_size(egui::vec2(content_width, content_height));
                add_contents(ui);
            });
            let handle_x = match side {
                OverlaySide::Left => panel_screen_rect.right() - MAP_RESIZE_HANDLE_WIDTH,
                OverlaySide::Right => panel_screen_rect.left(),
            };
            let handle_rect = egui::Rect::from_min_max(
                egui::pos2(handle_x, panel_screen_rect.top()),
                egui::pos2(
                    handle_x + MAP_RESIZE_HANDLE_WIDTH,
                    panel_screen_rect.bottom(),
                ),
            );
            let response = ui.interact(handle_rect, id.with("resize"), egui::Sense::drag());
            let active = response.hovered() || response.dragged();
            if active {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                ui.painter().vline(
                    handle_rect.center().x,
                    handle_rect.y_range(),
                    egui::Stroke::new(2.0, egui::Color32::from_gray(140)),
                );
            }
            if response.dragged() {
                let delta = response.drag_delta().x
                    * match side {
                        OverlaySide::Left => 1.0,
                        OverlaySide::Right => -1.0,
                    };
                *width = (*width + delta).clamp(min_width, max_width);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn maybe_pan_to_selected(
    previous: Option<AircraftId>,
    current: Option<AircraftId>,
    aircraft_state: &AircraftState,
    playhead: f64,
    map_state: &mut MapState,
    panel_rect: egui::Rect,
    left_inset: f32,
    right_inset: f32,
) {
    if previous == current {
        return;
    }
    let Some(id) = current else {
        return;
    };
    let Some(aircraft) = aircraft_state.get(id) else {
        return;
    };
    let Some(position) = aircraft.position_at(playhead) else {
        return;
    };
    let left = panel_rect.left() + left_inset;
    let right = panel_rect.right() - right_inset;
    let safe_rect = if right > left {
        egui::Rect::from_min_max(
            egui::pos2(left, panel_rect.top()),
            egui::pos2(right, panel_rect.bottom()),
        )
    } else {
        panel_rect
    };
    let visible = map_state.view.has_scale
        && map_state
            .view
            .project(
                position.longitude as f32,
                position.latitude as f32,
                panel_rect.width(),
                panel_rect.height(),
            )
            .is_some_and(|(x, y)| safe_rect.contains(panel_rect.min + egui::vec2(x, y)));
    if !visible {
        map_state
            .view
            .center_on(position.longitude, position.latitude);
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
