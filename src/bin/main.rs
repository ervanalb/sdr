#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use sdr::band_info::BandsInfo;
use sdr::channel_plan::ChannelPlanCatalog;
use sdr::clip_convert::{
    ClipEditKind, ConvertOutputFormat, ConvertPrefill, ConvertRequest, plan_conversion,
};
use sdr::core::{
    AppMode, Core, CoreCommand, CoreHandle, CoreJob, DocumentEditIntent, HardwareEditIntent,
    HardwareStreamPatch, PendingLoopAction, PlaybackAction, PlaybackState, drain_commands,
};
use sdr::document::{ClipData, ClipId};
use sdr::document_graphics::DocumentGraphics;
use sdr::hardware::{
    Hardware, HardwareDeviceState, HardwareRxStreamState, IqSampleFormat, effective_full_scale,
};
use sdr::map::{MapMemoryStatus, MapPanel, MapPanelAction};
use sdr::preferences::PreferencesStore;
use sdr::processor_graphics::ProcessorGraphics;
use sdr::receive_meter::{METER_DB_CEILING, METER_DB_FLOOR};
use sdr::spectrogram_config::SpectrogramMemoryDelta;
use sdr::state::StateStore;
use sdr::ui_glyphs;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;

use sdr::ui::canvas::{ClipboardAction, ConvertGhost};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConvertDatatype {
    I8,
    I16,
    F32,
}

impl ConvertDatatype {
    fn label(self) -> &'static str {
        match self {
            ConvertDatatype::I8 => "Complex i8",
            ConvertDatatype::I16 => "Complex i16",
            ConvertDatatype::F32 => "Complex f32",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            ConvertDatatype::I8 => "i8",
            ConvertDatatype::I16 => "i16",
            ConvertDatatype::F32 => "f32",
        }
    }

    fn output_format(self, full_scale: f64) -> ConvertOutputFormat {
        match self {
            ConvertDatatype::I8 => ConvertOutputFormat::I8,
            ConvertDatatype::I16 => ConvertOutputFormat::I16 {
                full_scale: full_scale as f32,
            },
            ConvertDatatype::F32 => ConvertOutputFormat::F32,
        }
    }
}

struct ConvertDialogState {
    clip_id: ClipId,
    time_start: f64,
    time_end: f64,
    frequency_low: f64,
    frequency_high: f64,
    delta_t: f64,
    stft_size: usize,
    datatype: ConvertDatatype,
    full_scale: f64,
    keep_original: bool,
    /// Detached source clip (for example a clipboard region) instead of the
    /// live document clip named by `clip_id`.
    source_clip: Option<ClipData>,
    error: Option<String>,
}

/// Request to open a conversion dialog, optionally for a clipboard region.
struct ConvertDialogOpen {
    prefill: ConvertPrefill,
    delta_t: f64,
    source_clip: Option<ClipData>,
}

struct ClipEditDialogState {
    clip_id: ClipId,
    kind: ClipEditKind,
    time_start: f64,
    time_end: f64,
    frequency_low: f64,
    frequency_high: f64,
    stft_size: usize,
    error: Option<String>,
}

fn main() -> eframe::Result<()> {
    env_logger::init();

    let mut wgpu_setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.device_descriptor = std::sync::Arc::new(|adapter| {
        // Use the adapter's limits so the waterfall can use large
        // storage buffers (FFT sizes can exceed the maximum 2D
        // texture dimensions).
        wgpu::DeviceDescriptor {
            label: Some("sdr wgpu device"),
            required_limits: adapter.limits(),
            ..Default::default()
        }
    });

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_title("SDR"),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    let result = eframe::run_native(
        "sdr-gui",
        native_options,
        Box::new(|cc| Ok(Box::new(SdrApp::new(cc)))),
    );

    result
}

const SIDEBAR_TOGGLE_SIZE: f32 = 30.0;

/// Floating button that opens or closes a side panel from its edge over the
/// canvas.
fn sidebar_toggle_button(
    ctx: &egui::Context,
    id: &str,
    icon: &str,
    hover_text: &str,
    pos: egui::Pos2,
    fill: egui::Color32,
    icon_color: egui::Color32,
) -> bool {
    egui::Area::new(egui::Id::unique(id))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.add_sized(
                [SIDEBAR_TOGGLE_SIZE, SIDEBAR_TOGGLE_SIZE],
                egui::Button::new(egui::RichText::new(icon).size(16.0).color(icon_color))
                    .fill(fill)
                    .corner_radius(0),
            )
            .on_hover_text(hover_text)
            .clicked()
        })
        .inner
}

struct SdrApp {
    /// The single-owner core. The GUI thread owns it and drains MCP commands
    /// once per logic pass, including while the window is hidden.
    core: Core,
    command_receiver: Option<Receiver<CoreJob>>,
    /// Core document ID the GUI state was last reset for. A change means an
    /// MCP (or menu) command replaced the document.
    seen_document_id: u64,
    document_graphics: DocumentGraphics,
    processor_graphics: ProcessorGraphics,
    bands_info: BandsInfo,
    /// System-wide channel presets used by the canvas context menu. Reloaded at
    /// startup; it is never part of a document.
    channels: ChannelPlanCatalog,
    loop_confirmation_pending: Option<PendingLoopAction>,
    preferences_window_open: bool,
    /// Whether the left (hardware) and right (processor) side panels are open.
    left_sidebar_open: bool,
    right_sidebar_open: bool,
    /// GPU scene for the pop-out map panel; open/view/download state lives in `core.map`.
    map_panel: MapPanel,
    /// UI-only alert state: the map toggle is orange after an aircraft with a
    /// valid position first appears while the map is closed.
    map_aircraft_alert: bool,
    /// Whether an aircraft with a valid position was present last frame.
    map_aircraft_present: bool,
    /// Open per-clip spectrogram settings windows keyed by clip id. This is
    /// GUI-only state; it is never part of the document.
    clip_settings_windows: BTreeMap<ClipId, ClipSettingsWindowState>,
    /// Open per-clip conversion dialogs keyed by clip id.
    convert_dialogs: BTreeMap<ClipId, ConvertDialogState>,
    /// Open per-clip Zero/Noise dialogs keyed by clip id and edit kind.
    clip_edit_dialogs: BTreeMap<(ClipId, ClipEditKind), ClipEditDialogState>,
    /// Core selection revision last applied to `document_graphics.selected`.
    seen_selection_revision: u64,
    document_switch_error: Option<String>,
    /// Elapsed seconds from the most recent core tick, used for per-frame UI
    /// animation timing. Updated in [`eframe::App::logic`] so it also stays
    /// current while the window is hidden.
    last_tick_dt: f64,
}

#[derive(Default)]
struct ClipSettingsWindowState {
    error: Option<String>,
}

/// Draw a horizontal VU meter for one receive stream from its filtered peak
/// level in dBFS.
fn receive_meter_ui(ui: &mut egui::Ui, reading: Option<sdr::receive_meter::MeterReading>) {
    let peak = reading
        .map(|reading| reading.peak_db)
        .unwrap_or(METER_DB_FLOOR);

    ui.label(egui::RichText::new("Receive peak power").strong());
    let width = ui.available_width().max(40.0);
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 18.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);

    let db_to_x = |db: f32| -> f32 {
        let clamped = db.clamp(METER_DB_FLOOR, METER_DB_CEILING);
        let t = (clamped - METER_DB_FLOOR) / (METER_DB_CEILING - METER_DB_FLOOR);
        rect.left() + t * rect.width()
    };

    // Colored scale zones behind the reading.
    for (start, end, color) in [
        (METER_DB_FLOOR, -18.0, egui::Color32::from_rgb(45, 110, 200)),
        (-18.0, -6.0, egui::Color32::from_rgb(40, 140, 60)),
        (-6.0, METER_DB_CEILING, egui::Color32::from_rgb(190, 55, 45)),
    ] {
        let x0 = db_to_x(start);
        let x1 = db_to_x(end);
        if x1 > x0 {
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(x0, rect.top() + 1.0),
                    egui::pos2(x1, rect.bottom() - 1.0),
                ),
                0.0,
                color.gamma_multiply(0.35),
            );
        }
    }

    if reading.is_some() {
        let peak_x = db_to_x(peak);
        if peak_x > rect.left() + 1.0 {
            let bar_color = if peak > -6.0 {
                egui::Color32::from_rgb(230, 70, 60)
            } else if peak > -18.0 {
                egui::Color32::from_rgb(80, 200, 100)
            } else {
                egui::Color32::from_rgb(70, 140, 230)
            };
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(rect.left() + 1.0, rect.top() + 1.0),
                    egui::pos2(peak_x, rect.bottom() - 1.0),
                ),
                1.0,
                bar_color,
            );
        }
        painter.vline(
            peak_x,
            rect.top()..=rect.bottom(),
            egui::Stroke::new(2.0, egui::Color32::WHITE),
        );
    }
    painter.rect_stroke(
        rect,
        2.0,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );

    ui.label(egui::RichText::new(format!("Peak: {peak:.1} dBFS")).strong());
    response.on_hover_ui(|ui| {
        ui.label("Filtered receive peak power (P99.9 estimate):");
        ui.label(format!("{peak:.1} dBFS"));
    });
}

impl SdrApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        sdr::document_graphics::static_init(cc);
        let wgpu_render_state = cc.wgpu_render_state.as_ref().unwrap();

        // Load bands info from JSON file included at compile time
        const BANDS_JSON: &str = include_str!("../../bands.json");
        let bands_info: BandsInfo = serde_json::from_str(BANDS_JSON).unwrap();

        // Preferences are system-level; the core loads them and applies the
        // targets to clips created from now on.
        let core = Core::new(
            AppMode::Gui,
            Some(Box::new(Hardware::new())),
            Some(sdr::analysis::Analysis::new(
                wgpu_render_state.device.clone(),
                wgpu_render_state.queue.clone(),
            )),
            PreferencesStore::system(),
            StateStore::system(),
        );

        // `sdr-gui --mcp stdio` serves MCP on the same live session. The
        // server thread only submits commands; the core stays on this thread.
        let mcp_stdio = std::env::args()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|args| args[0] == "--mcp" && args[1] == "stdio");
        let command_receiver = if mcp_stdio {
            let (sender, receiver) = std::sync::mpsc::channel();
            let handle = CoreHandle::new(sender);
            let closed = Arc::new(AtomicBool::new(false));
            std::thread::Builder::new()
                .name("sdr-mcp-stdio".to_string())
                .spawn(move || sdr::mcp::serve_stdio(handle, closed))
                .expect("could not start MCP server");
            Some(receiver)
        } else {
            None
        };

        let seen_document_id = core.document_id;
        Self {
            core,
            command_receiver,
            seen_document_id,
            document_graphics: DocumentGraphics::new(),
            processor_graphics: ProcessorGraphics::new(),
            loop_confirmation_pending: None,
            bands_info,
            channels: ChannelPlanCatalog::system(),
            preferences_window_open: false,
            left_sidebar_open: true,
            right_sidebar_open: true,
            map_panel: MapPanel::new(),
            map_aircraft_alert: false,
            map_aircraft_present: false,
            clip_settings_windows: BTreeMap::new(),
            convert_dialogs: BTreeMap::new(),
            clip_edit_dialogs: BTreeMap::new(),
            seen_selection_revision: 0,
            document_switch_error: None,
            last_tick_dt: 0.0,
        }
    }

    /// Reset every GUI-owned piece of per-document state. Called whenever the
    /// document is replaced (File menu, loop confirmation, or MCP), so stale
    /// selections, ids, drags, and confirmations cannot act on the new
    /// document. The canvas also discards its drag state when it sees the new
    /// document ID.
    fn reset_document_ui(&mut self) {
        self.seen_document_id = self.core.document_id;
        self.core.selected_clips.clear();
        self.seen_selection_revision = self.core.selection_revision;
        self.map_aircraft_alert = false;
        self.map_aircraft_present = false;
        reset_gui_document_state(
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &mut self.loop_confirmation_pending,
            &mut self.clip_settings_windows,
            &mut self.convert_dialogs,
            &mut self.clip_edit_dialogs,
            &mut self.document_switch_error,
        );
    }

    /// Reset the per-document GUI state when the core replaced its document.
    /// Returns whether a reset happened. The document-ID comparison lives here
    /// so the decision can be tested without constructing the full app.
    fn sync_document_replacement(&mut self) -> bool {
        let reset = sync_document_replacement(
            self.core.document_id,
            &mut self.seen_document_id,
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &mut self.loop_confirmation_pending,
            &mut self.clip_settings_windows,
            &mut self.convert_dialogs,
            &mut self.clip_edit_dialogs,
            &mut self.document_switch_error,
        );
        if reset {
            self.map_aircraft_alert = false;
            self.map_aircraft_present = false;
        }
        reset
    }

    /// Update the UI-only orange alert on the map toggle when an aircraft with
    /// a valid lat/lon first appears while the map panel is closed.
    fn update_map_aircraft_alert(&mut self) {
        let playhead = self.core.playhead;
        let has_position = self
            .core
            .document
            .aircraft
            .aircraft
            .values()
            .any(|aircraft| {
                aircraft.position_at(playhead).is_some_and(|position| {
                    position.latitude.is_finite()
                        && position.longitude.is_finite()
                        && (-90.0..=90.0).contains(&position.latitude)
                        && (-180.0..=180.0).contains(&position.longitude)
                })
            });
        if self.core.map.open || !has_position {
            self.map_aircraft_alert = false;
        } else if !self.map_aircraft_present {
            self.map_aircraft_alert = true;
        }
        self.map_aircraft_present = has_position;
    }

    /// Drain commands queued by the MCP server for this live session, then run
    /// the document-replacement branch. This is exactly what a GUI frame does before
    /// drawing; `SdrApp::ui` calls it, and tests drive it on a constructed app
    /// because building an eframe/wgpu frame needs a window and display.
    fn pump_document_commands(&mut self) -> bool {
        if let Some(receiver) = &self.command_receiver {
            drain_commands(receiver, &mut self.core);
        }
        let reset = self.sync_document_replacement();
        if reset && self.core.selection_revision == self.seen_selection_revision {
            self.core.selected_clips.clear();
        }
        if self.core.selection_revision != self.seen_selection_revision {
            let clips = &self.core.document.document.clips;
            self.document_graphics.selected = self
                .core
                .selected_clips
                .iter()
                .copied()
                .filter(|clip_id| clips.contains_key(clip_id))
                .collect();
            self.seen_selection_revision = self.core.selection_revision;
        }
        reset
    }

    /// Drive the synchronous core: drain MCP commands, then run one tick.
    ///
    /// Called from [`eframe::App::logic`], which eframe invokes before every
    /// UI pass and also while the window is hidden (minimized or occluded).
    /// The tick refreshes the core's frame snapshot and hardware mirrors;
    /// capture, coordination, processor/spectrogram engines, expiry, and
    /// metering run on the background runtime independently of this hook.
    fn drive_core(&mut self) {
        self.pump_document_commands();
        self.last_tick_dt = self.core.tick();
        self.map_panel.sync_closed(&mut self.core.map);
    }

    fn open_preferences_window(&mut self) {
        self.preferences_window_open = true;
    }

    fn preferences_window(&mut self, ctx: &egui::Context) {
        if !self.preferences_window_open {
            return;
        }

        // Read the live preferences each frame so an external update (for
        // example from MCP) is reflected instead of being overwritten by a
        // stale widget copy.
        let current = self.core.preferences.clone();
        let defaults = sdr::preferences::Preferences::default();
        let mut target_bin_width_hz = current.spectrogram.target_bin_width_hz;
        let mut averaging_count = current.spectrogram.averaging_count;
        let mut latency_seconds = current.processing_batch_target_ms * 1e-3;
        let mut continuous_recording_seconds =
            current.effective_continuous_recording_duration_seconds();
        let mut spectrogram_changed = false;
        let mut latency_changed = false;
        let mut continuous_recording_changed = false;
        let mut open = self.preferences_window_open;
        let map_state = &mut self.core.map;
        egui::Window::new("Preferences")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.heading("Default spectrogram");
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Target bin width:");
                    spectrogram_changed |= ui
                        .add(sdr::ui::frequency_drag_value(
                            &mut target_bin_width_hz,
                            f64::MIN_POSITIVE..=f64::MAX,
                            Some(2),
                        ))
                        .changed();
                    if (target_bin_width_hz - defaults.spectrogram.target_bin_width_hz).abs()
                        > f64::EPSILON
                        && ui
                            .small_button("Reset")
                            .on_hover_text("Reset to default")
                            .clicked()
                    {
                        target_bin_width_hz = defaults.spectrogram.target_bin_width_hz;
                        spectrogram_changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Averaging window:");
                    let mut chosen = averaging_count;
                    egui::ComboBox::from_id_salt("preferences_averaging_count")
                        .selected_text(format_averaging_option(chosen))
                        .show_ui(ui, |ui| {
                            for count in sdr::spectrogram_config::averaging_count_options([chosen])
                            {
                                ui.selectable_value(
                                    &mut chosen,
                                    count,
                                    format_averaging_option(count),
                                );
                            }
                        });
                    if chosen != averaging_count {
                        averaging_count = chosen;
                        spectrogram_changed = true;
                    }
                    if averaging_count != defaults.spectrogram.averaging_count
                        && ui
                            .small_button("Reset")
                            .on_hover_text("Reset to default")
                            .clicked()
                    {
                        averaging_count = defaults.spectrogram.averaging_count;
                        spectrogram_changed = true;
                    }
                });

                ui.separator();
                ui.heading("Latency");
                ui.label(
                    "Approximate IQ span per batch for the independent processor and \
                     spectrogram streams. Batch boundaries quantize to each stream's FFT; \
                     larger targets reduce submission and readback overhead at the cost of \
                     latency and per-batch GPU memory. Signal quality is unchanged.",
                );
                ui.horizontal(|ui| {
                    let response = ui.add(sdr::ui::duration_drag_value(
                        &mut latency_seconds,
                        sdr::preferences::MIN_PROCESSING_BATCH_TARGET_MS * 1e-3
                            ..=sdr::preferences::MAX_PROCESSING_BATCH_TARGET_MS * 1e-3,
                        Some(2),
                    ));
                    latency_changed |= response.changed();
                    let default_latency_seconds = defaults.processing_batch_target_ms * 1e-3;
                    if (latency_seconds - default_latency_seconds).abs() > 1e-12
                        && ui
                            .small_button("Reset")
                            .on_hover_text("Reset to default")
                            .clicked()
                    {
                        latency_seconds = default_latency_seconds;
                        latency_changed = true;
                    }
                });

                ui.separator();
                ui.heading("Continuous recording");
                ui.label(
                    "Retained time window for continuous mode. Clip data older than this \
                     is expired while continuous recording or playback is active.",
                );
                ui.horizontal(|ui| {
                    let response = ui.add(sdr::ui::duration_drag_value(
                        &mut continuous_recording_seconds,
                        sdr::preferences::MIN_CONTINUOUS_RECORDING_DURATION_SECONDS
                            ..=sdr::preferences::MAX_CONTINUOUS_RECORDING_DURATION_SECONDS,
                        Some(3),
                    ));
                    continuous_recording_changed |= response.changed();
                    let default_seconds =
                        sdr::preferences::DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS;
                    if (continuous_recording_seconds - default_seconds).abs() > 1e-12
                        && ui
                            .small_button("Reset")
                            .on_hover_text("Reset to default")
                            .clicked()
                    {
                        continuous_recording_seconds = default_seconds;
                        continuous_recording_changed = true;
                    }
                });

                ui.separator();
                ui.heading("Map data");
                ui.label(
                    "Natural Earth 1:10m map data loaded on demand by the map panel: \
                     Admin 0, Admin 1, populated places, lakes, rivers, and roads.",
                );
                map_state.download_ui(ui);
            });
        self.preferences_window_open = open;

        if !spectrogram_changed && !latency_changed && !continuous_recording_changed {
            return;
        }
        let mut updated = current;
        if spectrogram_changed {
            updated.spectrogram.target_bin_width_hz = target_bin_width_hz;
            updated.spectrogram.averaging_count = averaging_count;
        }
        if latency_changed {
            updated.processing_batch_target_ms = (latency_seconds * 1e6).round() / 1e3;
        }
        if continuous_recording_changed {
            updated.continuous_recording_duration_seconds =
                (continuous_recording_seconds * 1e3).round() / 1e3;
        }
        if let Err(error) = self.core.set_preferences(updated) {
            log::warn!("failed to apply preferences: {error:?}");
        }
    }

    /// Tile and retained-row delta of a candidate averaging change for one
    /// clip.
    fn clip_memory_delta(
        &self,
        clip_id: ClipId,
        candidate_averaging_count: Option<usize>,
    ) -> SpectrogramMemoryDelta {
        let Some(clip) = self.core.document.document.clips.get(&clip_id) else {
            return SpectrogramMemoryDelta::default();
        };
        let current_fft = clip.descriptor.fft_size;
        let current_averaging = clip.descriptor.averaging_count;
        let (allocated_segments, retained_rows) = self
            .document_graphics
            .clips
            .get(&clip_id)
            .map_or((0, 0), |graphics| {
                (graphics.allocated_segments(), graphics.retained_rows())
            });
        sdr::spectrogram_config::memory_delta(
            current_fft,
            current_averaging,
            current_fft,
            candidate_averaging_count.unwrap_or(current_averaging),
            clip.descriptor.sample_rate,
            allocated_segments,
            retained_rows,
        )
    }

    /// Bin width (`sample_rate / fft_size`) for one clip and candidate FFT
    /// size. `None` when the clip has no usable rate.
    fn clip_bin_width_range(&self, clip_id: ClipId, fft_size: usize) -> Option<(f64, f64)> {
        if fft_size == 0 {
            return None;
        }
        let sample_rate = self
            .core
            .document
            .document
            .clips
            .get(&clip_id)?
            .descriptor
            .sample_rate;
        let width = sample_rate / fft_size as f64;
        (sample_rate.is_finite() && sample_rate > 0.0).then_some((width, width))
    }

    /// Row duration (`count * (fft_size / 2) / sample_rate`) for one clip and
    /// candidate averaging count.
    fn clip_row_duration_range(
        &self,
        clip_id: ClipId,
        averaging_count: usize,
    ) -> Option<(f64, f64)> {
        if averaging_count == 0 {
            return None;
        }
        let descriptor = &self.core.document.document.clips.get(&clip_id)?.descriptor;
        let sample_rate = descriptor.sample_rate;
        let duration = averaging_count as f64 * (descriptor.fft_size / 2) as f64 / sample_rate;
        (sample_rate.is_finite() && sample_rate > 0.0).then_some((duration, duration))
    }

    /// Compact overall document clip, undo-stack, and spectrogram memory for
    /// the persistent bottom status bar.
    fn document_memory_status_ui(&self, ui: &mut egui::Ui) {
        let memory = self.document_graphics.document_memory_usage().0;
        let clip_count = self.core.document.document.clips.len();
        let clip_bytes = self.core.document_clip_bytes();
        let undo_bytes = self.core.history_memory_bytes();
        ui.horizontal(|ui| {
            ui.label(format!(
                "Clips: {clip_count} ({})",
                format_megabytes(clip_bytes),
            ));
            ui.separator();
            ui.label(format!("Undo stack: {}", format_megabytes(undo_bytes)));
            ui.separator();
            ui.label(format!(
                "Spectrogram GPU memory: {}",
                format_megabytes(memory.total_bytes()),
            ));
            if let Some(map_memory) = self.core.map.memory_status() {
                ui.separator();
                match map_memory {
                    MapMemoryStatus::NotLoaded => {
                        ui.label("Map memory: 0.0 MB");
                    }
                    MapMemoryStatus::Loading => {
                        ui.label("Map memory: loading...");
                    }
                    MapMemoryStatus::Loaded(bytes) => {
                        ui.label(format!("Map memory: {}", format_megabytes(bytes)));
                    }
                }
            }

            // A settings rebuild runs incrementally across frames; report the
            // aggregate so a multi-clip change shows one progress figure.
            let summary = self.document_graphics.rebuild_summary();
            if summary.is_active() {
                ui.separator();
                let noun = if summary.clips == 1 { "clip" } else { "clips" };
                ui.label(format!(
                    "Rebuilding spectrogram: {} {noun}, {}% ({} of {} chunks)",
                    summary.clips,
                    summary.percent(),
                    summary.processed,
                    summary.total,
                ));
            }
        });
        if let Some(error) = &self.document_graphics.last_error {
            ui.colored_label(
                ui.visuals().error_fg_color,
                format!("Spectrogram error: {error}"),
            );
        }
    }

    /// Per-clip spectrogram settings editor for one open window. Changes
    /// apply immediately to that clip; a device-limit violation leaves it at
    /// its previous settings.
    fn clip_settings_ui(
        &mut self,
        ui: &mut egui::Ui,
        clip_id: ClipId,
        max_storage_buffer_binding_size: u64,
        error: &mut Option<String>,
    ) {
        let Some(clip) = self.core.document.document.clips.get(&clip_id) else {
            return;
        };
        let current_fft = clip.descriptor.fft_size;
        let current_averaging = clip.descriptor.averaging_count;
        let memory = self.document_graphics.clip_memory_usage(clip_id);
        ui.label(format!(
            "Memory usage: {} VRAM",
            format_megabytes(memory.total_bytes())
        ));

        let document_id = self.core.document_id;
        let mut requested_fft = None;
        let mut requested_averaging = None;

        ui.horizontal(|ui| {
            ui.label("FFT size (bins):");
            let mut chosen = current_fft;
            let width = self.clip_bin_width_range(clip_id, current_fft);
            let selected_text = format!("{current_fft} bins / {}", format_frequency_range(width));
            egui::ComboBox::from_id_salt(("clip_settings_fft_size", document_id, clip_id))
                .selected_text(selected_text)
                .show_ui(ui, |ui| {
                    for size in
                        sdr::spectrogram_config::fft_size_options(max_storage_buffer_binding_size)
                    {
                        let width = self.clip_bin_width_range(clip_id, size);
                        let label = format!("{size} bins / {}", format_frequency_range(width));
                        let response = ui.selectable_value(&mut chosen, size, label);
                        if response.clicked() {
                            requested_fft = Some(size);
                        }
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.label("Averaging count:");
            let mut chosen = current_averaging.max(1);
            let duration = self.clip_row_duration_range(clip_id, current_averaging);
            let selected_text = format!(
                "{current_averaging} frames / {}",
                format_duration_range(duration)
            );
            egui::ComboBox::from_id_salt(("clip_settings_averaging_count", document_id, clip_id))
                .selected_text(selected_text)
                .show_ui(ui, |ui| {
                    for count in
                        sdr::spectrogram_config::averaging_count_options([current_averaging])
                    {
                        let delta = self.clip_memory_delta(clip_id, Some(count));
                        let duration = self.clip_row_duration_range(clip_id, count);
                        let label = format_option_label(
                            &format!("{count} frames"),
                            &format_duration_range(duration),
                            delta,
                        );
                        let response = ui.selectable_value(&mut chosen, count, label);
                        if response.clicked() {
                            requested_averaging = Some(count);
                        }
                    }
                });
        });

        let reset_to_default = ui.button("Reset to default").clicked();

        if reset_to_default || requested_fft.is_some() || requested_averaging.is_some() {
            let selection = BTreeSet::from([clip_id]);
            let (_applied_any, edit_error) = apply_clip_settings_edits(
                &mut self.core,
                &selection,
                reset_to_default,
                requested_fft,
                requested_averaging,
                max_storage_buffer_binding_size,
            );
            *error = edit_error;
        }

        if let Some(message) = error.as_deref() {
            ui.colored_label(ui.visuals().error_fg_color, message);
        }
    }

    /// Show one floating spectrogram settings window per open clip. Windows
    /// are independent of canvas selection and close when their clip is gone.
    fn clip_settings_windows(&mut self, ctx: &egui::Context, max_storage_buffer_binding_size: u64) {
        let clip_ids: Vec<ClipId> = self.clip_settings_windows.keys().copied().collect();
        let center = ctx.content_rect().center();
        let document_id = self.core.document_id;
        for (index, clip_id) in clip_ids.into_iter().enumerate() {
            let Some(clip_name) = self
                .core
                .document
                .document
                .clips
                .get(&clip_id)
                .map(|clip| clip.descriptor.name.clone())
            else {
                self.clip_settings_windows.remove(&clip_id);
                continue;
            };
            let mut open = true;
            let mut error = self
                .clip_settings_windows
                .get(&clip_id)
                .and_then(|state| state.error.clone());
            let offset = 20.0 * index as f32;
            egui::Window::new(format!("Spectrogram settings: {clip_name}"))
                .id(egui::Id::unique((
                    "clip_settings_window",
                    document_id,
                    clip_id,
                )))
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .default_pos(center - egui::vec2(180.0, 140.0) + egui::vec2(offset, offset))
                .show(ctx, |ui| {
                    self.clip_settings_ui(ui, clip_id, max_storage_buffer_binding_size, &mut error);
                });
            if open {
                if let Some(state) = self.clip_settings_windows.get_mut(&clip_id) {
                    state.error = error;
                }
            } else {
                self.clip_settings_windows.remove(&clip_id);
            }
        }
    }

    fn store_region_bounds(
        &mut self,
        clip_id: ClipId,
        time_start: f64,
        time_end: f64,
        frequency_low: f64,
        frequency_high: f64,
    ) {
        if time_start.is_finite()
            && time_end.is_finite()
            && frequency_low.is_finite()
            && frequency_high.is_finite()
        {
            self.core.set_clip_region(ConvertPrefill {
                clip_id,
                time_start: Some(time_start),
                time_end: Some(time_end),
                frequency_low: Some(frequency_low),
                frequency_high: Some(frequency_high),
            });
        }
    }

    fn open_convert_dialog(&mut self, request: ConvertDialogOpen) {
        let ConvertDialogOpen {
            prefill,
            delta_t,
            source_clip,
        } = request;
        let clip = source_clip
            .clone()
            .or_else(|| self.core.resolve_clip(prefill.clip_id));
        let Some(clip) = clip else {
            return;
        };
        let (clip_time_start, clip_time_end, clip_freq_min, clip_freq_max) =
            clip_data_time_frequency_bounds(&clip);
        let stft_size = clip.descriptor.fft_size.max(4);
        let time_start = prefill.time_start.unwrap_or(clip_time_start);
        let time_end = prefill.time_end.unwrap_or(clip_time_end);
        let frequency_low = prefill.frequency_low.unwrap_or(clip_freq_min);
        let frequency_high = prefill.frequency_high.unwrap_or(clip_freq_max);
        let delta_t = if delta_t.is_finite() { delta_t } else { 0.0 };
        if source_clip.is_none() {
            self.store_region_bounds(
                prefill.clip_id,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
            );
        }
        self.convert_dialogs.insert(
            prefill.clip_id,
            ConvertDialogState {
                clip_id: prefill.clip_id,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                delta_t,
                stft_size,
                datatype: ConvertDatatype::F32,
                full_scale: 32768.0,
                keep_original: true,
                source_clip,
                error: None,
            },
        );
    }

    fn open_clip_edit_dialog(&mut self, kind: ClipEditKind, prefill: ConvertPrefill) {
        let Some(clip) = self.core.document.document.clips.get(&prefill.clip_id) else {
            return;
        };
        let (clip_time_start, clip_time_end, clip_freq_min, clip_freq_max) =
            clip_time_frequency_bounds(clip);
        let stft_size = clip.descriptor.fft_size.max(4);
        let time_start = prefill.time_start.unwrap_or(clip_time_start);
        let time_end = prefill.time_end.unwrap_or(clip_time_end);
        let frequency_low = prefill.frequency_low.unwrap_or(clip_freq_min);
        let frequency_high = prefill.frequency_high.unwrap_or(clip_freq_max);
        self.store_region_bounds(
            prefill.clip_id,
            time_start,
            time_end,
            frequency_low,
            frequency_high,
        );
        self.clip_edit_dialogs.insert(
            (prefill.clip_id, kind),
            ClipEditDialogState {
                clip_id: prefill.clip_id,
                kind,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                stft_size,
                error: None,
            },
        );
    }

    /// Show one floating conversion dialog per open clip. Dialogs are
    /// independent of canvas selection and close when their clip is gone.
    fn convert_dialog_windows(
        &mut self,
        ctx: &egui::Context,
        max_storage_buffer_binding_size: u64,
    ) {
        let clip_ids: Vec<ClipId> = self.convert_dialogs.keys().copied().collect();
        let center = ctx.content_rect().center();
        let document_id = self.core.document_id;
        for (index, clip_id) in clip_ids.into_iter().enumerate() {
            let Some(mut dialog) = self.convert_dialogs.remove(&clip_id) else {
                continue;
            };
            let Some(clip) = dialog
                .source_clip
                .clone()
                .or_else(|| self.core.resolve_clip(dialog.clip_id))
            else {
                continue;
            };
            let clip_name = clip.descriptor.name.clone();
            let sample_rate = clip.descriptor.sample_rate;
            let original_bytes = clip.storage_bytes();
            let (clip_time_start, clip_time_end, clip_freq_min, clip_freq_max) =
                clip_data_time_frequency_bounds(&clip);
            let mut open = true;
            let mut submit = false;
            let mut cancel = false;
            let offset = 20.0 * index as f32;
            let original_bounds = (
                dialog.time_start,
                dialog.time_end,
                dialog.frequency_low,
                dialog.frequency_high,
            );
            egui::Window::new(format!("Convert clip: {clip_name}"))
                .id(egui::Id::unique((
                    "convert_dialog_window",
                    document_id,
                    dialog.clip_id,
                )))
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .default_pos(center - egui::vec2(190.0, 170.0) + egui::vec2(offset, offset))
                .show(ctx, |ui| {
                    ui.label("Time range:");
                    ui.horizontal(|ui| {
                        ui.label("Start");
                        ui.add(sdr::ui::defaulting_time_drag_value(
                            &mut dialog.time_start,
                            -1.0e9..=1.0e9,
                            None,
                            clip_time_start,
                        ));
                        ui.label("End");
                        ui.add(sdr::ui::defaulting_time_drag_value(
                            &mut dialog.time_end,
                            -1.0e9..=1.0e9,
                            None,
                            clip_time_end,
                        ));
                    });
                    ui.label("Frequency range:");
                    ui.horizontal(|ui| {
                        ui.label("Low");
                        ui.add(sdr::ui::defaulting_frequency_drag_value(
                            &mut dialog.frequency_low,
                            0.0..=1.0e12,
                            None,
                            clip_freq_min,
                        ));
                        ui.label("High");
                        ui.add(sdr::ui::defaulting_frequency_drag_value(
                            &mut dialog.frequency_high,
                            0.0..=1.0e12,
                            None,
                            clip_freq_max,
                        ));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Delta-T:");
                        ui.add(sdr::ui::duration_delta_drag_value(&mut dialog.delta_t))
                            .on_hover_text(
                                "Time offset applied to the new clip's placement; positive \
                                 shifts it later.",
                            );
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("STFT size:");
                        let mut options = sdr::spectrogram_config::fft_size_options(
                            max_storage_buffer_binding_size,
                        );
                        if !options.contains(&dialog.stft_size) {
                            options.push(dialog.stft_size);
                            options.sort_unstable();
                        }
                        egui::ComboBox::from_id_salt((
                            "convert_stft_size",
                            document_id,
                            dialog.clip_id,
                        ))
                        .selected_text(convert_stft_option_label(sample_rate, dialog.stft_size))
                        .show_ui(ui, |ui| {
                            for size in options {
                                ui.selectable_value(
                                    &mut dialog.stft_size,
                                    size,
                                    convert_stft_option_label(sample_rate, size),
                                );
                            }
                        });
                    });
                    let request = sdr::clip_convert::ConvertRequest {
                        time_start: Some(dialog.time_start),
                        time_end: Some(dialog.time_end),
                        frequency_low: Some(dialog.frequency_low),
                        frequency_high: Some(dialog.frequency_high),
                        fft_size: dialog.stft_size,
                        output_format: dialog.datatype.output_format(dialog.full_scale),
                        delta_t: dialog.delta_t,
                    };
                    let plan = plan_conversion(&clip, &request).ok();
                    let full_scale = dialog.full_scale;
                    ui.horizontal(|ui| {
                        ui.label("Datatype:");
                        let selected_format = dialog.datatype.output_format(full_scale);
                        let selected_bytes = plan.map(|plan| plan.output_bytes(selected_format));
                        egui::ComboBox::from_id_salt((
                            "convert_datatype",
                            document_id,
                            dialog.clip_id,
                        ))
                        .selected_text(dialog.datatype.label())
                        .show_ui(ui, |ui| {
                            for datatype in [
                                ConvertDatatype::I8,
                                ConvertDatatype::I16,
                                ConvertDatatype::F32,
                            ] {
                                let label = match (plan, selected_bytes) {
                                    (Some(plan), Some(selected_bytes)) => {
                                        let bytes =
                                            plan.output_bytes(datatype.output_format(full_scale));
                                        format_convert_datatype_option(
                                            datatype.label(),
                                            bytes as i64 - selected_bytes as i64,
                                        )
                                    }
                                    _ => datatype.label().to_string(),
                                };
                                ui.selectable_value(&mut dialog.datatype, datatype, label);
                            }
                        });
                    });
                    let new_clip_bytes = plan.map(|plan| {
                        let format = dialog.datatype.output_format(dialog.full_scale);
                        plan.output_bytes(format)
                    });
                    if dialog.datatype == ConvertDatatype::I16 {
                        ui.horizontal(|ui| {
                            ui.label("Full scale:");
                            ui.add(
                                egui::DragValue::new(&mut dialog.full_scale)
                                    .speed(1.0)
                                    .range(1.0..=1.0e9),
                            );
                        })
                        .response
                        .on_hover_text(
                            "Normalization full scale for i16 samples (32768 for 16-bit, \
                             2048 for 12-bit, 512 for 10-bit).",
                        );
                    }
                    match new_clip_bytes {
                        Some(bytes) => {
                            ui.label(format!("New clip size: {}", format_megabytes(bytes)))
                        }
                        None => ui.label("New clip size: n/a"),
                    };
                    let clip_is_recording =
                        self.core.document.active_clips.contains(&dialog.clip_id);
                    if clip_is_recording {
                        dialog.keep_original = true;
                    }
                    ui.add_enabled(
                        !clip_is_recording,
                        egui::Checkbox::new(
                            &mut dialog.keep_original,
                            format!(
                                "Retain original clip ({})",
                                format_megabytes(original_bytes)
                            ),
                        ),
                    )
                    .on_disabled_hover_text("A recording clip must be retained.");
                    if let Some(error) = &dialog.error {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Convert").clicked() {
                            submit = true;
                        }
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                    });
                });
            if dialog.source_clip.is_none()
                && original_bounds
                    != (
                        dialog.time_start,
                        dialog.time_end,
                        dialog.frequency_low,
                        dialog.frequency_high,
                    )
            {
                self.store_region_bounds(
                    dialog.clip_id,
                    dialog.time_start,
                    dialog.time_end,
                    dialog.frequency_low,
                    dialog.frequency_high,
                );
            }
            if !open || cancel {
                continue;
            }
            if !submit {
                self.convert_dialogs.insert(clip_id, dialog);
                continue;
            }
            if !dialog.full_scale.is_finite() || dialog.full_scale <= 0.0 {
                dialog.error = Some("Full scale must be a finite positive number.".to_string());
                self.convert_dialogs.insert(clip_id, dialog);
                continue;
            }
            if !dialog.delta_t.is_finite() {
                dialog.error = Some("Delta-T must be a finite number.".to_string());
                self.convert_dialogs.insert(clip_id, dialog);
                continue;
            }
            let output_format = dialog.datatype.output_format(dialog.full_scale);
            let command = CoreCommand::DocumentConvertClip {
                clip_id: dialog.clip_id,
                time_start: Some(dialog.time_start),
                time_end: Some(dialog.time_end),
                frequency_low: Some(dialog.frequency_low),
                frequency_high: Some(dialog.frequency_high),
                stft_size: Some(dialog.stft_size),
                output_format: Some(output_format),
                full_scale: match dialog.datatype {
                    ConvertDatatype::I16 => Some(dialog.full_scale),
                    _ => None,
                },
                keep_original: dialog.keep_original,
                delta_t: Some(dialog.delta_t),
                source_clip: dialog.source_clip.clone(),
            };
            match self.core.execute(command) {
                Ok(value) => {
                    if let Some(new_id) = value.get("clip_id").and_then(|id| id.as_u64()) {
                        let new_id = new_id as ClipId;
                        self.document_graphics.selected.clear();
                        self.document_graphics.selected.insert(new_id);
                        self.document_graphics.bring_to_top(new_id);
                    }
                }
                Err(error) => {
                    dialog.error = Some(format!("Conversion failed: {error:?}"));
                    self.convert_dialogs.insert(clip_id, dialog);
                }
            }
        }
    }

    /// Show floating Zero and Noise dialogs. They share the conversion
    /// dialog's region and STFT controls but edit the clip's data in place
    /// and close when their clip is gone.
    fn clip_edit_dialog_windows(
        &mut self,
        ctx: &egui::Context,
        max_storage_buffer_binding_size: u64,
    ) {
        let keys: Vec<(ClipId, ClipEditKind)> = self.clip_edit_dialogs.keys().copied().collect();
        let center = ctx.content_rect().center();
        let document_id = self.core.document_id;
        for (index, key) in keys.into_iter().enumerate() {
            let Some(mut dialog) = self.clip_edit_dialogs.remove(&key) else {
                continue;
            };
            let Some(clip) = self
                .core
                .document
                .document
                .clips
                .get(&dialog.clip_id)
                .cloned()
            else {
                continue;
            };
            let clip_name = clip.descriptor.name.clone();
            let sample_rate = clip.descriptor.sample_rate;
            let (clip_time_start, clip_time_end, clip_freq_min, clip_freq_max) =
                clip_time_frequency_bounds(&clip);
            let mut open = true;
            let mut submit = false;
            let mut cancel = false;
            let offset = 20.0 * index as f32;
            let original_bounds = (
                dialog.time_start,
                dialog.time_end,
                dialog.frequency_low,
                dialog.frequency_high,
            );
            let action_label = match dialog.kind {
                ClipEditKind::Zero => "Zero",
                ClipEditKind::Noise => "Noise",
            };
            let description = match dialog.kind {
                ClipEditKind::Zero => {
                    "Replace the selected time/frequency region in this clip with zeros."
                }
                ClipEditKind::Noise => {
                    "Replace the selected time/frequency region in this clip with white noise."
                }
            };
            let window_id = match dialog.kind {
                ClipEditKind::Zero => "zero_clip_dialog_window",
                ClipEditKind::Noise => "noise_clip_dialog_window",
            };
            let stft_combo_id = match dialog.kind {
                ClipEditKind::Zero => "zero_clip_stft_size",
                ClipEditKind::Noise => "noise_clip_stft_size",
            };
            egui::Window::new(format!("{action_label} clip region: {clip_name}"))
                .id(egui::Id::unique((window_id, document_id, dialog.clip_id)))
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .default_pos(center - egui::vec2(190.0, 150.0) + egui::vec2(offset, offset))
                .show(ctx, |ui| {
                    ui.label(description);
                    ui.add_space(4.0);
                    ui.label("Time range:");
                    ui.horizontal(|ui| {
                        ui.label("Start");
                        ui.add(sdr::ui::defaulting_time_drag_value(
                            &mut dialog.time_start,
                            -1.0e9..=1.0e9,
                            None,
                            clip_time_start,
                        ));
                        ui.label("End");
                        ui.add(sdr::ui::defaulting_time_drag_value(
                            &mut dialog.time_end,
                            -1.0e9..=1.0e9,
                            None,
                            clip_time_end,
                        ));
                    });
                    ui.label("Frequency range:");
                    ui.horizontal(|ui| {
                        ui.label("Low");
                        ui.add(sdr::ui::defaulting_frequency_drag_value(
                            &mut dialog.frequency_low,
                            0.0..=1.0e12,
                            None,
                            clip_freq_min,
                        ));
                        ui.label("High");
                        ui.add(sdr::ui::defaulting_frequency_drag_value(
                            &mut dialog.frequency_high,
                            0.0..=1.0e12,
                            None,
                            clip_freq_max,
                        ));
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("STFT size:");
                        let mut options = sdr::spectrogram_config::fft_size_options(
                            max_storage_buffer_binding_size,
                        );
                        if !options.contains(&dialog.stft_size) {
                            options.push(dialog.stft_size);
                            options.sort_unstable();
                        }
                        egui::ComboBox::from_id_salt((stft_combo_id, document_id, dialog.clip_id))
                            .selected_text(convert_stft_option_label(sample_rate, dialog.stft_size))
                            .show_ui(ui, |ui| {
                                for size in options {
                                    ui.selectable_value(
                                        &mut dialog.stft_size,
                                        size,
                                        convert_stft_option_label(sample_rate, size),
                                    );
                                }
                            });
                    });
                    ui.label("Edits the clip in place; its format and duration stay unchanged.");
                    if let Some(error) = &dialog.error {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button(action_label).clicked() {
                            submit = true;
                        }
                        if ui.button("Cancel").clicked() {
                            cancel = true;
                        }
                    });
                });
            if original_bounds
                != (
                    dialog.time_start,
                    dialog.time_end,
                    dialog.frequency_low,
                    dialog.frequency_high,
                )
            {
                self.store_region_bounds(
                    dialog.clip_id,
                    dialog.time_start,
                    dialog.time_end,
                    dialog.frequency_low,
                    dialog.frequency_high,
                );
            }
            if !open || cancel {
                continue;
            }
            if !submit {
                self.clip_edit_dialogs.insert(key, dialog);
                continue;
            }
            let command = CoreCommand::DocumentEditClipRegion {
                clip_id: dialog.clip_id,
                kind: dialog.kind,
                time_start: Some(dialog.time_start),
                time_end: Some(dialog.time_end),
                frequency_low: Some(dialog.frequency_low),
                frequency_high: Some(dialog.frequency_high),
                stft_size: Some(dialog.stft_size),
                seed: None,
            };
            if let Err(error) = self.core.execute(command) {
                dialog.error = Some(format!("{action_label} failed: {error:?}"));
                self.clip_edit_dialogs.insert(key, dialog);
            }
        }
    }
}

/// Apply the clip-settings editor's requested mutations and record at most
/// one undo entry when at least one clip actually changed.
///
/// All three actions (Reset to default and the two explicit edits) share this
/// path so an edit cannot change the document without invalidating derived
/// work or notifying engines. Returns whether anything changed and the last
/// error to display.
fn apply_clip_settings_edits(
    core: &mut Core,
    selection: &BTreeSet<ClipId>,
    reset_to_default: bool,
    requested_fft: Option<usize>,
    requested_averaging: Option<usize>,
    max_storage_buffer_binding_size: u64,
) -> (bool, Option<String>) {
    use sdr::spectrogram_config::{resolve_for_device, validate_spectrogram_settings};
    let mut changed_any = false;
    let mut error = None;
    {
        let mut state = core.shared.lock();
        let targets = state.spectrogram_targets;
        let mut updates = Vec::new();
        let mut failed = None;
        for clip_id in selection {
            let Some(clip) = state.document.clips.get(clip_id) else {
                continue;
            };
            let current_fft = clip.descriptor.fft_size;
            let current_averaging = clip.descriptor.averaging_count;
            let mut fft_size = current_fft;
            let mut averaging = current_averaging;
            if reset_to_default {
                match resolve_for_device(
                    &targets,
                    clip.descriptor.sample_rate,
                    max_storage_buffer_binding_size,
                ) {
                    Ok((f, a)) => {
                        fft_size = f;
                        averaging = a;
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            if let Some(requested) = requested_fft {
                let result = validate_spectrogram_settings(
                    requested,
                    averaging,
                    max_storage_buffer_binding_size,
                )
                .map(|()| (requested, averaging));
                match result {
                    Ok((f, a)) => {
                        fft_size = f;
                        averaging = a;
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            if let Some(requested) = requested_averaging {
                let result = validate_spectrogram_settings(
                    fft_size,
                    requested,
                    max_storage_buffer_binding_size,
                )
                .map(|()| (fft_size, requested));
                match result {
                    Ok((f, a)) => {
                        fft_size = f;
                        averaging = a;
                    }
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            updates.push((*clip_id, fft_size, averaging));
        }
        if let Some(e) = failed {
            error = Some(e.to_string());
        } else {
            for (clip_id, fft_size, averaging) in updates {
                let Some(clip) = state.document.clips.get(&clip_id) else {
                    continue;
                };
                if clip.descriptor.fft_size == fft_size
                    && clip.descriptor.averaging_count == averaging
                {
                    continue;
                }
                let mut descriptor = clip.descriptor.clone();
                descriptor.fft_size = fft_size;
                descriptor.averaging_count = averaging;
                let before = state.document.clone();
                if state.update_clip_descriptor(clip_id, descriptor) == Some(true) {
                    state.history.record_before(before);
                    changed_any = true;
                }
            }
        }
    }
    if changed_any {
        core.commit_document_change();
    }
    (changed_any, error)
}

/// Apply widget-requested document edits through Core.
fn apply_document_edits(core: &mut Core, edits: Vec<DocumentEditIntent>) {
    for edit in edits {
        let _ = core.apply_document_edit(edit);
    }
}

/// Apply widget-requested hardware edits through Core, logging rejected edits.
fn apply_hardware_edits(core: &mut Core, edits: Vec<HardwareEditIntent>) {
    for edit in edits {
        if let Err(error) = core.apply_hardware_edit(edit) {
            log::warn!("hardware edit rejected: {error:?}");
        }
    }
}

/// `Edit` menu entries. Text-field focus decides whether Undo/Redo/Cut/Copy/
/// Paste acts on text or on the document's clips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditMenuAction {
    Undo,
    Redo,
    ClearUndoStack,
    Cut,
    Copy,
    Paste,
}

/// Find the persisted selection region of a selected clip, if any.
fn selected_clip_region(core: &Core, selected: &BTreeSet<ClipId>) -> Option<ConvertPrefill> {
    selected.iter().find_map(|clip_id| {
        let region = core.clip_regions.get(clip_id)?;
        core.document
            .document
            .clips
            .contains_key(&region.clip_id)
            .then_some(*region)
    })
}

/// Time offset that places the converted region's snapped start at the
/// playhead for a specific source clip snapshot.
fn clip_region_delta_to_playhead(playhead: f64, clip: &ClipData, region: ConvertPrefill) -> f64 {
    let (clip_time_start, clip_time_end, clip_freq_min, clip_freq_max) =
        clip_data_time_frequency_bounds(clip);
    let time_start = region.time_start.unwrap_or(clip_time_start);
    let time_end = region.time_end.unwrap_or(clip_time_end);
    let frequency_low = region.frequency_low.unwrap_or(clip_freq_min);
    let frequency_high = region.frequency_high.unwrap_or(clip_freq_max);
    let request = ConvertRequest {
        time_start: Some(time_start),
        time_end: Some(time_end),
        frequency_low: Some(frequency_low),
        frequency_high: Some(frequency_high),
        fft_size: clip.descriptor.fft_size.max(4),
        output_format: ConvertOutputFormat::F32,
        delta_t: 0.0,
    };
    let natural_start = plan_conversion(clip, &request)
        .map(|plan| plan.output_time_range().0)
        .unwrap_or(time_start);
    let delta_t = playhead - natural_start;
    if delta_t.is_finite() { delta_t } else { 0.0 }
}

/// Put a selection region on the clipboard by reference without mutating the
/// document.
fn store_region_clipboard(core: &mut Core, region: ConvertPrefill, ctx: &egui::Context) -> bool {
    let Some(clip) = core.resolve_clip(region.clip_id) else {
        return false;
    };
    core.clipboard.copy_region(region, clip);
    if let Some(text) = core.clipboard.text() {
        ctx.copy_text(text.to_string());
    }
    true
}

/// Copy a selection region by reference and remove its source clip.
fn cut_region_to_clipboard(
    core: &mut Core,
    document_graphics: &mut DocumentGraphics,
    region: ConvertPrefill,
    ctx: &egui::Context,
) -> bool {
    if core.document.active_clips.contains(&region.clip_id) {
        log::warn!("cannot cut a region from a clip that is still recording");
        return false;
    }
    if !store_region_clipboard(core, region, ctx) {
        return false;
    }
    let mut selection = BTreeSet::from([region.clip_id]);
    let changed = core.delete_selected_clips(&mut selection);
    core.clear_clip_region(region.clip_id);
    document_graphics.selected.remove(&region.clip_id);
    changed
}

/// Build the convert-dialog request that pastes a clipboard region at the
/// playhead.
fn clipboard_region_paste_request(
    core: &Core,
    document_graphics: &DocumentGraphics,
) -> Option<ConvertDialogOpen> {
    if let Some(region) = core.clipboard.region() {
        let delta_t = clip_region_delta_to_playhead(core.playhead, &region.clip, region.prefill);
        return Some(ConvertDialogOpen {
            prefill: region.prefill,
            delta_t,
            source_clip: Some(region.clip.clone()),
        });
    }
    let region = selected_clip_region(core, &document_graphics.selected)?;
    let clip = core.resolve_clip(region.clip_id)?;
    let delta_t = clip_region_delta_to_playhead(core.playhead, &clip, region);
    Some(ConvertDialogOpen {
        prefill: region,
        delta_t,
        source_clip: None,
    })
}

/// Apply a clip clipboard action to the current document and selection.
/// Returns whether the document changed and, when paste needs the convert
/// dialog, the dialog request to open. With a clip selection region, copy and
/// cut put the region on the clipboard by reference; paste opens the convert
/// dialog for the clipboard region (or the selected region when none is on the
/// clipboard). Copy also writes the clipboard's text form to the system
/// clipboard for pasting into text fields.
fn apply_clipboard_action(
    core: &mut Core,
    document_graphics: &mut DocumentGraphics,
    ctx: &egui::Context,
    action: ClipboardAction,
    copy_region: Option<ConvertPrefill>,
) -> (bool, Option<ConvertDialogOpen>) {
    if action == ClipboardAction::Copy
        && let Some(region) = copy_region
    {
        store_region_clipboard(core, region, ctx);
        return (false, None);
    }
    if action == ClipboardAction::Paste {
        if let Some(request) = clipboard_region_paste_request(core, document_graphics) {
            return (false, Some(request));
        }
    }
    if let Some(region) = selected_clip_region(core, &document_graphics.selected) {
        match action {
            ClipboardAction::Copy => {
                store_region_clipboard(core, region, ctx);
                return (false, None);
            }
            ClipboardAction::Cut => {
                return (
                    cut_region_to_clipboard(core, document_graphics, region, ctx),
                    None,
                );
            }
            ClipboardAction::Paste => {
                if let Some(request) = clipboard_region_paste_request(core, document_graphics) {
                    return (false, Some(request));
                }
            }
        }
    }
    match action {
        ClipboardAction::Copy => {
            let copied = core.copy_selected_clips(&document_graphics.selected);
            if !copied.is_empty()
                && let Some(text) = core.clipboard.text()
            {
                ctx.copy_text(text.to_string());
            }
            (false, None)
        }
        ClipboardAction::Cut => {
            let changed = core.cut_selection(&mut document_graphics.selected);
            if changed && let Some(text) = core.clipboard.text() {
                ctx.copy_text(text.to_string());
            }
            (changed, None)
        }
        ClipboardAction::Paste => {
            let pasted = core.paste_at(core.playhead);
            if pasted.is_empty() {
                (false, None)
            } else {
                document_graphics.selected = pasted.iter().copied().collect();
                for clip_id in pasted {
                    document_graphics.bring_to_top(clip_id);
                }
                (true, None)
            }
        }
    }
}

/// Document-space ghost bounds for every open conversion dialog.
fn convert_dialog_ghosts(
    core: &Core,
    dialogs: &BTreeMap<ClipId, ConvertDialogState>,
) -> Vec<ConvertGhost> {
    dialogs
        .values()
        .filter_map(|dialog| {
            let clip = dialog
                .source_clip
                .clone()
                .or_else(|| core.resolve_clip(dialog.clip_id))?;
            let request = ConvertRequest {
                time_start: Some(dialog.time_start),
                time_end: Some(dialog.time_end),
                frequency_low: Some(dialog.frequency_low),
                frequency_high: Some(dialog.frequency_high),
                fft_size: dialog.stft_size,
                output_format: dialog.datatype.output_format(dialog.full_scale),
                delta_t: dialog.delta_t,
            };
            let plan = plan_conversion(&clip, &request).ok()?;
            let (time_start, time_end) = plan.output_time_range();
            Some(ConvertGhost {
                time_start,
                time_end,
                frequency_low: plan.actual_low_frequency,
                frequency_high: plan.actual_high_frequency,
            })
        })
        .collect()
}

/// Drop selection/hover entries and processor selection that name objects no
/// longer present after an undo or redo snapshot swap.
fn prune_document_ui_state(
    core: &Core,
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
) {
    let clips = &core.document.document.clips;
    document_graphics
        .selected
        .retain(|clip_id| clips.contains_key(clip_id));
    document_graphics
        .hovered
        .retain(|clip_id| clips.contains_key(clip_id));
    document_graphics
        .draw_order
        .retain(|clip_id| clips.contains_key(clip_id));
    processor_graphics.clear_selection();
}

/// Read text from the system clipboard for Edit > Paste while a text field has
/// focus. Keyboard paste is handled by egui-winit directly.
fn system_clipboard_text() -> Option<String> {
    arboard::Clipboard::new().ok()?.get_text().ok()
}

/// Handle document-level keyboard shortcuts for undo/redo and clip
/// copy/cut/paste. Text fields keep their own editing shortcuts: when a text
/// edit has focus this function does nothing, so egui delivers clipboard events
/// and undo keys to the field.
fn handle_document_shortcuts(
    core: &mut Core,
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
    ctx: &egui::Context,
    text_focus: bool,
) -> Option<ConvertDialogOpen> {
    if text_focus {
        return None;
    }

    let mut undo = false;
    let mut redo = false;
    let mut copy = false;
    let mut cut = false;
    let mut pasted_texts = Vec::new();
    ctx.input_mut(|input| {
        if input.consume_key(
            egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            egui::Key::Z,
        ) || input.consume_key(egui::Modifiers::COMMAND, egui::Key::Y)
        {
            redo = true;
        } else if input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z) {
            undo = true;
        }
        if undo || redo {
            return;
        }
        input.events.retain(|event| match event {
            egui::Event::Copy => {
                copy = true;
                false
            }
            egui::Event::Cut => {
                cut = true;
                false
            }
            egui::Event::Paste(text) => {
                pasted_texts.push(text.clone());
                false
            }
            _ => true,
        });
    });

    if redo {
        if matches!(core.redo_document(), Ok(true)) {
            prune_document_ui_state(core, document_graphics, processor_graphics);
        }
        return None;
    }
    if undo {
        if matches!(core.undo_document(), Ok(true)) {
            prune_document_ui_state(core, document_graphics, processor_graphics);
        }
        return None;
    }

    let mut pending_convert = None;
    if copy {
        let selected_processor_region = processor_graphics.selected_region(&core.document.document);
        let (_, pending) = apply_clipboard_action(
            core,
            document_graphics,
            ctx,
            ClipboardAction::Copy,
            selected_processor_region,
        );
        pending_convert = pending_convert.or(pending);
    }
    if cut {
        let (_, pending) =
            apply_clipboard_action(core, document_graphics, ctx, ClipboardAction::Cut, None);
        pending_convert = pending_convert.or(pending);
    }
    for text in pasted_texts {
        if core.clipboard.matches_text(&text)
            || selected_clip_region(core, &document_graphics.selected).is_some()
        {
            let (_, pending) =
                apply_clipboard_action(core, document_graphics, ctx, ClipboardAction::Paste, None);
            pending_convert = pending_convert.or(pending);
        } else if !core.clipboard.is_empty() {
            // The system clipboard now holds unrelated text; the clip payload
            // is stale and must not be pasted over it.
            core.clipboard.clear();
        }
    }
    pending_convert
}

/// Apply an Edit-menu action aimed at a focused text field by injecting the
/// event egui's TextEdit handles, after restoring focus to that field because
/// clicking the menu may have moved it.
fn apply_text_edit_menu_action(
    ctx: &egui::Context,
    focused_id: Option<egui::Id>,
    action: EditMenuAction,
) {
    let event = match action {
        EditMenuAction::Undo => egui::Event::Key {
            key: egui::Key::Z,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        },
        EditMenuAction::Redo => egui::Event::Key {
            key: egui::Key::Z,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
        },
        EditMenuAction::Cut => egui::Event::Cut,
        EditMenuAction::Copy => egui::Event::Copy,
        EditMenuAction::Paste => {
            let Some(text) = system_clipboard_text() else {
                return;
            };
            egui::Event::Paste(text)
        }
        EditMenuAction::ClearUndoStack => return,
    };
    if let Some(id) = focused_id {
        ctx.memory_mut(|memory| memory.request_focus(id));
    }
    ctx.input_mut(|input| input.events.push(event));
}

/// Clear the clip clipboard when a text widget copied text onto the system
/// clipboard during this frame. Our own clip copy writes the clipboard's text
/// form, which matches and keeps the clip payload valid.
fn reconcile_clipboard_output(ctx: &egui::Context, core: &mut Core) {
    if core.clipboard.is_empty() {
        return;
    }
    let own_text = core.clipboard.text().map(str::to_owned);
    let copied_texts = ctx.output(|output| {
        output
            .commands
            .iter()
            .filter_map(|command| match command {
                egui::OutputCommand::CopyText(text) => Some(text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    });
    if copied_texts
        .iter()
        .any(|text| Some(text.as_str()) != own_text.as_deref())
    {
        core.clipboard.clear();
    }
}

/// Option text for the preferences averaging window: frame count and the
/// resulting retained-row data rate.
fn format_averaging_option(frames: usize) -> String {
    format!(
        "{frames} frames / {:.2} MB/s per MSPS",
        sdr::spectrogram_config::retained_row_mb_per_s_per_msps(frames)
    )
}

/// Decimal megabytes (1 MB = 1,000,000 bytes), matching the units used by the
/// spectrogram memory targets.
fn format_megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

fn format_signed_megabytes(delta: i64) -> String {
    format!("{:+.1} MB", delta as f64 / 1e6)
}

/// Format a candidate's bin-width (Hz) range across the selection. A single
/// value prints once; differing values print a range; missing or invalid
/// values print `varies`.
fn format_frequency_range(range: Option<(f64, f64)>) -> String {
    let Some((min, max)) = range else {
        return "varies".to_string();
    };
    if !min.is_finite() || !max.is_finite() || min < 0.0 || max < 0.0 {
        return "varies".to_string();
    }
    if approximately_equal(min, max) {
        sdr::format::format_freq_compact((min + max) / 2.0)
    } else {
        format!(
            "{}–{}",
            sdr::format::format_freq_compact(min),
            sdr::format::format_freq_compact(max)
        )
    }
}

/// Format a candidate's row-duration (seconds) range across the selection.
fn format_duration_range(range: Option<(f64, f64)>) -> String {
    let Some((min, max)) = range else {
        return "varies".to_string();
    };
    if !min.is_finite() || !max.is_finite() || min < 0.0 || max < 0.0 {
        return "varies".to_string();
    }
    if approximately_equal(min, max) {
        format_duration_compact(min)
    } else {
        format!(
            "{}–{}",
            format_duration_compact(min),
            format_duration_compact(max)
        )
    }
}

fn format_duration_compact(seconds: f64) -> String {
    if seconds >= 1.0 {
        format!("{} s", trim_decimal_zeros(&format!("{seconds:.3}")))
    } else {
        format!(
            "{} ms",
            trim_decimal_zeros(&format!("{:.3}", seconds * 1e3))
        )
    }
}

fn trim_decimal_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

fn approximately_equal(a: f64, b: f64) -> bool {
    let scale = a.abs().max(b.abs());
    (a - b).abs() <= 1e-9 * scale.max(1.0)
}

/// Compact retained-VRAM delta: allocated tiles, one decimal MB, labeled as
/// VRAM. The retained-row rate stays out of the compact number.
fn format_compact_memory_delta(delta: SpectrogramMemoryDelta) -> String {
    let bytes = delta.tile_bytes;
    if bytes == 0 {
        "0 MB VRAM".to_string()
    } else {
        format!("{} VRAM", format_signed_megabytes(bytes))
    }
}

/// Averaging-menu option label: frame count, row duration, and retained-VRAM
/// delta.
fn format_option_label(lead: &str, middle: &str, delta: SpectrogramMemoryDelta) -> String {
    format!("{lead} / {middle} / {}", format_compact_memory_delta(delta))
}

/// Clip time and frequency bounds, ordered as `(start, end, min, max)`.
fn clip_time_frequency_bounds(clip: &sdr::document::Clip) -> (f64, f64, f64, f64) {
    bounds_from_descriptor(
        &clip.descriptor,
        clip.chunks.start_index(),
        clip.chunks.end_index(),
    )
}

fn clip_data_time_frequency_bounds(clip: &ClipData) -> (f64, f64, f64, f64) {
    bounds_from_descriptor(
        &clip.descriptor,
        clip.chunks.start_index(),
        clip.chunks.end_index(),
    )
}

fn bounds_from_descriptor(
    descriptor: &sdr::document::ClipDescriptor,
    start_index: isize,
    end_index: isize,
) -> (f64, f64, f64, f64) {
    let time_a = descriptor.time(start_index as f64);
    let time_b = descriptor.time(end_index as f64);
    let freq_a = descriptor.freq_min();
    let freq_b = descriptor.freq_max();
    (
        time_a.min(time_b),
        time_a.max(time_b),
        freq_a.min(freq_b),
        freq_a.max(freq_b),
    )
}

/// STFT option label for the conversion dialog: bin count, frequency
/// resolution (bin width), and time step.
fn convert_stft_option_label(sample_rate: f64, fft_size: usize) -> String {
    let (resolution, time_step) = if sample_rate.is_finite() && sample_rate > 0.0 && fft_size > 0 {
        let bin_width = sample_rate / fft_size as f64;
        let time_step = fft_size as f64 / (2.0 * sample_rate);
        (
            format_frequency_range(Some((bin_width, bin_width))),
            format_duration_range(Some((time_step, time_step))),
        )
    } else {
        ("varies".to_string(), "varies".to_string())
    };
    format!("{fft_size} bins / {resolution} / {time_step}")
}

/// Signed clip-memory delta in decimal MB.
fn format_clip_memory_delta(delta: i64) -> String {
    if delta == 0 {
        "0 MB".to_string()
    } else {
        format_signed_megabytes(delta)
    }
}

/// Conversion datatype option label with its memory delta from the selected
/// datatype.
fn format_convert_datatype_option(label: &str, delta: i64) -> String {
    format!("{label} / {}", format_clip_memory_delta(delta))
}

impl eframe::App for SdrApp {
    fn on_exit(&mut self) {
        self.core.shutdown();
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Keep asking for another pass so the document view stays current.
        // Signal processing runs on its own threads and does not depend on
        // this repaint cadence; while hidden, eframe runs only this logic hook
        // and throttles hidden repaints.
        ctx.request_repaint();
        self.drive_core();
        if self.core.shutdown_requested {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn ui(&mut self, root_ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = root_ui.ctx().clone();

        // Age out waterfall canvas resources once per frame, even when the
        // document draws no clip callback (for example after deleting the last
        // clip or opening a document with no clips). `Callback::prepare` only
        // runs for drawn clips, so it cannot release these on its own.
        if let Some(render_state) = frame.wgpu_render_state()
            && let Some(static_resources) = render_state
                .renderer
                .write()
                .callback_resources
                .get_mut::<sdr::document_graphics::StaticResources>()
        {
            static_resources.begin_frame(ctx.cumulative_frame_nr());
        }

        // `App::logic` has already drained MCP commands and run this frame's
        // core tick, so the GUI is drawing the resulting document state.
        let dt = self.last_tick_dt;

        if self.core.shutdown_requested {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if !self.core.has_source() {
            return;
        }

        // Text fields own their clipboard and undo keys; only when no text edit
        // is focused do shortcuts target clips and the document.
        let text_focus_at_start = ctx.text_edit_focused();
        let focused_text_id = ctx.memory(|memory| memory.focused());
        if let Some(request) = handle_document_shortcuts(
            &mut self.core,
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &ctx,
            text_focus_at_start,
        ) {
            self.open_convert_dialog(request);
        }

        let wgpu_render_state = frame.wgpu_render_state().unwrap();

        let mut menu_action: Option<EditMenuAction> = None;
        egui::Panel::top("menu_bar").show(root_ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("New").clicked() {
                        match self.core.new_document() {
                            Ok(()) => {
                                self.reset_document_ui();
                                ui.close();
                            }
                            Err(error) => {
                                self.document_switch_error = Some(format!(
                                    "Cannot create a new document while recording: {error:?}"
                                ));
                            }
                        }
                    }
                    if ui.button("Open...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("SDR Document", &["sdr"])
                            .pick_file()
                        {
                            match self.core.open_document(&path) {
                                Ok(()) => {
                                    self.reset_document_ui();
                                    ui.close();
                                }
                                Err(e) => {
                                    self.document_switch_error =
                                        Some(format!("Cannot open {}: {e:?}", path.display()));
                                }
                            }
                        }
                    }
                    if ui.button("Save As...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("SDR Document", &["sdr"])
                            .save_file()
                        {
                            if let Err(e) = self.core.save_document(&path) {
                                eprintln!("Failed to save document: {e:?}");
                            }
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                ui.menu_button("Edit", |ui| {
                    let has_selection = self
                        .document_graphics
                        .selected
                        .iter()
                        .any(|clip_id| self.core.document.document.clips.contains_key(clip_id));
                    let has_cuttable = self.document_graphics.selected.iter().any(|clip_id| {
                        self.core.document.document.clips.contains_key(clip_id)
                            && !self.core.document.active_clips.contains(clip_id)
                    });
                    let has_clipboard = !self.core.clipboard.is_empty();
                    let has_roi =
                        selected_clip_region(&self.core, &self.document_graphics.selected)
                            .is_some();
                    let (undo_enabled, redo_enabled, cut_enabled, copy_enabled, paste_enabled) =
                        if text_focus_at_start {
                            (true, true, true, true, true)
                        } else {
                            (
                                self.core.can_undo(),
                                self.core.can_redo(),
                                has_cuttable,
                                has_selection,
                                has_clipboard || has_roi,
                            )
                        };
                    for (label, enabled, action) in [
                        ("Undo", undo_enabled, EditMenuAction::Undo),
                        ("Redo", redo_enabled, EditMenuAction::Redo),
                    ] {
                        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                            menu_action = Some(action);
                            ui.close();
                        }
                    }
                    let undo_memory = self.core.history_memory_bytes();
                    let clear_undo_label =
                        format!("Clear undo stack ({})", format_megabytes(undo_memory));
                    let clear_undo_enabled =
                        self.core.history.can_undo() || self.core.history.can_redo();
                    if ui
                        .add_enabled(clear_undo_enabled, egui::Button::new(clear_undo_label))
                        .clicked()
                    {
                        menu_action = Some(EditMenuAction::ClearUndoStack);
                        ui.close();
                    }
                    ui.separator();
                    for (label, enabled, action) in [
                        ("Cut", cut_enabled, EditMenuAction::Cut),
                        ("Copy", copy_enabled, EditMenuAction::Copy),
                        ("Paste", paste_enabled, EditMenuAction::Paste),
                    ] {
                        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                            menu_action = Some(action);
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Preferences...").clicked() {
                        self.open_preferences_window();
                        ui.close();
                    }
                });
                ui.menu_button("View", |ui| {
                    ui.label("Placeholder menu");
                });
            });
            if let Some(error) = &self.core.last_analysis_error {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!(
                        "Processor analysis stopped: {error}. \
                         Create or open a document to restart it."
                    ),
                );
            }
        });

        if let Some(action) = menu_action {
            if action == EditMenuAction::ClearUndoStack {
                self.core.clear_history();
            } else if text_focus_at_start {
                apply_text_edit_menu_action(&ctx, focused_text_id, action);
            } else {
                match action {
                    EditMenuAction::Undo => {
                        if matches!(self.core.undo_document(), Ok(true)) {
                            prune_document_ui_state(
                                &self.core,
                                &mut self.document_graphics,
                                &mut self.processor_graphics,
                            );
                        }
                    }
                    EditMenuAction::Redo => {
                        if matches!(self.core.redo_document(), Ok(true)) {
                            prune_document_ui_state(
                                &self.core,
                                &mut self.document_graphics,
                                &mut self.processor_graphics,
                            );
                        }
                    }
                    EditMenuAction::Cut | EditMenuAction::Copy | EditMenuAction::Paste => {
                        let clipboard_action = match action {
                            EditMenuAction::Cut => ClipboardAction::Cut,
                            EditMenuAction::Copy => ClipboardAction::Copy,
                            EditMenuAction::Paste => ClipboardAction::Paste,
                            EditMenuAction::Undo
                            | EditMenuAction::Redo
                            | EditMenuAction::ClearUndoStack => unreachable!(),
                        };
                        let copy_region = (clipboard_action == ClipboardAction::Copy)
                            .then(|| {
                                self.processor_graphics
                                    .selected_region(&self.core.document.document)
                            })
                            .flatten();
                        let (_, pending) = apply_clipboard_action(
                            &mut self.core,
                            &mut self.document_graphics,
                            &ctx,
                            clipboard_action,
                            copy_region,
                        );
                        if let Some(request) = pending {
                            self.open_convert_dialog(request);
                        }
                    }
                    EditMenuAction::ClearUndoStack => unreachable!(),
                }
            }
        }

        // Spectrogram tiles are computed by the background spectrogram engine;
        // this only syncs the GUI view from the core snapshot. Menu undo/redo
        // and clipboard actions have run by now, so graphics sees the document
        // that this frame will draw.
        let views = self.core.document.spectrogram_views.clone();
        self.document_graphics
            .process(&self.core.document.document, &views);

        self.preferences_window(&ctx);

        let stream_meter_readings: Vec<(String, usize, Option<sdr::receive_meter::MeterReading>)> =
            self.core
                .last_active_streams
                .iter()
                .map(|(stream_id, descriptor)| {
                    (
                        descriptor.device_id.clone(),
                        descriptor.stream_index,
                        self.core.meter_reading(*stream_id),
                    )
                })
                .collect();

        let mut hardware_edits = Vec::new();
        let device_names = sdr::hardware::minimal_device_names(&self.core.hardware_params.devices);
        let sidebar_fill = egui::Color32::from_gray(40);
        let content_rect = root_ui.available_rect_before_wrap();

        egui::Panel::bottom("status_bar").show(root_ui, |ui| {
            self.document_memory_status_ui(ui);
        });

        let mut map_action = MapPanelAction::default();
        self.map_panel.sync_closed(&mut self.core.map);
        if self.core.map.open {
            egui::Panel::bottom("map_panel")
                .default_size(300.0)
                .resizable(true)
                .size_range(140.0..=700.0)
                .frame(egui::Frame::side_top_panel(root_ui.style()).fill(sidebar_fill))
                .show(root_ui, |ui| {
                    let Self {
                        core, map_panel, ..
                    } = self;
                    let document_id = core.document_id;
                    let playhead = core.playhead;
                    let aircraft = Arc::clone(&core.document.aircraft);
                    map_action = map_panel.ui(
                        ui,
                        &wgpu_render_state.device,
                        &wgpu_render_state.queue,
                        wgpu_render_state.target_format,
                        &mut core.map,
                        &aircraft,
                        playhead,
                        document_id,
                    );
                });
        }
        if let Some(time) = map_action.seek_time
            && self.core.playback_state.is_none()
        {
            self.core.set_playhead(time);
        }
        if let Some(packet) = map_action.reveal_packet {
            self.processor_graphics.select_packet(
                &self.core.document.histories,
                packet.processor_id,
                packet.clip_id,
                packet.packet_id,
            );
        }

        let mut left_panel_rect: Option<egui::Rect> = None;
        if self.left_sidebar_open {
            let response = egui::Panel::left("left_sidebar")
                .default_size(300.0)
                .frame(egui::Frame::side_top_panel(root_ui.style()).fill(sidebar_fill))
                .show(root_ui, |ui| {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.heading("Hardware Control");
                });
                ui.separator();

                if ui.button("Enumerate Devices").clicked() {
                    hardware_edits.push(HardwareEditIntent::Enumerate);
                }

                ui.add_space(10.0);

                egui::ScrollArea::vertical().show(ui, |ui| {
                    let device_ids: Vec<String> =
                        self.core.hardware_params.devices.keys().cloned().collect();
                    let has_devices = !device_ids.is_empty();

                    for device_id in &device_ids {
                        let Some(device_params) =
                            self.core.hardware_params.devices.get(device_id)
                        else {
                            continue;
                        };

                        egui::Frame::group(ui.style())
                            .fill(ui.visuals().window_fill)
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.push_id(device_id, |ui| {
                                    let display_name = device_names
                                        .get(device_id)
                                        .map(String::as_str)
                                        .unwrap_or(device_id);
                                    let mut device_active = device_params.active;
                                    ui.horizontal(|ui| {
                                        if ui.checkbox(&mut device_active, "").changed() {
                                            hardware_edits.push(HardwareEditIntent::SetActive {
                                                device_id: Some(device_id.clone()),
                                                stream_index: None,
                                                active: device_active,
                                            });
                                        }
                                        ui.label(format!("Device: {display_name}"));
                                    });

                                    match &device_params.state {
                                        HardwareDeviceState::Error(message) => {
                                            ui.colored_label(
                                                egui::Color32::from_rgb(230, 90, 80),
                                                format!("Error: {message}"),
                                            );
                                        }
                                        HardwareDeviceState::Inactive if device_active => {
                                            ui.label("Initializing...");
                                        }
                                        _ => {}
                                    }

                                    if matches!(
                                        device_params.state,
                                        HardwareDeviceState::Active
                                    ) {
                                        ui.separator();

                                        for (stream_index, stream) in
                                            device_params.rx_streams.iter().enumerate()
                                        {
                                            if stream_index > 0 {
                                                ui.separator();
                                            }
                                            let mut stream_patch = HardwareStreamPatch::default();
                                            let mut stream_active = stream.active;
                                            ui.horizontal(|ui| {
                                                if ui.checkbox(&mut stream_active, "").changed() {
                                                    hardware_edits.push(
                                                        HardwareEditIntent::SetActive {
                                                            device_id: Some(device_id.clone()),
                                                            stream_index: Some(stream_index),
                                                            active: stream_active,
                                                        },
                                                    );
                                                }
                                                ui.label(format!("RX Stream {}", stream_index));
                                                if stream.runtime.reconfiguring {
                                                    ui.small("Applying...");
                                                }
                                            });
                                            ui.indent(("rx_stream", stream_index), |ui| {
                                                    match &stream.runtime.state {
                                                        HardwareRxStreamState::Error(message) => {
                                                            ui.colored_label(
                                                                egui::Color32::from_rgb(230, 90, 80),
                                                                format!("Error: {message}"),
                                                            );
                                                        }
                                                        HardwareRxStreamState::Inactive
                                                            if stream_active =>
                                                        {
                                                            ui.label("Initializing...");
                                                        }
                                                        _ => {}
                                                    }
                                                    let Some(active_info) = stream.capabilities()
                                                    else {
                                                        return;
                                                    };

                                                    let native_format =
                                                        active_info.native_sample_format;
                                                    let mut selected_format = stream
                                                        .sample_format
                                                        .or(native_format)
                                                        .unwrap_or(IqSampleFormat::F32);
                                                    let original_format = selected_format;
                                                    let mut format_choices =
                                                        if active_info
                                                            .available_sample_formats
                                                            .is_empty()
                                                        {
                                                            vec![
                                                                IqSampleFormat::I8,
                                                                IqSampleFormat::I16,
                                                                IqSampleFormat::F32,
                                                            ]
                                                        } else {
                                                            active_info
                                                                .available_sample_formats
                                                                .clone()
                                                        };
                                                    if !format_choices.contains(&selected_format) {
                                                        format_choices.push(selected_format);
                                                    }
                                                    ui.horizontal(|ui| {
                                                        ui.label("Sample format:");
                                                        egui::ComboBox::from_id_salt((
                                                            "rx_sample_format",
                                                            device_id,
                                                            stream_index,
                                                        ))
                                                        .selected_text(
                                                            selected_format.as_str(),
                                                        )
                                                        .show_ui(ui, |ui| {
                                                            for format in &format_choices {
                                                                let label = if Some(*format)
                                                                    == native_format
                                                                {
                                                                    format!("{} (native)", format.as_str())
                                                                } else {
                                                                    format.as_str().to_string()
                                                                };
                                                                ui.selectable_value(
                                                                    &mut selected_format,
                                                                    *format,
                                                                    label,
                                                                );
                                                            }
                                                        });
                                                    });
                                                    if selected_format != original_format {
                                                        stream_patch.sample_format =
                                                            Some(selected_format);
                                                    }
                                                    if selected_format == IqSampleFormat::I16 {
                                                        let mut full_scale = stream
                                                            .full_scale
                                                            .unwrap_or_else(|| {
                                                                effective_full_scale(
                                                                    selected_format,
                                                                    None,
                                                                    active_info.native_sample_format,
                                                                    active_info.native_full_scale,
                                                                )
                                                            });
                                                        ui.horizontal(|ui| {
                                                            ui.label("Full scale:");
                                                            if ui
                                                                .add(
                                                                    egui::DragValue::new(
                                                                        &mut full_scale,
                                                                    )
                                                                    .speed(1.0)
                                                                    .range(1.0..=1.0e9),
                                                                )
                                                                .changed()
                                                            {
                                                                stream_patch.full_scale =
                                                                    Some(full_scale);
                                                            }
                                                        })
                                                        .response
                                                        .on_hover_text(
                                                            "Normalization full scale for i16 samples \
                                                             (32768 for 16-bit, 2048 for 12-bit, \
                                                             512 for 10-bit).",
                                                        );
                                                    }
                                                    let dither_scale = stream_patch
                                                        .full_scale
                                                        .unwrap_or_else(|| {
                                                            effective_full_scale(
                                                                selected_format,
                                                                stream.full_scale,
                                                                active_info.native_sample_format,
                                                                active_info.native_full_scale,
                                                            )
                                                        });
                                                    let dither_noise_db = selected_format
                                                        .dc_block_dither_rms_dbfs(
                                                            dither_scale,
                                                        );
                                                    let dc_block_label = match dither_noise_db {
                                                        Some(db) => format!(
                                                            "Block DC (dither {db:.1} dBFS)"
                                                        ),
                                                        None => {
                                                            "Block DC (no dither)".to_string()
                                                        }
                                                    };
                                                    let mut dc_block = stream.dc_block;
                                                    let hover = match dither_noise_db {
                                                        Some(db) => format!(
                                                            "Track and subtract this channel's DC offset \
                                                             on the GPU with a leaky integrator. Integer \
                                                             samples add 1 LSB peak-to-peak uniform dither \
                                                             (+/-0.5 LSB per component), about {db:.1} dBFS RMS \
                                                             per component."
                                                        ),
                                                        None => "Track and subtract this channel's \
                                                                 DC offset on the GPU with a leaky \
                                                                 integrator. f32 samples need no \
                                                                 dithering."
                                                            .to_string(),
                                                    };
                                                    if ui
                                                        .checkbox(&mut dc_block, dc_block_label)
                                                        .on_hover_text(hover)
                                                        .changed()
                                                    {
                                                        stream_patch.dc_block =
                                                            Some(dc_block);
                                                    }

                                                    let frequency_range = active_info
                                                        .frequency_min
                                                        ..=active_info.frequency_max;
                                                    let sample_rate_range = active_info
                                                        .sample_rate_min
                                                        ..=active_info.sample_rate_max;
                                                    let bandwidth_range = active_info
                                                        .bandwidth_min
                                                        ..=active_info.bandwidth_max;

                                                    if let Some(frequency) = stream.frequency {
                                                        let mut frequency = frequency;
                                                        ui.horizontal(|ui| {
                                                            ui.label("Frequency");
                                                            if ui
                                                                .add(sdr::ui::frequency_drag_value(
                                                                    &mut frequency,
                                                                    frequency_range,
                                                                    None,
                                                                ))
                                                                .changed()
                                                            {
                                                                stream_patch.frequency =
                                                                    Some(frequency);
                                                            }
                                                        });
                                                    }

                                                    if let Some(sample_rate) = stream.sample_rate {
                                                        let mut sample_rate = sample_rate;
                                                        ui.horizontal(|ui| {
                                                            ui.label("Sample Rate");
                                                            let slider_changed = ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut sample_rate,
                                                                        sample_rate_range.clone(),
                                                                    )
                                                                    .logarithmic(true)
                                                                    .show_value(false),
                                                                )
                                                                .changed();
                                                            let drag_changed = ui
                                                                .add(sdr::ui::frequency_drag_value(
                                                                    &mut sample_rate,
                                                                    sample_rate_range,
                                                                    None,
                                                                ))
                                                                .changed();
                                                            if slider_changed || drag_changed {
                                                                stream_patch.sample_rate =
                                                                    Some(sample_rate);
                                                            }
                                                        });
                                                    }

                                                    if let Some(bandwidth) = stream.bandwidth {
                                                        let mut bandwidth = bandwidth;
                                                        ui.horizontal(|ui| {
                                                            ui.label("Bandwidth");
                                                            let slider_changed = ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut bandwidth,
                                                                        bandwidth_range.clone(),
                                                                    )
                                                                    .logarithmic(true)
                                                                    .show_value(false),
                                                                )
                                                                .changed();
                                                            let drag_changed = ui
                                                                .add(sdr::ui::frequency_drag_value(
                                                                    &mut bandwidth,
                                                                    bandwidth_range,
                                                                    None,
                                                                ))
                                                                .changed();
                                                            if slider_changed || drag_changed {
                                                                stream_patch.bandwidth =
                                                                    Some(bandwidth);
                                                            }
                                                        });
                                                    }

                                                    // Gain controls
                                                    if !stream.gains.is_empty() {
                                                        ui.separator();
                                                        ui.label("Gains:");

                                                        let mut gain_names: Vec<String> =
                                                            stream.gains.keys().cloned().collect();
                                                        gain_names.sort();

                                                        for gain_name in gain_names {
                                                            let Some(&gain_value) =
                                                                stream.gains.get(&gain_name)
                                                            else {
                                                                continue;
                                                            };
                                                            let Some(gain_range) =
                                                                active_info.gains.get(&gain_name)
                                                            else {
                                                                continue;
                                                            };
                                                            let mut gain_value = gain_value;
                                                            if ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut gain_value,
                                                                        gain_range.min
                                                                            ..=gain_range.max,
                                                                    )
                                                                    .text(&gain_name)
                                                                    .show_value(false),
                                                                )
                                                                .changed()
                                                            {
                                                                stream_patch
                                                                    .gains
                                                                    .get_or_insert_with(
                                                                        BTreeMap::new,
                                                                    )
                                                                    .insert(
                                                                        gain_name.clone(),
                                                                        gain_value,
                                                                    );
                                                            }
                                                            ui.label(format!(
                                                                "{:.1} dB",
                                                                gain_value
                                                            ));
                                                        }
                                                    }

                                                    if stream_active {
                                                        ui.separator();
                                                        let reading = stream_meter_readings
                                                            .iter()
                                                            .find(|(reading_device, reading_stream, _)| {
                                                                reading_device == device_id
                                                                    && *reading_stream == stream_index
                                                            })
                                                            .and_then(|(_, _, reading)| *reading);
                                                        receive_meter_ui(ui, reading);
                                                    }
                                            });
                                            if !stream_patch.is_empty() {
                                                hardware_edits.push(
                                                    HardwareEditIntent::Configure {
                                                        device_id: Some(device_id.clone()),
                                                        stream_index: Some(stream_index),
                                                        patch: stream_patch,
                                                    },
                                                );
                                            }
                                        }
                                    }
                                });
                            });

                        ui.add_space(10.0);
                    }

                    if !has_devices {
                        ui.label("No devices enumerated. Click 'Enumerate Devices' to scan.");
                    }
                });
                });
            left_panel_rect = Some(response.response.rect);
        }
        apply_hardware_edits(&mut self.core, hardware_edits);

        let mut right_panel_rect: Option<egui::Rect> = None;
        if self.right_sidebar_open {
            let response = egui::Panel::right("right_sidebar")
                .default_size(450.0)
                .frame(egui::Frame::side_top_panel(root_ui.style()).fill(sidebar_fill))
                .show(root_ui, |ui| {
                    let Self {
                        core,
                        processor_graphics,
                        ..
                    } = self;
                    let document_id = core.document_id;
                    let continuous_start_time = core.loop_enabled.then_some(core.playhead);
                    let edits = processor_graphics.ui(
                        ui,
                        &core.document,
                        dt,
                        document_id,
                        continuous_start_time,
                    );
                    apply_document_edits(core, edits);
                });
            right_panel_rect = Some(response.response.rect);
        }

        let mut pending_convert: Option<ConvertDialogOpen> = None;
        let mut pending_clip_edit = None;
        let mut canvas_top_y = content_rect.top();
        let central_response = egui::CentralPanel::default().show(root_ui, |ui| {
            // Playback control buttons at the top
            let mut scroll_to_playhead = false;

            ui.horizontal(|ui| {
                ui.add_space(4.0);

                let button_size = egui::vec2(40.0, 40.0);

                let is_recording = self.core.playback_state.as_ref().map_or(false, |state| {
                    matches!(
                        state.action,
                        PlaybackAction::Record(_) | PlaybackAction::PlayAndRecord(_)
                    )
                });

                ui.add_enabled_ui(!is_recording, |ui| {
                    if ui
                        .add_sized(button_size, egui::Button::new(ui_glyphs::PREVIOUS))
                        .on_hover_text("Previous")
                        .clicked()
                    {
                        // Seek to beginning: find earliest clip start time
                        if let Some(time) = self.core.document.document.earliest_time() {
                            self.core.set_playhead(time);
                            scroll_to_playhead = true;
                        }
                    }

                    if ui
                        .add_sized(button_size, egui::Button::new(ui_glyphs::NEXT))
                        .on_hover_text("Next")
                        .clicked()
                    {
                        // Seek to end: find latest clip end time
                        if let Some(time) = self.core.document.document.latest_time() {
                            self.core.set_playhead(time);
                            scroll_to_playhead = true;
                        }
                    }
                });

                let record_button = egui::Button::new(ui_glyphs::RECORD).fill(if is_recording {
                    ui.visuals().selection.bg_fill
                } else {
                    ui.visuals().widgets.inactive.weak_bg_fill
                });

                if ui
                    .add_sized(button_size, record_button)
                    .on_hover_text("Record")
                    .clicked()
                    && self.core.gui_can_start_transport()
                {
                    // Toggle record
                    match self.core.playback_state.clone() {
                        None => {
                            if self.core.loop_enabled
                                && !self.core.document.document.clips.is_empty()
                            {
                                self.loop_confirmation_pending = Some(PendingLoopAction::Record);
                            } else {
                                let recording_id = self.core.start_recording();
                                self.core.set_playback_state(Some(PlaybackState {
                                    r#loop: self.core.loop_enabled,
                                    action: PlaybackAction::Record(recording_id),
                                }));
                            }
                        }
                        Some(state) => match state.action {
                            PlaybackAction::Play => {
                                let recording_id = self.core.start_recording();
                                self.core.set_playback_state(Some(PlaybackState {
                                    r#loop: state.r#loop,
                                    action: PlaybackAction::PlayAndRecord(recording_id),
                                }));
                            }
                            PlaybackAction::Record(_) => self.core.stop(),
                            PlaybackAction::PlayAndRecord(_) => {
                                self.core.stop_recording_keep_playback()
                            }
                        },
                    };
                }

                if ui
                    .add_sized(button_size, egui::Button::new(ui_glyphs::STOP))
                    .on_hover_text("Stop")
                    .clicked()
                {
                    // Stop. This also takes ownership from an active MCP
                    // transport job; the job then reports the observed state
                    // instead of stopping a newer action.
                    self.core.stop();
                }

                let is_playing = self.core.playback_state.as_ref().map_or(false, |state| {
                    matches!(
                        state.action,
                        PlaybackAction::Play | PlaybackAction::PlayAndRecord(_)
                    )
                });

                let play_button = egui::Button::new(ui_glyphs::PLAY).fill(if is_playing {
                    ui.visuals().selection.bg_fill
                } else {
                    ui.visuals().widgets.inactive.weak_bg_fill
                });

                if ui
                    .add_sized(button_size, play_button)
                    .on_hover_text("Play")
                    .clicked()
                    && self.core.gui_can_start_transport()
                {
                    // Toggle play
                    match self.core.playback_state.clone() {
                        None => {
                            if self.core.loop_enabled
                                && !self.core.document.document.clips.is_empty()
                            {
                                self.loop_confirmation_pending = Some(PendingLoopAction::Play);
                            } else {
                                self.core.set_playback_state(Some(PlaybackState {
                                    r#loop: self.core.loop_enabled,
                                    action: PlaybackAction::Play,
                                }));
                            }
                        }
                        Some(state) => match state.action {
                            PlaybackAction::Play => self.core.set_playback_state(None),
                            PlaybackAction::Record(id) => {
                                self.core.set_playback_state(Some(PlaybackState {
                                    r#loop: state.r#loop,
                                    action: PlaybackAction::PlayAndRecord(id),
                                }));
                            }
                            PlaybackAction::PlayAndRecord(_) => {
                                self.core.stop_recording_keep_playback()
                            }
                        },
                    };
                }

                ui.add_enabled_ui(self.core.playback_state.is_none(), |ui| {
                    let loop_button =
                        egui::Button::new(ui_glyphs::LOOP).fill(if self.core.loop_enabled {
                            ui.visuals().selection.bg_fill
                        } else {
                            ui.visuals().widgets.inactive.weak_bg_fill
                        });

                    if ui
                        .add_sized(button_size, loop_button)
                        .on_hover_text("Continuous")
                        .clicked()
                    {
                        // Toggle continuous mode (only when not playing/recording)
                        self.core.loop_enabled = !self.core.loop_enabled;
                    }
                });
            });

            let playback_enabled = self.core.playback_state.is_some();
            let loop_active = self
                .core
                .playback_state
                .as_ref()
                .map_or(false, |state| state.r#loop);

            let Self {
                core,
                document_graphics,
                processor_graphics,
                bands_info,
                channels,
                clip_settings_windows,
                convert_dialogs,
                clip_edit_dialogs,
                ..
            } = self;
            let convert_regions: Vec<ConvertPrefill> =
                core.clip_regions.values().copied().collect();
            let convert_ghosts = convert_dialog_ghosts(core, convert_dialogs);
            let clipboard_has_clips = !core.clipboard.is_empty()
                || selected_clip_region(core, &document_graphics.selected).is_some();
            canvas_top_y = ui.cursor().top();
            let canvas_output = {
                let startup_frequency_fit_allowed = core.startup_frequency_fit_allowed();
                let pending_viewport_frequency = core.pending_viewport_frequency();
                let Core {
                    viewport,
                    document,
                    playhead,
                    hardware_params,
                    document_id,
                    loop_enabled,
                    preferences,
                    ..
                } = core;
                let continuous_start_time = loop_enabled.then_some(*playhead);
                sdr::ui::canvas::ui(
                    ui,
                    viewport,
                    pending_viewport_frequency,
                    startup_frequency_fit_allowed,
                    document,
                    document_graphics,
                    playhead,
                    dt,
                    hardware_params,
                    bands_info,
                    channels,
                    playback_enabled,
                    loop_active,
                    preferences.effective_continuous_recording_duration_seconds(),
                    scroll_to_playhead,
                    processor_graphics,
                    *document_id,
                    clipboard_has_clips,
                    continuous_start_time,
                    &convert_regions,
                    &convert_ghosts,
                )
            };
            core.note_viewport_canvas_size(
                canvas_output.figure_size.x,
                canvas_output.figure_size.y,
            );
            if canvas_output.viewport_changed_by_user {
                core.clear_pending_viewport_frequency();
            }
            apply_document_edits(core, canvas_output.document_edits);
            apply_hardware_edits(core, canvas_output.hardware_edits);
            if canvas_output.delete_selected_clips {
                core.delete_selected_clips(&mut document_graphics.selected);
            }
            for clip_id in &canvas_output.cleared_regions {
                core.clear_clip_region(*clip_id);
            }
            if let Some(action) = canvas_output.clipboard_action {
                let copy_region = canvas_output.copy_region.or_else(|| {
                    (action == ClipboardAction::Copy)
                        .then(|| processor_graphics.selected_region(&core.document.document))
                        .flatten()
                });
                let (_, pending) =
                    apply_clipboard_action(core, document_graphics, &ctx, action, copy_region);
                if let Some(pending) = pending {
                    pending_convert = Some(pending);
                }
            }
            if let Some(clip_id) = canvas_output.open_clip_settings {
                clip_settings_windows
                    .entry(clip_id)
                    .or_insert_with(ClipSettingsWindowState::default);
            }
            for update in &canvas_output.convert_region_updates {
                core.set_clip_region(*update);
                if let Some(dialog) = convert_dialogs.get_mut(&update.clip_id) {
                    if let Some(value) = update.time_start {
                        dialog.time_start = value;
                    }
                    if let Some(value) = update.time_end {
                        dialog.time_end = value;
                    }
                    if let Some(value) = update.frequency_low {
                        dialog.frequency_low = value;
                    }
                    if let Some(value) = update.frequency_high {
                        dialog.frequency_high = value;
                    }
                }
                for dialog in clip_edit_dialogs.values_mut() {
                    if dialog.clip_id != update.clip_id {
                        continue;
                    }
                    if let Some(value) = update.time_start {
                        dialog.time_start = value;
                    }
                    if let Some(value) = update.time_end {
                        dialog.time_end = value;
                    }
                    if let Some(value) = update.frequency_low {
                        dialog.frequency_low = value;
                    }
                    if let Some(value) = update.frequency_high {
                        dialog.frequency_high = value;
                    }
                }
            }
            if let Some(region) = canvas_output.committed_region {
                core.set_clip_region(region);
                if let Some(dialog) = convert_dialogs.get_mut(&region.clip_id) {
                    if let Some(value) = region.time_start {
                        dialog.time_start = value;
                    }
                    if let Some(value) = region.time_end {
                        dialog.time_end = value;
                    }
                    if let Some(value) = region.frequency_low {
                        dialog.frequency_low = value;
                    }
                    if let Some(value) = region.frequency_high {
                        dialog.frequency_high = value;
                    }
                }
                for dialog in clip_edit_dialogs.values_mut() {
                    if dialog.clip_id != region.clip_id {
                        continue;
                    }
                    if let Some(value) = region.time_start {
                        dialog.time_start = value;
                    }
                    if let Some(value) = region.time_end {
                        dialog.time_end = value;
                    }
                    if let Some(value) = region.frequency_low {
                        dialog.frequency_low = value;
                    }
                    if let Some(value) = region.frequency_high {
                        dialog.frequency_high = value;
                    }
                }
            }
            if let Some(prefill) = canvas_output.open_convert {
                pending_convert = Some(ConvertDialogOpen {
                    prefill,
                    delta_t: 0.0,
                    source_clip: None,
                });
            }
            if let Some(open) = canvas_output.open_clip_edit {
                pending_clip_edit = Some(open);
            }
        });
        let central_rect = central_response.response.rect;

        let toggle_y = canvas_top_y + 8.0;
        let left_toggle_x = match left_panel_rect {
            Some(rect) => rect.right(),
            None => content_rect.left(),
        };
        if sidebar_toggle_button(
            &ctx,
            "toggle_left_sidebar",
            ui_glyphs::PANEL_HARDWARE,
            if self.left_sidebar_open {
                "Collapse hardware panel"
            } else {
                "Expand hardware panel"
            },
            egui::pos2(left_toggle_x, toggle_y),
            sidebar_fill,
            egui::Color32::WHITE,
        ) {
            self.left_sidebar_open = !self.left_sidebar_open;
        }
        let right_toggle_x = match right_panel_rect {
            Some(rect) => rect.left() - SIDEBAR_TOGGLE_SIZE,
            None => content_rect.right() - SIDEBAR_TOGGLE_SIZE,
        };
        if sidebar_toggle_button(
            &ctx,
            "toggle_right_sidebar",
            ui_glyphs::PANEL_PROCESSORS,
            if self.right_sidebar_open {
                "Collapse processor panel"
            } else {
                "Expand processor panel"
            },
            egui::pos2(right_toggle_x, toggle_y),
            sidebar_fill,
            egui::Color32::WHITE,
        ) {
            self.right_sidebar_open = !self.right_sidebar_open;
        }
        self.update_map_aircraft_alert();
        let map_toggle_x = left_toggle_x + sdr::ui::canvas::LEFT_MARGIN + 16.0;
        let map_toggle_y = central_rect.bottom() - SIDEBAR_TOGGLE_SIZE;
        let map_toggle_color = if self.map_aircraft_alert {
            egui::Color32::from_rgb(255, 150, 40)
        } else {
            egui::Color32::WHITE
        };
        if sidebar_toggle_button(
            &ctx,
            "toggle_map_panel",
            ui_glyphs::PANEL_MAP,
            if self.core.map.open {
                "Collapse map panel"
            } else {
                "Expand map panel"
            },
            egui::pos2(map_toggle_x, map_toggle_y),
            sidebar_fill,
            map_toggle_color,
        ) {
            self.core.map.set_open(!self.core.map.open);
            if self.core.map.open {
                self.map_aircraft_alert = false;
            }
        }

        if let Some(request) = pending_convert {
            self.open_convert_dialog(request);
        }
        if let Some((kind, prefill)) = pending_clip_edit {
            self.open_clip_edit_dialog(kind, prefill);
        }

        // The clip settings windows belong to the canvas; show them after the
        // panel so they float above the clip content.
        let max_storage_buffer_binding_size = wgpu_render_state
            .device
            .limits()
            .max_storage_buffer_binding_size;
        self.clip_settings_windows(&ctx, max_storage_buffer_binding_size);
        self.convert_dialog_windows(&ctx, max_storage_buffer_binding_size);
        self.clip_edit_dialog_windows(&ctx, max_storage_buffer_binding_size);

        // Document switch refusal modal
        if let Some(message) = self.document_switch_error.clone() {
            egui::Window::new("Document not changed")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(&ctx, |ui| {
                    ui.colored_label(ui.visuals().error_fg_color, message);
                    if ui.button("OK").clicked() {
                        self.document_switch_error = None;
                    }
                });
        }

        // Continuous mode confirmation modal
        if let Some(pending_action) = self.loop_confirmation_pending.clone() {
            egui::Window::new("Enable Continuous Mode")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(&ctx, |ui| {
                    match pending_action {
                        PendingLoopAction::Record => {
                            ui.label(
                                "Continuous recording will clear all clips and processors assigned \
                                 to specific clips. Processors assigned to all matching clips \
                                 are kept.",
                            );
                        }
                        PendingLoopAction::Play => {
                            ui.label("Continuous mode will clear all existing content.");
                        }
                    }
                    ui.label("Do you want to proceed?");
                    ui.add_space(10.0);

                    ui.horizontal(|ui| {
                        if ui.button("No").clicked() {
                            self.loop_confirmation_pending = None;
                        }

                        if ui.button("Yes").clicked() {
                            match pending_action {
                                PendingLoopAction::Record => {
                                    self.core.clear_clips_for_loop_recording();
                                    self.reset_document_ui();
                                    let recording_id = self.core.start_recording();
                                    self.core.set_playback_state(Some(PlaybackState {
                                        r#loop: true,
                                        action: PlaybackAction::Record(recording_id),
                                    }));
                                    self.loop_confirmation_pending = None;
                                }
                                PendingLoopAction::Play => {
                                    // Clear document and reset playhead
                                    match self.core.new_document() {
                                        Ok(()) => {
                                            self.reset_document_ui();
                                            self.core.set_playhead(0.0);
                                            self.core.set_playback_state(Some(PlaybackState {
                                                r#loop: true,
                                                action: PlaybackAction::Play,
                                            }));
                                            self.loop_confirmation_pending = None;
                                        }
                                        Err(error) => {
                                            self.document_switch_error = Some(format!(
                                                "Cannot clear the document while recording: \
                                                 {error:?}"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    });
                });
        }

        let clips = &self.core.document.document.clips;
        self.core.selected_clips = self
            .document_graphics
            .selected
            .iter()
            .copied()
            .filter(|clip_id| clips.contains_key(clip_id))
            .collect();
        self.core.convert_dialog_state = if self.convert_dialogs.is_empty() {
            serde_json::json!({ "open": false, "dialogs": [] })
        } else {
            let dialogs: Vec<_> = self
                .convert_dialogs
                .values()
                .map(convert_dialog_json)
                .collect();
            let first = self
                .convert_dialogs
                .values()
                .next()
                .expect("checked non-empty above");
            let mut state = convert_dialog_json(first);
            if let Some(object) = state.as_object_mut() {
                object.insert("dialogs".to_string(), serde_json::Value::Array(dialogs));
            }
            state
        };
        self.core.clip_edit_dialog_state = if self.clip_edit_dialogs.is_empty() {
            serde_json::json!({ "open": false, "dialogs": [] })
        } else {
            let dialogs: Vec<_> = self
                .clip_edit_dialogs
                .values()
                .map(clip_edit_dialog_json)
                .collect();
            let first = self
                .clip_edit_dialogs
                .values()
                .next()
                .expect("checked non-empty above");
            let mut state = clip_edit_dialog_json(first);
            if let Some(object) = state.as_object_mut() {
                object.insert("dialogs".to_string(), serde_json::Value::Array(dialogs));
            }
            state
        };
        reconcile_clipboard_output(&ctx, &mut self.core);
    }
}

/// JSON snapshot of one GUI conversion dialog for MCP inspection.
fn convert_dialog_json(dialog: &ConvertDialogState) -> serde_json::Value {
    serde_json::json!({
        "open": true,
        "clip_id": dialog.clip_id,
        "time_start": dialog.time_start,
        "time_end": dialog.time_end,
        "frequency_low": dialog.frequency_low,
        "frequency_high": dialog.frequency_high,
        "delta_t": dialog.delta_t,
        "stft_size": dialog.stft_size,
        "datatype": dialog.datatype.as_str(),
        "full_scale": dialog.full_scale,
        "keep_original": dialog.keep_original,
        "error": dialog.error,
    })
}

/// JSON snapshot of one GUI in-place clip edit dialog for MCP inspection.
fn clip_edit_dialog_json(dialog: &ClipEditDialogState) -> serde_json::Value {
    serde_json::json!({
        "open": true,
        "kind": dialog.kind.as_str(),
        "clip_id": dialog.clip_id,
        "time_start": dialog.time_start,
        "time_end": dialog.time_end,
        "frequency_low": dialog.frequency_low,
        "frequency_high": dialog.frequency_high,
        "stft_size": dialog.stft_size,
        "error": dialog.error,
    })
}

/// Clear GUI state that is scoped to the active document. Kept as a free
/// function so the reset can be exercised without constructing the full app.
fn reset_gui_document_state(
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
    loop_confirmation_pending: &mut Option<PendingLoopAction>,
    clip_settings_windows: &mut BTreeMap<ClipId, ClipSettingsWindowState>,
    convert_dialogs: &mut BTreeMap<ClipId, ConvertDialogState>,
    clip_edit_dialogs: &mut BTreeMap<(ClipId, ClipEditKind), ClipEditDialogState>,
    document_switch_error: &mut Option<String>,
) {
    document_graphics.reset_document_state();
    *processor_graphics = ProcessorGraphics::new();
    *loop_confirmation_pending = None;
    clip_settings_windows.clear();
    convert_dialogs.clear();
    clip_edit_dialogs.clear();
    *document_switch_error = None;
}

/// If the core replaced its document since the GUI last reset, clear all
/// per-document GUI state. Returns whether a reset happened.
///
/// This is the real decision point used by `SdrApp::ui`; tests call it with a
/// core whose document was replaced through the command drain.
#[allow(clippy::too_many_arguments)]
fn sync_document_replacement(
    document_id: u64,
    seen_document_id: &mut u64,
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
    loop_confirmation_pending: &mut Option<PendingLoopAction>,
    clip_settings_windows: &mut BTreeMap<ClipId, ClipSettingsWindowState>,
    convert_dialogs: &mut BTreeMap<ClipId, ConvertDialogState>,
    clip_edit_dialogs: &mut BTreeMap<(ClipId, ClipEditKind), ClipEditDialogState>,
    document_switch_error: &mut Option<String>,
) -> bool {
    if *seen_document_id == document_id {
        return false;
    }
    *seen_document_id = document_id;
    reset_gui_document_state(
        document_graphics,
        processor_graphics,
        loop_confirmation_pending,
        clip_settings_windows,
        convert_dialogs,
        clip_edit_dialogs,
        document_switch_error,
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdr::core::{Core, CoreCommand, CoreHandle, drain_commands};

    #[test]
    fn mcp_document_open_resets_gui_document_state() {
        let dir = std::env::temp_dir().join(format!(
            "sdr-gui-reset-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("document.sdr");
        sdr::document::write_stored_document(&sdr::document::StoredDocument::default(), &path)
            .unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut core = Core::without_gpu(None);
        let seen_epoch = core.document_id;

        // Perform document_open through the same command loop the GUI drains.
        let call = std::thread::spawn(move || handle.call(CoreCommand::DocumentOpen { path }));
        while !call.is_finished() {
            drain_commands(&receiver, &mut core);
            std::thread::yield_now();
        }
        drain_commands(&receiver, &mut core);
        call.join().unwrap().unwrap();

        assert_ne!(core.document_id, seen_epoch);
        let mut document_graphics = DocumentGraphics::new();
        document_graphics.selected.insert(7);
        document_graphics.hovered.insert(9);
        document_graphics.draw_order.push(7);
        let mut processor_graphics = ProcessorGraphics::new();
        let mut loop_confirmation = Some(PendingLoopAction::Play);
        let mut clip_settings_windows = BTreeMap::from([(
            7,
            ClipSettingsWindowState {
                error: Some("old error".to_string()),
            },
        )]);
        let mut convert_dialogs = BTreeMap::new();
        let mut clip_edit_dialogs = BTreeMap::new();
        let mut document_switch_error = Some("old switch error".to_string());

        let mut seen_document_id = seen_epoch;
        assert!(sync_document_replacement(
            core.document_id,
            &mut seen_document_id,
            &mut document_graphics,
            &mut processor_graphics,
            &mut loop_confirmation,
            &mut clip_settings_windows,
            &mut convert_dialogs,
            &mut clip_edit_dialogs,
            &mut document_switch_error,
        ));
        assert_eq!(seen_document_id, core.document_id);

        assert!(document_graphics.selected.is_empty());
        assert!(document_graphics.hovered.is_empty());
        assert!(document_graphics.draw_order.is_empty());
        assert!(loop_confirmation.is_none());
        assert!(clip_settings_windows.is_empty());
        assert!(document_switch_error.is_none());

        // The same document ID must not reset again.
        assert!(!sync_document_replacement(
            core.document_id,
            &mut seen_document_id,
            &mut document_graphics,
            &mut processor_graphics,
            &mut loop_confirmation,
            &mut clip_settings_windows,
            &mut convert_dialogs,
            &mut clip_edit_dialogs,
            &mut document_switch_error,
        ));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Build the real `SdrApp` without an eframe/wgpu frame. The GUI-owned
    /// fields are exactly what `SdrApp::new` builds; only the window-backed
    /// frame is absent, so tests can drive the real command/replacement branch.
    fn test_app(core: Core, command_receiver: Option<Receiver<CoreJob>>) -> SdrApp {
        const BANDS_JSON: &str = include_str!("../../bands.json");
        let bands_info: BandsInfo = serde_json::from_str(BANDS_JSON).unwrap();
        let seen_document_id = core.document_id;
        SdrApp {
            core,
            command_receiver,
            seen_document_id,
            document_graphics: DocumentGraphics::new(),
            processor_graphics: ProcessorGraphics::new(),
            bands_info,
            channels: ChannelPlanCatalog::system(),
            loop_confirmation_pending: None,
            preferences_window_open: false,
            left_sidebar_open: true,
            right_sidebar_open: true,
            map_panel: MapPanel::new(),
            map_aircraft_alert: false,
            map_aircraft_present: false,
            clip_settings_windows: BTreeMap::new(),
            convert_dialogs: BTreeMap::new(),
            clip_edit_dialogs: BTreeMap::new(),
            seen_selection_revision: 0,
            document_switch_error: None,
            last_tick_dt: 0.0,
        }
    }

    /// The real `SdrApp` replacement branch (drain commands, compare the
    /// document ID, reset every per-document GUI field) must fire when an MCP
    /// `document_open` replaces the document. This drives the same method
    /// `SdrApp::ui` calls; only constructing the eframe/wgpu frame is skipped,
    /// which needs a window and display.
    #[test]
    fn sdr_app_replacement_branch_resets_stale_gui_state_after_mcp_open() {
        let dir = std::env::temp_dir().join(format!(
            "sdr-gui-app-replacement-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("document.sdr");
        sdr::document::write_stored_document(&sdr::document::StoredDocument::default(), &path)
            .unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut app = test_app(Core::without_gpu(None), Some(receiver));
        let seen_epoch = app.seen_document_id;

        // Seed every stale per-document field the reset must clear: a canvas
        // selection and draw order, a pending loop action, and an open
        // clip-settings overlay with its error.
        app.document_graphics.selected.insert(7);
        app.document_graphics.hovered.insert(9);
        app.document_graphics.draw_order.push(7);
        app.loop_confirmation_pending = Some(PendingLoopAction::Play);
        app.clip_settings_windows.insert(
            7,
            ClipSettingsWindowState {
                error: Some("old error".to_string()),
            },
        );
        app.document_switch_error = Some("old switch error".to_string());

        // `document_open` runs through the same command channel the GUI drains.
        let call = std::thread::spawn(move || handle.call(CoreCommand::DocumentOpen { path }));
        let mut reset = false;
        while !call.is_finished() {
            reset |= app.pump_document_commands();
            std::thread::yield_now();
        }
        reset |= app.pump_document_commands();
        call.join().unwrap().unwrap();

        assert!(
            reset,
            "the app replacement branch never reset the GUI state"
        );
        assert_ne!(app.core.document_id, seen_epoch);
        assert_eq!(app.seen_document_id, app.core.document_id);
        assert!(app.document_graphics.selected.is_empty());
        assert!(app.document_graphics.hovered.is_empty());
        assert!(app.document_graphics.draw_order.is_empty());
        assert!(app.loop_confirmation_pending.is_none());
        assert!(app.clip_settings_windows.is_empty());
        assert!(app.document_switch_error.is_none());

        // A second frame on the same document ID must not reset again.
        assert!(!app.pump_document_commands());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn clip_descriptor(fft_size: usize, averaging_count: usize) -> sdr::document::ClipDescriptor {
        sdr::document::ClipDescriptor {
            name: "Clip 0".into(),
            frequency: 100e6,
            sample_rate: 2.4e6,
            reference_time: 0.0,
            chunk_size: 128,
            fft_size,
            averaging_count,
        }
    }

    fn insert_clip(core: &mut Core, clip_id: usize, descriptor: sdr::document::ClipDescriptor) {
        let inserted = core
            .shared
            .lock()
            .insert_clip_data(sdr::document::ClipData {
                descriptor,
                chunks: sdr::chunked_deque::ChunkedDeque::new(),
            });
        assert_eq!(inserted, clip_id);
        core.refresh_view();
    }

    #[test]
    fn gui_reset_to_default_records_one_undo_step() {
        let mut core = Core::without_gpu(None);
        insert_clip(&mut core, 0, clip_descriptor(4, 1));
        let selection = BTreeSet::from([0]);

        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, u64::MAX);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.history.undo_len(), 1);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (2048, 8)
        );

        // Resetting again resolves the same values, so nothing changes and no
        // new undo entry is recorded.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, u64::MAX);
        assert!(!changed);
        assert!(error.is_none());
        assert_eq!(core.history.undo_len(), 1);
    }

    #[test]
    fn gui_explicit_clip_settings_record_one_undo_step() {
        let mut core = Core::without_gpu(None);
        insert_clip(&mut core, 0, clip_descriptor(8192, 8));
        let selection = BTreeSet::from([0]);

        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, false, Some(1024), None, u64::MAX);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.history.undo_len(), 1);
        assert_eq!(core.document.document.clips[&0].descriptor.fft_size, 1024);

        // Re-applying the same value is a no-op.
        let (changed, _) =
            apply_clip_settings_edits(&mut core, &selection, false, Some(1024), None, u64::MAX);
        assert!(!changed);
        assert_eq!(core.history.undo_len(), 1);
    }

    #[test]
    fn gui_reset_to_default_clamps_targets_like_creation() {
        let mut core = Core::without_gpu(None);
        let mut descriptor = clip_descriptor(4, 1);
        descriptor.sample_rate = 20e6;
        insert_clip(&mut core, 0, descriptor);
        core.shared.lock().spectrogram_targets = sdr::spectrogram_config::SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        core.refresh_view();
        let selection = BTreeSet::from([0]);
        let limit = 128 * 1024 * 1024;

        // The GUI helper applies the clamped pair clip creation would use and
        // records one undo entry.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, limit);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.history.undo_len(), 1);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (131_072, 8)
        );
    }

    #[test]
    fn gui_reset_to_default_error_leaves_history_unchanged() {
        let mut core = Core::without_gpu(None);
        let mut descriptor = clip_descriptor(4, 1);
        descriptor.sample_rate = 20e6;
        insert_clip(&mut core, 0, descriptor);
        core.shared.lock().spectrogram_targets = sdr::spectrogram_config::SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        core.refresh_view();
        let selection = BTreeSet::from([0]);

        // A device that cannot fit even the minimum tile still errors and
        // leaves the clip untouched.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, 1023);
        assert!(!changed);
        assert!(error.is_some());
        assert_eq!(core.history.undo_len(), 0);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (4, 1)
        );
    }

    #[test]
    fn compact_delta_uses_allocated_total_with_sign_and_zero() {
        let positive = SpectrogramMemoryDelta {
            tile_bytes: 100_000_000,
            steady_bytes_per_second: 0,
        };
        assert_eq!(format_compact_memory_delta(positive), "+100.0 MB VRAM");

        let negative = SpectrogramMemoryDelta {
            tile_bytes: -20_000_000,
            steady_bytes_per_second: 0,
        };
        assert_eq!(format_compact_memory_delta(negative), "-20.0 MB VRAM");

        // The retained-row rate is not part of the compact allocated number.
        let rate_only = SpectrogramMemoryDelta {
            tile_bytes: 0,
            steady_bytes_per_second: 5_000_000,
        };
        assert_eq!(format_compact_memory_delta(rate_only), "0 MB VRAM");
        assert_eq!(
            format_compact_memory_delta(SpectrogramMemoryDelta::default()),
            "0 MB VRAM"
        );
    }

    #[test]
    fn frequency_range_handles_single_range_and_varies() {
        assert_eq!(format_frequency_range(Some((15e3, 15e3))), "15 kHz");
        assert_eq!(format_frequency_range(Some((15e3, 30e3))), "15 kHz–30 kHz");
        assert_eq!(format_frequency_range(None), "varies");
        assert_eq!(format_frequency_range(Some((f64::NAN, 1.0))), "varies");
        assert_eq!(format_frequency_range(Some((-1.0, 1.0))), "varies");
        assert_eq!(format_frequency_range(Some((500.0, 500.0))), "500 Hz");
    }

    #[test]
    fn duration_range_handles_single_range_and_varies() {
        assert_eq!(format_duration_range(Some((0.1, 0.1))), "100 ms");
        assert_eq!(format_duration_range(Some((0.1, 0.2))), "100 ms–200 ms");
        assert_eq!(format_duration_range(Some((1.5, 1.5))), "1.5 s");
        assert_eq!(format_duration_range(None), "varies");
        assert_eq!(format_duration_range(Some((f64::INFINITY, 1.0))), "varies");
    }

    #[test]
    fn option_labels_put_units_and_delta_inline() {
        let delta = SpectrogramMemoryDelta {
            tile_bytes: 100_000_000,
            steady_bytes_per_second: 0,
        };
        assert_eq!(
            format_option_label("3 frames", &format_duration_range(Some((0.1, 0.1))), delta),
            "3 frames / 100 ms / +100.0 MB VRAM"
        );
    }
}
