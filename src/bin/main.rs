#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use sdr::band_info::BandsInfo;
use sdr::channel_plan::ChannelPlanCatalog;
use sdr::clip_convert::{ConvertOutputFormat, ConvertPrefill};
use sdr::core::{
    AppMode, Core, CoreCommand, CoreHandle, CoreJob, DocumentEditIntent, HardwareEditIntent,
    HardwareStreamPatch, PendingLoopAction, PlaybackAction, PlaybackState, drain_commands,
};
use sdr::document::ClipId;
use sdr::document_graphics::DocumentGraphics;
use sdr::hardware::{Hardware, IqSampleFormat, effective_full_scale};
use sdr::preferences::PreferencesStore;
use sdr::processor_graphics::ProcessorGraphics;
use sdr::receive_meter::{METER_DB_CEILING, METER_DB_FLOOR};
use sdr::spectrogram_config::SpectrogramMemoryDelta;
use sdr::ui_glyphs;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;

use sdr::ui::canvas::ClipboardAction;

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
    time_start: Option<f64>,
    time_end: Option<f64>,
    frequency_low: Option<f64>,
    frequency_high: Option<f64>,
    stft_size: usize,
    datatype: ConvertDatatype,
    full_scale: f64,
    keep_original: bool,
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

struct SdrApp {
    /// The single-owner core. The GUI thread owns it and drains MCP commands
    /// once per frame.
    core: Core,
    command_receiver: Option<Receiver<CoreJob>>,
    /// Core document epoch the GUI state was last reset for. A change means an
    /// MCP (or menu) command replaced the document.
    seen_document_epoch: u64,
    document_graphics: DocumentGraphics,
    processor_graphics: ProcessorGraphics,
    bands_info: BandsInfo,
    /// System-wide channel presets used by the canvas context menu. Reloaded at
    /// startup; it is never part of a document.
    channels: ChannelPlanCatalog,
    loop_confirmation_pending: Option<PendingLoopAction>,
    preferences_window_open: bool,
    clip_settings_error: Option<String>,
    /// Whether the canvas overlay for per-clip spectrogram settings is open.
    /// This is GUI-only state; it is never part of the document.
    clip_settings_window_open: bool,
    convert_dialog: Option<ConvertDialogState>,
    /// Core selection revision last applied to `document_graphics.selected`.
    seen_selection_revision: u64,
    document_switch_error: Option<String>,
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
        let spectrogram_store = sdr::spectrogram_pipeline::SpectrogramStore::new();
        let core = Core::new(
            AppMode::Gui,
            Some(Box::new(Hardware::new())),
            Some(sdr::analysis::Analysis::new_with_store(
                wgpu_render_state.device.clone(),
                wgpu_render_state.queue.clone(),
                Some(spectrogram_store.clone()),
            )),
            PreferencesStore::system(),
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

        let seen_document_epoch = core.document_epoch;
        Self {
            core,
            command_receiver,
            seen_document_epoch,
            document_graphics: DocumentGraphics::new_with_store(Some(spectrogram_store)),
            processor_graphics: ProcessorGraphics::new(),
            loop_confirmation_pending: None,
            bands_info,
            channels: ChannelPlanCatalog::system(),
            preferences_window_open: false,
            clip_settings_error: None,
            clip_settings_window_open: false,
            convert_dialog: None,
            seen_selection_revision: 0,
            document_switch_error: None,
        }
    }

    /// Reset every GUI-owned piece of per-document state. Called whenever the
    /// document is replaced (File menu, loop confirmation, or MCP), so stale
    /// selections, ids, drags, and confirmations cannot act on the new
    /// document. The canvas also discards its drag state when it sees the new
    /// document epoch.
    fn reset_document_ui(&mut self) {
        self.seen_document_epoch = self.core.document_epoch;
        self.core.selected_clips.clear();
        self.seen_selection_revision = self.core.selection_revision;
        reset_gui_document_state(
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &mut self.loop_confirmation_pending,
            &mut self.clip_settings_error,
            &mut self.clip_settings_window_open,
            &mut self.convert_dialog,
            &mut self.document_switch_error,
        );
    }

    /// Reset the per-document GUI state when the core replaced its document.
    /// Returns whether a reset happened. The epoch comparison lives here so the
    /// decision can be tested without constructing the full app.
    fn sync_document_epoch(&mut self) -> bool {
        sync_document_epoch(
            self.core.document_epoch,
            &mut self.seen_document_epoch,
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &mut self.loop_confirmation_pending,
            &mut self.clip_settings_error,
            &mut self.clip_settings_window_open,
            &mut self.convert_dialog,
            &mut self.document_switch_error,
        )
    }

    /// Drain commands queued by the MCP server for this live session, then run
    /// the document-epoch branch. This is exactly what a GUI frame does before
    /// drawing; `SdrApp::ui` calls it, and tests drive it on a constructed app
    /// because building an eframe/wgpu frame needs a window and display.
    fn pump_document_commands(&mut self) -> bool {
        if let Some(receiver) = &self.command_receiver {
            drain_commands(receiver, &mut self.core);
        }
        let reset = self.sync_document_epoch();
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
        let mut target_bin_width_hz = current.spectrogram.target_bin_width_hz;
        let mut averaging_count = current.spectrogram.averaging_count;
        let mut latency_seconds = current.processing_batch_target_ms * 1e-3;
        let mut spectrogram_changed = false;
        let mut latency_changed = false;
        let mut open = self.preferences_window_open;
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
                });

                ui.separator();
                ui.heading("Latency");
                ui.label(
                    "Approximate IQ span per batch for the independent processor and \
                     spectrogram streams. Batch boundaries quantize to each stream's FFT; \
                     larger targets reduce submission and readback overhead at the cost of \
                     latency and per-batch GPU memory. Signal quality is unchanged.",
                );
                let response = ui.add(sdr::ui::duration_drag_value(
                    &mut latency_seconds,
                    sdr::preferences::MIN_PROCESSING_BATCH_TARGET_MS * 1e-3
                        ..=sdr::preferences::MAX_PROCESSING_BATCH_TARGET_MS * 1e-3,
                    Some(2),
                ));
                latency_changed |= response.changed();
            });
        self.preferences_window_open = open;

        if !spectrogram_changed && !latency_changed {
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
        if let Err(error) = self.core.set_preferences(updated) {
            log::warn!("failed to apply preferences: {error:?}");
        }
    }

    /// Sum the working-set and retained-row deltas of a candidate settings
    /// change over every selected clip. Each clip keeps its own sample rate.
    fn selection_memory_delta(
        &self,
        selection: &BTreeSet<ClipId>,
        candidate_fft_size: Option<usize>,
        candidate_averaging_count: Option<usize>,
    ) -> SpectrogramMemoryDelta {
        let mut total = SpectrogramMemoryDelta::default();
        for clip_id in selection {
            let Some(clip) = self.core.document.document.clips.get(clip_id) else {
                continue;
            };
            let current_fft = clip.descriptor.fft_size;
            let current_averaging = clip.descriptor.averaging_count;
            let allocated_segments = self
                .document_graphics
                .clips
                .get(clip_id)
                .map_or(0, |graphics| graphics.allocated_segments());
            let delta = sdr::spectrogram_config::memory_delta(
                current_fft,
                current_averaging,
                candidate_fft_size.unwrap_or(current_fft),
                candidate_averaging_count.unwrap_or(current_averaging),
                clip.descriptor.sample_rate,
                allocated_segments,
            );
            total.tile_bytes = total.tile_bytes.saturating_add(delta.tile_bytes);
            total.working_bytes = total.working_bytes.saturating_add(delta.working_bytes);
            total.steady_bytes_per_second = total
                .steady_bytes_per_second
                .saturating_add(delta.steady_bytes_per_second);
        }
        total
    }

    /// Sample rate of the only selected clip, when exactly one is selected.
    fn single_selected_sample_rate(&self) -> Option<f64> {
        if self.document_graphics.selected.len() != 1 {
            return None;
        }
        let clip_id = self.document_graphics.selected.iter().next()?;
        self.core
            .document
            .document
            .clips
            .get(clip_id)
            .map(|clip| clip.descriptor.sample_rate)
    }

    /// Bin width (`sample_rate / fft_size`) range across the selection for a
    /// candidate FFT size. `None` when no selected clip has a usable rate.
    fn selection_bin_width_range(
        &self,
        selection: &BTreeSet<ClipId>,
        fft_size: usize,
    ) -> Option<(f64, f64)> {
        if fft_size == 0 {
            return None;
        }
        self.selected_value_range(selection, |clip| {
            let sample_rate = clip.descriptor.sample_rate;
            (sample_rate.is_finite() && sample_rate > 0.0).then_some(sample_rate / fft_size as f64)
        })
    }

    /// Row duration (`count * (fft_size / 2) / sample_rate`) range across the
    /// selection for a candidate averaging count. Each clip contributes with
    /// its own FFT size and sample rate.
    fn selection_row_duration_range(
        &self,
        selection: &BTreeSet<ClipId>,
        averaging_count: usize,
    ) -> Option<(f64, f64)> {
        if averaging_count == 0 {
            return None;
        }
        self.selected_value_range(selection, |clip| {
            let sample_rate = clip.descriptor.sample_rate;
            (sample_rate.is_finite() && sample_rate > 0.0).then_some(
                averaging_count as f64 * (clip.descriptor.fft_size / 2) as f64 / sample_rate,
            )
        })
    }

    /// Min/max of `value` over the selected clips that produce one.
    fn selected_value_range(
        &self,
        selection: &BTreeSet<ClipId>,
        value: impl Fn(&sdr::document::Clip) -> Option<f64>,
    ) -> Option<(f64, f64)> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut found = false;
        for clip_id in selection {
            let Some(clip) = self.core.document.document.clips.get(clip_id) else {
                continue;
            };
            let Some(value) = value(clip) else {
                continue;
            };
            min = min.min(value);
            max = max.max(value);
            found = true;
        }
        found.then_some((min, max))
    }

    /// Compact overall document spectrogram memory for the persistent bottom
    /// status bar.
    fn document_memory_status_ui(&self, ui: &mut egui::Ui) {
        let memory = self.document_graphics.document_memory_usage().0;
        ui.horizontal(|ui| {
            ui.label(format!(
                "Spectrogram GPU memory: {}",
                format_megabytes(memory.total_bytes()),
            ));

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

    /// Per-selected-clip rebuild progress for the clip settings editor. The
    /// previous tiles keep rendering until each clip finishes.
    fn selection_rebuild_ui(&self, ui: &mut egui::Ui) {
        let selection = &self.document_graphics.selected;
        let progress: Vec<_> = self
            .document_graphics
            .rebuild_progress()
            .into_iter()
            .filter(|progress| selection.contains(&progress.clip_id))
            .collect();
        if progress.is_empty() {
            return;
        }
        ui.label(egui::RichText::new("Rebuilding").strong());
        for progress in progress {
            let name = self
                .core
                .document
                .document
                .clips
                .get(&progress.clip_id)
                .map(|clip| clip.descriptor.name.clone())
                .unwrap_or_else(|| format!("Clip {}", progress.clip_id));
            ui.label(format!(
                "{name}: {} of {} chunks ({}%)",
                progress.processed,
                progress.total,
                progress.percent(),
            ));
        }
    }

    /// Selected-clip spectrogram memory for the clip settings editor. Overall
    /// document memory is shown in the bottom status bar instead.
    fn selection_memory_ui(&self, ui: &mut egui::Ui) {
        if !self.document_graphics.selected.is_empty() {
            let (selection_memory, selection_rate) =
                self.document_graphics.selection_memory_usage();
            ui.label(egui::RichText::new("Spectrogram GPU memory").strong());
            ui.label(format!(
                "Selected: {} allocated, {}/s retained rows",
                format_megabytes(selection_memory.total_bytes()),
                format_megabytes_per_second(selection_rate),
            ))
            .on_hover_text(SPECTROGRAM_MEMORY_BASIS);
            if let Some(sample_rate) = self.single_selected_sample_rate() {
                if sample_rate > 0.0 {
                    let per_msps = selection_rate as f64 / 1e6 / (sample_rate / 1e6);
                    ui.label(format!("  {per_msps:.2} MB/s per MSPS"));
                }
            }
        }
    }

    /// Per-clip spectrogram override editor for the current selection.
    /// Changes apply immediately to every selected clip; a device-limit
    /// violation leaves all selected clips at their previous settings.
    fn clip_settings_ui(&mut self, ui: &mut egui::Ui, max_storage_buffer_binding_size: u64) {
        ui.add_space(8.0);
        ui.heading("Clip settings");
        self.selection_memory_ui(ui);
        self.selection_rebuild_ui(ui);
        ui.separator();

        let selection = self.document_graphics.selected.clone();
        let clips: Vec<(usize, usize, usize)> = selection
            .iter()
            .filter_map(|clip_id| {
                self.core.document.document.clips.get(clip_id).map(|clip| {
                    (
                        *clip_id,
                        clip.descriptor.fft_size,
                        clip.descriptor.averaging_count,
                    )
                })
            })
            .collect();

        if clips.is_empty() {
            ui.label("Select one or more clips to edit their spectrogram settings.");
            return;
        }

        let common_fft = clips[0].1;
        let fft_mixed = clips.iter().any(|(_, fft, _)| *fft != common_fft);
        let common_averaging = clips[0].2;
        let averaging_mixed = clips
            .iter()
            .any(|(_, _, averaging)| *averaging != common_averaging);

        ui.label(format!(
            "{} clip{} selected; changes apply to all of them.",
            clips.len(),
            if clips.len() == 1 { "" } else { "s" }
        ));

        let mut requested_fft = None;
        let mut requested_averaging = None;

        ui.horizontal(|ui| {
            ui.label("FFT size (bins):");
            let mut chosen = if fft_mixed { 0 } else { common_fft };
            egui::ComboBox::from_id_salt("clip_settings_fft_size")
                .selected_text(if fft_mixed {
                    "Mixed".to_string()
                } else {
                    format!("{common_fft} bins")
                })
                .show_ui(ui, |ui| {
                    for size in
                        sdr::spectrogram_config::fft_size_options(max_storage_buffer_binding_size)
                    {
                        let delta = self.selection_memory_delta(&selection, Some(size), None);
                        let width = self.selection_bin_width_range(&selection, size);
                        let label = format_option_label(
                            &format!("{size} bins"),
                            &format_frequency_range(width),
                            delta,
                        );
                        let response = ui.selectable_value(&mut chosen, size, label);
                        let clicked = response.clicked();
                        response.on_hover_text(format!("Change: {}", format_memory_delta(delta)));
                        if clicked {
                            requested_fft = Some(size);
                        }
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.label("Averaging count:");
            let mut chosen = common_averaging.max(1);
            egui::ComboBox::from_id_salt("clip_settings_averaging_count")
                .selected_text(if averaging_mixed {
                    "Mixed".to_string()
                } else {
                    format!("{common_averaging} frames")
                })
                .show_ui(ui, |ui| {
                    let options = sdr::spectrogram_config::averaging_count_options(
                        clips.iter().map(|(_, _, averaging)| *averaging),
                    );
                    for count in options {
                        let delta = self.selection_memory_delta(&selection, None, Some(count));
                        let duration = self.selection_row_duration_range(&selection, count);
                        let label = format_option_label(
                            &format!("{count} frames"),
                            &format_duration_range(duration),
                            delta,
                        );
                        let response = ui.selectable_value(&mut chosen, count, label);
                        let clicked = response.clicked();
                        response.on_hover_text(format!("Change: {}", format_memory_delta(delta)));
                        if clicked {
                            requested_averaging = Some(count);
                        }
                    }
                });
        });

        let reset_to_default = ui
            .button("Reset to default")
            .on_hover_text(
                "Re-resolve both values from the current default targets at each \
                 clip's sample rate.",
            )
            .clicked();

        if reset_to_default || requested_fft.is_some() || requested_averaging.is_some() {
            let (_applied_any, error) = apply_clip_settings_edits(
                &mut self.core,
                &selection,
                reset_to_default,
                requested_fft,
                requested_averaging,
                max_storage_buffer_binding_size,
            );
            self.clip_settings_error = error;
        }

        if let Some(error) = &self.clip_settings_error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
    }

    /// Modal-safe canvas overlay for the per-clip spectrogram settings editor.
    /// A single `bool` guarantees at most one instance. Closing the window does
    /// not touch the document. The position defaults to the canvas centre (the
    /// window is constrained to the screen and stays movable once shown).
    fn clip_settings_window(&mut self, ctx: &egui::Context, max_storage_buffer_binding_size: u64) {
        if !self.clip_settings_window_open {
            return;
        }
        let mut open = true;
        egui::Window::new("Clip spectrogram settings")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .default_pos(ctx.content_rect().center() - egui::vec2(180.0, 140.0))
            .show(ctx, |ui| {
                self.clip_settings_ui(ui, max_storage_buffer_binding_size);
            });
        self.clip_settings_window_open = open;
    }

    fn open_convert_dialog(&mut self, prefill: ConvertPrefill) {
        let Some(clip) = self.core.document.document.clips.get(&prefill.clip_id) else {
            return;
        };
        let stft_size = clip.descriptor.fft_size.max(4);
        self.convert_dialog = Some(ConvertDialogState {
            clip_id: prefill.clip_id,
            time_start: prefill.time_start,
            time_end: prefill.time_end,
            frequency_low: prefill.frequency_low,
            frequency_high: prefill.frequency_high,
            stft_size,
            datatype: ConvertDatatype::F32,
            full_scale: 32768.0,
            keep_original: true,
            error: None,
        });
    }

    fn convert_dialog_window(&mut self, ctx: &egui::Context, max_storage_buffer_binding_size: u64) {
        let Some(mut dialog) = self.convert_dialog.take() else {
            return;
        };
        let Some((clip_name, sample_rate)) = self
            .core
            .document
            .document
            .clips
            .get(&dialog.clip_id)
            .map(|clip| (clip.descriptor.name.clone(), clip.descriptor.sample_rate))
        else {
            return;
        };
        let mut open = true;
        let mut submit = false;
        let mut cancel = false;
        egui::Window::new("Convert clip")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .default_pos(ctx.content_rect().center() - egui::vec2(190.0, 170.0))
            .show(ctx, |ui| {
                ui.label(format!("Convert {clip_name}"));
                ui.separator();
                ui.label("Time range (blank = any):");
                ui.horizontal(|ui| {
                    ui.label("Start");
                    ui.add(sdr::ui::optional_time_drag_value(
                        &mut dialog.time_start,
                        -1.0e9..=1.0e9,
                        None,
                        "none",
                    ));
                    ui.label("End");
                    ui.add(sdr::ui::optional_time_drag_value(
                        &mut dialog.time_end,
                        -1.0e9..=1.0e9,
                        None,
                        "none",
                    ));
                });
                ui.label("Frequency range (blank = any):");
                ui.horizontal(|ui| {
                    ui.label("Low");
                    ui.add(sdr::ui::optional_frequency_drag_value(
                        &mut dialog.frequency_low,
                        0.0..=1.0e12,
                        None,
                        "none",
                    ));
                    ui.label("High");
                    ui.add(sdr::ui::optional_frequency_drag_value(
                        &mut dialog.frequency_high,
                        0.0..=1.0e12,
                        None,
                        "none",
                    ));
                });
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("STFT size:");
                    let mut options =
                        sdr::spectrogram_config::fft_size_options(max_storage_buffer_binding_size);
                    if !options.contains(&dialog.stft_size) {
                        options.push(dialog.stft_size);
                        options.sort_unstable();
                    }
                    egui::ComboBox::from_id_salt("convert_stft_size")
                        .selected_text(format!("{} bins", dialog.stft_size))
                        .show_ui(ui, |ui| {
                            for size in options {
                                ui.selectable_value(
                                    &mut dialog.stft_size,
                                    size,
                                    format!("{size} bins"),
                                );
                            }
                        });
                });
                if sample_rate > 0.0 && dialog.stft_size > 0 {
                    let bin_width = sample_rate / dialog.stft_size as f64;
                    let time_step = dialog.stft_size as f64 / (2.0 * sample_rate);
                    ui.small(format!(
                        "Resolution: {bin_width:.1} Hz, {:.3} ms time step",
                        time_step * 1e3
                    ));
                }
                ui.horizontal(|ui| {
                    ui.label("Datatype:");
                    egui::ComboBox::from_id_salt("convert_datatype")
                        .selected_text(dialog.datatype.label())
                        .show_ui(ui, |ui| {
                            for datatype in [
                                ConvertDatatype::I8,
                                ConvertDatatype::I16,
                                ConvertDatatype::F32,
                            ] {
                                ui.selectable_value(
                                    &mut dialog.datatype,
                                    datatype,
                                    datatype.label(),
                                );
                            }
                        });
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
                ui.checkbox(&mut dialog.keep_original, "Retain original clip");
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
        if !open || cancel {
            return;
        }
        if !submit {
            self.convert_dialog = Some(dialog);
            return;
        }
        if !dialog.full_scale.is_finite() || dialog.full_scale <= 0.0 {
            dialog.error = Some("Full scale must be a finite positive number.".to_string());
            self.convert_dialog = Some(dialog);
            return;
        }
        let output_format = dialog.datatype.output_format(dialog.full_scale);
        let command = CoreCommand::DocumentConvertClip {
            clip_id: dialog.clip_id,
            time_start: dialog.time_start,
            time_end: dialog.time_end,
            frequency_low: dialog.frequency_low,
            frequency_high: dialog.frequency_high,
            stft_size: Some(dialog.stft_size),
            output_format: Some(output_format),
            full_scale: match dialog.datatype {
                ConvertDatatype::I16 => Some(dialog.full_scale),
                _ => None,
            },
            keep_original: dialog.keep_original,
            generation: None,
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
                self.convert_dialog = Some(dialog);
            }
        }
    }
}

/// Apply the clip-settings editor's requested mutations and bump the document
/// generation exactly once when at least one clip actually changed.
///
/// All three actions (Reset to default and the two explicit edits) share this
/// path so none can change the document without invalidating an MCP client's
/// earlier generation. Returns whether anything changed and the last error to
/// display.
fn apply_clip_settings_edits(
    core: &mut Core,
    selection: &BTreeSet<ClipId>,
    reset_to_default: bool,
    requested_fft: Option<usize>,
    requested_averaging: Option<usize>,
    max_storage_buffer_binding_size: u64,
) -> (bool, Option<String>) {
    let before = core.document.document.clone();
    let mut changed_any = false;
    let mut error = None;

    if reset_to_default {
        match core
            .document
            .reset_selected_spectrogram_settings(selection, max_storage_buffer_binding_size)
        {
            Ok(changed) => changed_any |= changed,
            Err(action_error) => error = Some(action_error.to_string()),
        }
    }

    if let Some(fft_size) = requested_fft {
        match core.document.set_selected_fft_size(
            selection,
            fft_size,
            max_storage_buffer_binding_size,
        ) {
            Ok(changed) => changed_any |= changed,
            Err(action_error) => error = Some(action_error.to_string()),
        }
    }

    if let Some(averaging_count) = requested_averaging {
        match core.document.set_selected_averaging_count(
            selection,
            averaging_count,
            max_storage_buffer_binding_size,
        ) {
            Ok(changed) => changed_any |= changed,
            Err(action_error) => error = Some(action_error.to_string()),
        }
    }

    if changed_any {
        core.record_document_change(before);
    }

    (changed_any, error)
}

/// Apply widget-requested document edits through Core, focusing newly added
/// processors in the sidebar.
fn apply_document_edits(
    core: &mut Core,
    processor_graphics: &mut ProcessorGraphics,
    edits: Vec<DocumentEditIntent>,
) {
    for edit in edits {
        if let Some(processor_id) = core.apply_document_edit(edit) {
            processor_graphics.request_focus(processor_id);
        }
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
    Cut,
    Copy,
    Paste,
}

/// Apply a clip clipboard action to the current document and selection.
/// Returns whether the document changed. Copy is the only action that does not
/// mutate the document; it writes the clipboard's text form to the system
/// clipboard for pasting into text fields.
fn apply_clipboard_action(
    core: &mut Core,
    document_graphics: &mut DocumentGraphics,
    ctx: &egui::Context,
    action: ClipboardAction,
) -> bool {
    match action {
        ClipboardAction::Copy => {
            let copied = core.copy_selected_clips(&document_graphics.selected);
            if !copied.is_empty()
                && let Some(text) = core.clipboard.text()
            {
                ctx.copy_text(text.to_string());
            }
            false
        }
        ClipboardAction::Cut => {
            let changed = core.cut_selection(&mut document_graphics.selected);
            if changed && let Some(text) = core.clipboard.text() {
                ctx.copy_text(text.to_string());
            }
            changed
        }
        ClipboardAction::Paste => {
            let pasted = core.paste_at(core.playhead);
            if pasted.is_empty() {
                false
            } else {
                document_graphics.selected = pasted.iter().copied().collect();
                for clip_id in pasted {
                    document_graphics.bring_to_top(clip_id);
                }
                true
            }
        }
    }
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
) {
    if text_focus {
        return;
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
        return;
    }
    if undo {
        if matches!(core.undo_document(), Ok(true)) {
            prune_document_ui_state(core, document_graphics, processor_graphics);
        }
        return;
    }

    if copy {
        apply_clipboard_action(core, document_graphics, ctx, ClipboardAction::Copy);
    }
    if cut {
        apply_clipboard_action(core, document_graphics, ctx, ClipboardAction::Cut);
    }
    for text in pasted_texts {
        if core.clipboard.matches_text(&text) {
            apply_clipboard_action(core, document_graphics, ctx, ClipboardAction::Paste);
        } else if !core.clipboard.is_empty() {
            // The system clipboard now holds unrelated text; the clip payload
            // is stale and must not be pasted over it.
            core.clipboard.clear();
        }
    }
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

/// Accounting basis shown in the clip editor's spectrogram-memory tooltip.
///
/// The numbers are a lower bound: they count allocated waterfall tiles, the
/// per-clip working buffers, and the wgpu-sdr processor's window/twiddle/state
/// buffers. Pipelines, bind groups, shaders, textures, the waterfall renderer,
/// and every other application GPU resource are excluded.
const SPECTROGRAM_MEMORY_BASIS: &str = "Lower bound: counts allocated waterfall tiles, per-clip working buffers, \
     and wgpu-sdr window/twiddle/state. Excludes pipelines, bind groups, \
     shaders, textures, the waterfall renderer, and other app GPU resources.";

/// Decimal megabytes (1 MB = 1,000,000 bytes), matching the units used by the
/// spectrogram memory targets.
fn format_megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

fn format_megabytes_per_second(bytes_per_second: u64) -> String {
    format!("{:.2} MB/s", bytes_per_second as f64 / 1e6)
}

fn format_signed_megabytes(delta: i64) -> String {
    format!("{:+.1} MB", delta as f64 / 1e6)
}

fn format_signed_megabytes_per_second(delta: i64) -> String {
    format!("{:+.2} MB/s", delta as f64 / 1e6)
}

/// One-line pre-apply estimate: allocated tiles, working set, and retained
/// rows per second. Tile bytes assume the retained segment count survives the
/// rebuild, scaled by the averaging change.
fn format_memory_delta(delta: SpectrogramMemoryDelta) -> String {
    format!(
        "tiles {}, working set {}, retained rows {}/s",
        format_signed_megabytes(delta.tile_bytes),
        format_signed_megabytes(delta.working_bytes),
        format_signed_megabytes_per_second(delta.steady_bytes_per_second),
    )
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

/// Compact allocated-memory delta: allocated tiles plus working set, one
/// decimal MB. The retained-row rate stays in the tooltip.
fn format_compact_memory_delta(delta: SpectrogramMemoryDelta) -> String {
    let bytes = delta.tile_bytes.saturating_add(delta.working_bytes);
    if bytes == 0 {
        "0 MB".to_string()
    } else {
        format_signed_megabytes(bytes)
    }
}

/// Shared option label so the FFT and averaging menus agree on units and
/// delta formatting.
fn format_option_label(lead: &str, middle: &str, delta: SpectrogramMemoryDelta) -> String {
    format!("{lead} / {middle} / {}", format_compact_memory_delta(delta))
}

impl eframe::App for SdrApp {
    fn on_exit(&mut self) {
        self.core.shutdown();
    }

    fn ui(&mut self, root_ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = root_ui.ctx().clone();
        // Request continuous repaints
        ctx.request_repaint();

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

        // Execute commands queued by the MCP server for this live session
        // before ticking, then run one core tick. A command may replace the
        // document; reset GUI state before drawing this frame's new document.
        self.pump_document_commands();
        let dt = self.core.tick();
        if let Some(prefill) = self.core.take_pending_convert_dialog() {
            self.open_convert_dialog(prefill);
        }

        if self.core.shutdown_requested {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.core.source.is_none() {
            return;
        }

        // Text fields own their clipboard and undo keys; only when no text edit
        // is focused do shortcuts target clips and the document.
        let text_focus_at_start = ctx.text_edit_focused();
        let focused_text_id = ctx.memory(|memory| memory.focused());
        handle_document_shortcuts(
            &mut self.core,
            &mut self.document_graphics,
            &mut self.processor_graphics,
            &ctx,
            text_focus_at_start,
        );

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
                    let (undo_enabled, redo_enabled, cut_enabled, copy_enabled, paste_enabled) =
                        if text_focus_at_start {
                            (true, true, true, true, true)
                        } else {
                            (
                                self.core.can_undo(),
                                self.core.can_redo(),
                                has_cuttable,
                                has_selection,
                                has_clipboard,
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
            if text_focus_at_start {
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
                            EditMenuAction::Undo | EditMenuAction::Redo => unreachable!(),
                        };
                        apply_clipboard_action(
                            &mut self.core,
                            &mut self.document_graphics,
                            &ctx,
                            clipboard_action,
                        );
                    }
                }
            }
        }

        // The GUI frontend is the only place that computes spectrogram tiles.
        // The core tick does not, so headless idling does no spectrogram work.
        // Menu undo/redo and clipboard actions have run by now, so graphics
        // sees the document that this frame will draw.
        self.document_graphics.process(&self.core.document.document);

        self.preferences_window(&ctx);

        let stream_meter_readings: Vec<(String, usize, Option<sdr::receive_meter::MeterReading>)> =
            self.core
                .last_active_streams
                .iter()
                .map(|(stream_id, descriptor)| {
                    (
                        descriptor.device_id.clone(),
                        descriptor.stream_index,
                        self.core
                            .receive_meter
                            .as_ref()
                            .and_then(|meter| meter.reading(*stream_id)),
                    )
                })
                .collect();

        let mut hardware_edits = Vec::new();
        egui::Panel::left("left_sidebar")
            .default_size(300.0)
            .frame(egui::Frame::side_top_panel(root_ui.style()).fill(egui::Color32::from_gray(40)))
            .show(root_ui, |ui| {
                ui.add_space(8.0);
                ui.heading("Hardware Control");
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
                                ui.push_id(device_id, |ui| {
                                    ui.label(format!("Device: {}", device_id));
                                    let mut device_active = device_params.active;
                                    if ui.checkbox(&mut device_active, "Active").changed() {
                                        hardware_edits.push(HardwareEditIntent::SetActive {
                                            device_id: Some(device_id.clone()),
                                            stream_index: None,
                                            active: device_active,
                                        });
                                    }

                                    if device_active {
                                        ui.separator();

                                        for (stream_index, stream) in
                                            device_params.rx_streams.iter().enumerate()
                                        {
                                            let mut stream_patch = HardwareStreamPatch::default();
                                            ui.collapsing(
                                                format!("RX Stream {}", stream_index),
                                                |ui| {
                                                    let mut stream_active = stream.active;
                                                    if ui
                                                        .checkbox(&mut stream_active, "Active")
                                                        .changed()
                                                    {
                                                        hardware_edits.push(
                                                            HardwareEditIntent::SetActive {
                                                                device_id: Some(
                                                                    device_id.clone(),
                                                                ),
                                                                stream_index: Some(stream_index),
                                                                active: stream_active,
                                                            },
                                                        );
                                                    }

                                                    let native_format =
                                                        stream.native_sample_format;
                                                    let mut selected_format = stream
                                                        .sample_format
                                                        .or(native_format)
                                                        .unwrap_or(IqSampleFormat::F32);
                                                    let original_format = selected_format;
                                                    let mut format_choices =
                                                        if stream.available_sample_formats.is_empty() {
                                                            vec![
                                                                IqSampleFormat::I8,
                                                                IqSampleFormat::I16,
                                                                IqSampleFormat::F32,
                                                            ]
                                                        } else {
                                                            stream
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
                                                        .selected_text(format!(
                                                            "{}{}",
                                                            selected_format.as_str(),
                                                            if Some(selected_format) == native_format {
                                                                " (native)"
                                                            } else {
                                                                ""
                                                            }
                                                        ))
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
                                                                    stream.native_sample_format,
                                                                    stream.native_full_scale,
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
                                                    if let Some(native) = native_format {
                                                        ui.small(format!(
                                                            "Native format: {}",
                                                            native.as_str()
                                                        ));
                                                    }

                                                    let frequency_range =
                                                        stream.frequency_min..=stream.frequency_max;
                                                    let sample_rate_range = stream.sample_rate_min
                                                        ..=stream.sample_rate_max;
                                                    let bandwidth_range =
                                                        stream.bandwidth_min..=stream.bandwidth_max;

                                                    if let Some(frequency) = stream.frequency {
                                                        let mut frequency = frequency;
                                                        ui.horizontal(|ui| {
                                                            let slider_changed = ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut frequency,
                                                                        frequency_range.clone(),
                                                                    )
                                                                    .text("Frequency (Hz)"),
                                                                )
                                                                .changed();
                                                            let drag_changed = ui
                                                                .add(sdr::ui::frequency_drag_value(
                                                                    &mut frequency,
                                                                    frequency_range,
                                                                    None,
                                                                ))
                                                                .changed();
                                                            if slider_changed || drag_changed {
                                                                stream_patch.frequency =
                                                                    Some(frequency);
                                                            }
                                                        });
                                                        ui.label(sdr::format::format_freq_fixed(
                                                            frequency, 3,
                                                        ));
                                                    }

                                                    if let Some(sample_rate) = stream.sample_rate {
                                                        let mut sample_rate = sample_rate;
                                                        ui.horizontal(|ui| {
                                                            let slider_changed = ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut sample_rate,
                                                                        sample_rate_range.clone(),
                                                                    )
                                                                    .text("Sample Rate (Hz)")
                                                                    .logarithmic(true),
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
                                                        ui.label(format!(
                                                            "{:.3} Msps",
                                                            sample_rate / 1e6
                                                        ));
                                                    }

                                                    if let Some(bandwidth) = stream.bandwidth {
                                                        let mut bandwidth = bandwidth;
                                                        ui.horizontal(|ui| {
                                                            let slider_changed = ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut bandwidth,
                                                                        bandwidth_range.clone(),
                                                                    )
                                                                    .text("Bandwidth (Hz)")
                                                                    .logarithmic(true),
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
                                                        ui.label(sdr::format::format_freq_fixed(
                                                            bandwidth, 3,
                                                        ));
                                                    }

                                                    // Gain controls
                                                    if !stream.gains.is_empty() {
                                                        ui.separator();
                                                        ui.label("Gains:");

                                                        let mut gain_names: Vec<String> =
                                                            stream.gains.keys().cloned().collect();
                                                        gain_names.sort();

                                                        for gain_name in gain_names {
                                                            let gain = stream
                                                                .gains
                                                                .get(&gain_name)
                                                                .unwrap();
                                                            let mut gain_value = gain.value;
                                                            if ui
                                                                .add(
                                                                    egui::Slider::new(
                                                                        &mut gain_value,
                                                                        gain.min..=gain.max,
                                                                    )
                                                                    .text(&gain_name),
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
                                                },
                                            );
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
        apply_hardware_edits(&mut self.core, hardware_edits);

        egui::Panel::right("right_sidebar")
            .default_size(450.0)
            .frame(egui::Frame::side_top_panel(root_ui.style()).fill(egui::Color32::from_gray(40)))
            .show(root_ui, |ui| {
                let Self {
                    core,
                    processor_graphics,
                    ..
                } = self;
                let document_epoch = core.document_epoch;
                let continuous_start_time = core.loop_enabled.then_some(core.playhead);
                let edits = {
                    let Core {
                        document, analysis, ..
                    } = core;
                    let analysis = analysis.as_mut().expect("GUI core has analysis");
                    processor_graphics.ui(
                        ui,
                        document,
                        analysis,
                        dt,
                        document_epoch,
                        continuous_start_time,
                    )
                };
                apply_document_edits(core, processor_graphics, edits);
            });

        egui::Panel::bottom("status_bar").show(root_ui, |ui| {
            self.document_memory_status_ui(ui);
        });

        let mut pending_convert = None;
        egui::CentralPanel::default().show(root_ui, |ui| {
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
                            self.core.playhead = time;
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
                            self.core.playhead = time;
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
                            // Starting new recording from None
                            if self.core.loop_enabled
                                && !self.core.document.document.clips.is_empty()
                            {
                                // Show confirmation modal only if document has clips
                                self.loop_confirmation_pending = Some(PendingLoopAction::Record);
                            } else {
                                let recording_id = self.core.start_recording();
                                self.core.playback_state = Some(PlaybackState {
                                    r#loop: self.core.loop_enabled,
                                    action: PlaybackAction::Record(recording_id),
                                });
                            }
                        }
                        Some(state) => {
                            let next = match &state.action {
                                PlaybackAction::Play => {
                                    let recording_id = self.core.start_recording();
                                    Some(PlaybackState {
                                        r#loop: state.r#loop,
                                        action: PlaybackAction::PlayAndRecord(recording_id),
                                    })
                                }
                                PlaybackAction::Record(_) => {
                                    self.core.loop_enabled = false;
                                    None
                                }
                                PlaybackAction::PlayAndRecord(_) => Some(PlaybackState {
                                    r#loop: state.r#loop,
                                    action: PlaybackAction::Play,
                                }),
                            };
                            self.core.playback_state = next;
                        }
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
                            // Starting new playback from None
                            if self.core.loop_enabled
                                && !self.core.document.document.clips.is_empty()
                            {
                                // Show confirmation modal only if document has clips
                                self.loop_confirmation_pending = Some(PendingLoopAction::Play);
                            } else {
                                self.core.playback_state = Some(PlaybackState {
                                    r#loop: self.core.loop_enabled,
                                    action: PlaybackAction::Play,
                                });
                            }
                        }
                        Some(state) => {
                            let next = match &state.action {
                                PlaybackAction::Play => {
                                    self.core.loop_enabled = false;
                                    None
                                }
                                PlaybackAction::Record(id) => Some(PlaybackState {
                                    r#loop: state.r#loop,
                                    action: PlaybackAction::PlayAndRecord(id.clone()),
                                }),
                                PlaybackAction::PlayAndRecord(id) => Some(PlaybackState {
                                    r#loop: state.r#loop,
                                    action: PlaybackAction::Record(id.clone()),
                                }),
                            };
                            self.core.playback_state = next;
                        }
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
                clip_settings_window_open,
                ..
            } = self;
            let canvas_output = {
                let Core {
                    viewport,
                    document,
                    analysis,
                    playhead,
                    hardware_params,
                    document_epoch,
                    loop_enabled,
                    clipboard,
                    ..
                } = core;
                let analysis = analysis.as_mut().expect("GUI core has analysis");
                let clipboard_has_clips = !clipboard.is_empty();
                let continuous_start_time = loop_enabled.then_some(*playhead);
                sdr::ui::canvas::ui(
                    ui,
                    viewport,
                    document,
                    document_graphics,
                    analysis,
                    playhead,
                    dt,
                    hardware_params,
                    bands_info,
                    channels,
                    playback_enabled,
                    loop_active,
                    scroll_to_playhead,
                    processor_graphics,
                    *document_epoch,
                    clipboard_has_clips,
                    continuous_start_time,
                )
            };
            core.note_viewport_canvas_size(
                canvas_output.figure_size.x,
                canvas_output.figure_size.y,
            );
            apply_document_edits(core, processor_graphics, canvas_output.document_edits);
            apply_hardware_edits(core, canvas_output.hardware_edits);
            if canvas_output.delete_selected_clips {
                core.delete_selected_clips(&mut document_graphics.selected);
            }
            if let Some(action) = canvas_output.clipboard_action {
                apply_clipboard_action(core, document_graphics, &ctx, action);
            }
            if canvas_output.open_clip_settings {
                *clip_settings_window_open = true;
            }
            if let Some(prefill) = canvas_output.open_convert {
                pending_convert = Some(prefill);
            }
        });

        if let Some(prefill) = pending_convert {
            self.open_convert_dialog(prefill);
        }

        // The clip settings overlay belongs to the canvas; show it after the
        // panel so it floats above the clip content.
        let max_storage_buffer_binding_size = wgpu_render_state
            .device
            .limits()
            .max_storage_buffer_binding_size;
        self.clip_settings_window(&ctx, max_storage_buffer_binding_size);
        self.convert_dialog_window(&ctx, max_storage_buffer_binding_size);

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
                                    self.core.playback_state = Some(PlaybackState {
                                        r#loop: true,
                                        action: PlaybackAction::Record(recording_id),
                                    });
                                    self.loop_confirmation_pending = None;
                                }
                                PendingLoopAction::Play => {
                                    // Clear document and reset playhead
                                    match self.core.new_document() {
                                        Ok(()) => {
                                            self.reset_document_ui();
                                            self.core.playhead = 0.0;
                                            self.core.playback_state = Some(PlaybackState {
                                                r#loop: true,
                                                action: PlaybackAction::Play,
                                            });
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
        self.core.convert_dialog_state = match &self.convert_dialog {
            None => serde_json::json!({ "open": false }),
            Some(dialog) => serde_json::json!({
                "open": true,
                "clip_id": dialog.clip_id,
                "time_start": dialog.time_start,
                "time_end": dialog.time_end,
                "frequency_low": dialog.frequency_low,
                "frequency_high": dialog.frequency_high,
                "stft_size": dialog.stft_size,
                "datatype": dialog.datatype.as_str(),
                "full_scale": dialog.full_scale,
                "keep_original": dialog.keep_original,
                "error": dialog.error,
            }),
        };
        reconcile_clipboard_output(&ctx, &mut self.core);
    }
}

/// Clear GUI state that is scoped to the active document. Kept as a free
/// function so the reset can be exercised without constructing the full app.
fn reset_gui_document_state(
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
    loop_confirmation_pending: &mut Option<PendingLoopAction>,
    clip_settings_error: &mut Option<String>,
    clip_settings_window_open: &mut bool,
    convert_dialog: &mut Option<ConvertDialogState>,
    document_switch_error: &mut Option<String>,
) {
    document_graphics.reset_document_state();
    *processor_graphics = ProcessorGraphics::new();
    *loop_confirmation_pending = None;
    *clip_settings_error = None;
    *clip_settings_window_open = false;
    *convert_dialog = None;
    *document_switch_error = None;
}

/// If the core advanced its document epoch since the GUI last reset, clear all
/// per-document GUI state. Returns whether a reset happened.
///
/// This is the real decision point used by `SdrApp::ui`; tests call it with a
/// core whose document was replaced through the command drain.
#[allow(clippy::too_many_arguments)]
fn sync_document_epoch(
    document_epoch: u64,
    seen_document_epoch: &mut u64,
    document_graphics: &mut DocumentGraphics,
    processor_graphics: &mut ProcessorGraphics,
    loop_confirmation_pending: &mut Option<PendingLoopAction>,
    clip_settings_error: &mut Option<String>,
    clip_settings_window_open: &mut bool,
    convert_dialog: &mut Option<ConvertDialogState>,
    document_switch_error: &mut Option<String>,
) -> bool {
    if *seen_document_epoch == document_epoch {
        return false;
    }
    *seen_document_epoch = document_epoch;
    reset_gui_document_state(
        document_graphics,
        processor_graphics,
        loop_confirmation_pending,
        clip_settings_error,
        clip_settings_window_open,
        convert_dialog,
        document_switch_error,
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdr::core::{Core, CoreCommand, CoreError, CoreHandle, drain_commands};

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
        sdr::document::ActiveDocument::new()
            .save_to_file(&path)
            .unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut core = Core::without_gpu(None);
        let seen_epoch = core.document_epoch;

        // Perform document_open through the same command loop the GUI drains.
        let call = std::thread::spawn(move || handle.call(CoreCommand::DocumentOpen { path }));
        while !call.is_finished() {
            drain_commands(&receiver, &mut core);
            std::thread::yield_now();
        }
        drain_commands(&receiver, &mut core);
        call.join().unwrap().unwrap();

        assert_ne!(core.document_epoch, seen_epoch);
        let mut document_graphics = DocumentGraphics::new();
        document_graphics.selected.insert(7);
        document_graphics.hovered.insert(9);
        document_graphics.draw_order.push(7);
        let mut processor_graphics = ProcessorGraphics::new();
        let mut loop_confirmation = Some(PendingLoopAction::Play);
        let mut clip_settings_error = Some("old error".to_string());
        let mut clip_settings_window_open = true;
        let mut convert_dialog = None;
        let mut document_switch_error = Some("old switch error".to_string());

        let mut seen_document_epoch = seen_epoch;
        assert!(sync_document_epoch(
            core.document_epoch,
            &mut seen_document_epoch,
            &mut document_graphics,
            &mut processor_graphics,
            &mut loop_confirmation,
            &mut clip_settings_error,
            &mut clip_settings_window_open,
            &mut convert_dialog,
            &mut document_switch_error,
        ));
        assert_eq!(seen_document_epoch, core.document_epoch);

        assert!(document_graphics.selected.is_empty());
        assert!(document_graphics.hovered.is_empty());
        assert!(document_graphics.draw_order.is_empty());
        assert!(loop_confirmation.is_none());
        assert!(clip_settings_error.is_none());
        assert!(!clip_settings_window_open);
        assert!(document_switch_error.is_none());

        // The same epoch must not reset again.
        assert!(!sync_document_epoch(
            core.document_epoch,
            &mut seen_document_epoch,
            &mut document_graphics,
            &mut processor_graphics,
            &mut loop_confirmation,
            &mut clip_settings_error,
            &mut clip_settings_window_open,
            &mut convert_dialog,
            &mut document_switch_error,
        ));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Build the real `SdrApp` without an eframe/wgpu frame. The GUI-owned
    /// fields are exactly what `SdrApp::new` builds; only the window-backed
    /// frame is absent, so tests can drive the real command/epoch branch.
    fn test_app(core: Core, command_receiver: Option<Receiver<CoreJob>>) -> SdrApp {
        const BANDS_JSON: &str = include_str!("../../bands.json");
        let bands_info: BandsInfo = serde_json::from_str(BANDS_JSON).unwrap();
        let seen_document_epoch = core.document_epoch;
        SdrApp {
            core,
            command_receiver,
            seen_document_epoch,
            document_graphics: DocumentGraphics::new(),
            processor_graphics: ProcessorGraphics::new(),
            bands_info,
            channels: ChannelPlanCatalog::system(),
            loop_confirmation_pending: None,
            preferences_window_open: false,
            clip_settings_error: None,
            clip_settings_window_open: false,
            convert_dialog: None,
            seen_selection_revision: 0,
            document_switch_error: None,
        }
    }

    /// The real `SdrApp` epoch branch (drain commands, compare the document
    /// epoch, reset every per-document GUI field) must fire when an MCP
    /// `document_open` replaces the document. This drives the same method
    /// `SdrApp::ui` calls; only constructing the eframe/wgpu frame is skipped,
    /// which needs a window and display.
    #[test]
    fn sdr_app_epoch_branch_resets_stale_gui_state_after_mcp_open() {
        let dir = std::env::temp_dir().join(format!(
            "sdr-gui-app-epoch-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("document.sdr");
        sdr::document::ActiveDocument::new()
            .save_to_file(&path)
            .unwrap();

        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut app = test_app(Core::without_gpu(None), Some(receiver));
        let seen_epoch = app.seen_document_epoch;

        // Seed every stale per-document field the reset must clear: a canvas
        // selection and draw order, a pending loop action, and an open
        // clip-settings overlay with its error.
        app.document_graphics.selected.insert(7);
        app.document_graphics.hovered.insert(9);
        app.document_graphics.draw_order.push(7);
        app.loop_confirmation_pending = Some(PendingLoopAction::Play);
        app.clip_settings_error = Some("old error".to_string());
        app.clip_settings_window_open = true;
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

        assert!(reset, "the app epoch branch never reset the GUI state");
        assert_ne!(app.core.document_epoch, seen_epoch);
        assert_eq!(app.seen_document_epoch, app.core.document_epoch);
        assert!(app.document_graphics.selected.is_empty());
        assert!(app.document_graphics.hovered.is_empty());
        assert!(app.document_graphics.draw_order.is_empty());
        assert!(app.loop_confirmation_pending.is_none());
        assert!(app.clip_settings_error.is_none());
        assert!(!app.clip_settings_window_open);
        assert!(app.document_switch_error.is_none());

        // A second frame on the same epoch must not reset again.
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
        core.document.document.clips.insert(
            clip_id,
            Arc::new(sdr::document::Clip {
                descriptor,
                chunks: sdr::chunked_deque::ChunkedDeque::new(),
            }),
        );
    }

    #[test]
    fn gui_reset_to_default_bumps_generation_before_mcp_writes() {
        let mut core = Core::without_gpu(None);
        insert_clip(&mut core, 0, clip_descriptor(4, 1));
        let selection = BTreeSet::from([0]);
        let generation = core.generation;

        // The GUI-facing helper performs the reset and the bump.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, u64::MAX);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.generation, generation + 1);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (8192, 8)
        );

        // A write carrying the pre-reset generation is now rejected.
        let stale = core.execute(CoreCommand::DocumentSetClipName {
            clip_id: 0,
            name: "Renamed".into(),
            generation: Some(generation),
        });
        assert!(matches!(stale, Err(CoreError::StaleDocument { .. })));

        // Resetting again resolves the same values, so nothing changes and the
        // generation must not advance.
        let generation = core.generation;
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, u64::MAX);
        assert!(!changed);
        assert!(error.is_none());
        assert_eq!(core.generation, generation);
    }

    #[test]
    fn gui_explicit_clip_settings_bump_generation_before_mcp_writes() {
        let mut core = Core::without_gpu(None);
        insert_clip(&mut core, 0, clip_descriptor(8192, 8));
        let selection = BTreeSet::from([0]);
        let generation = core.generation;

        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, false, Some(1024), None, u64::MAX);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.generation, generation + 1);

        let stale = core.execute(CoreCommand::DocumentDeleteClips {
            clip_ids: vec![0],
            generation: Some(generation),
        });
        assert!(matches!(stale, Err(CoreError::StaleDocument { .. })));

        // Re-applying the same value is a no-op and must not bump.
        let generation = core.generation;
        let (changed, _) =
            apply_clip_settings_edits(&mut core, &selection, false, Some(1024), None, u64::MAX);
        assert!(!changed);
        assert_eq!(core.generation, generation);
    }

    #[test]
    fn gui_reset_to_default_clamps_targets_like_creation() {
        let mut core = Core::without_gpu(None);
        let mut descriptor = clip_descriptor(4, 1);
        descriptor.sample_rate = 20e6;
        insert_clip(&mut core, 0, descriptor);
        core.document.spectrogram_targets = sdr::spectrogram_config::SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        let selection = BTreeSet::from([0]);
        let generation = core.generation;
        let limit = 128 * 1024 * 1024;

        // Before 0094 the unclamped resolver produced an over-device FFT and
        // the whole reset failed. The GUI helper must now apply the clamped
        // pair creation would use and bump the generation.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, limit);
        assert!(changed);
        assert!(error.is_none());
        assert_eq!(core.generation, generation + 1);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (131_072, 8)
        );
    }

    #[test]
    fn gui_reset_to_default_error_leaves_generation_unchanged() {
        let mut core = Core::without_gpu(None);
        let mut descriptor = clip_descriptor(4, 1);
        descriptor.sample_rate = 20e6;
        insert_clip(&mut core, 0, descriptor);
        core.document.spectrogram_targets = sdr::spectrogram_config::SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        let selection = BTreeSet::from([0]);
        let generation = core.generation;

        // A device that cannot fit even the minimum tile still errors, leaves
        // the clip untouched, and must not invalidate MCP generations.
        let (changed, error) =
            apply_clip_settings_edits(&mut core, &selection, true, None, None, 1023);
        assert!(!changed);
        assert!(error.is_some());
        assert_eq!(core.generation, generation);
        let clip = core.document.document.clips.get(&0).unwrap();
        assert_eq!(
            (clip.descriptor.fft_size, clip.descriptor.averaging_count),
            (4, 1)
        );
    }

    #[test]
    fn compact_delta_uses_allocated_total_with_sign_and_zero() {
        let positive = SpectrogramMemoryDelta {
            tile_bytes: 90_000_000,
            working_bytes: 10_000_000,
            steady_bytes_per_second: 0,
        };
        assert_eq!(format_compact_memory_delta(positive), "+100.0 MB");

        let negative = SpectrogramMemoryDelta {
            tile_bytes: -15_000_000,
            working_bytes: -5_000_000,
            steady_bytes_per_second: 0,
        };
        assert_eq!(format_compact_memory_delta(negative), "-20.0 MB");

        // The retained-row rate is not part of the compact allocated number.
        let rate_only = SpectrogramMemoryDelta {
            tile_bytes: 0,
            working_bytes: 0,
            steady_bytes_per_second: 5_000_000,
        };
        assert_eq!(format_compact_memory_delta(rate_only), "0 MB");
        assert_eq!(
            format_compact_memory_delta(SpectrogramMemoryDelta::default()),
            "0 MB"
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
            working_bytes: 0,
            steady_bytes_per_second: 0,
        };
        assert_eq!(
            format_option_label(
                "1024 bins",
                &format_frequency_range(Some((15e3, 15e3))),
                delta
            ),
            "1024 bins / 15 kHz / +100.0 MB"
        );
        assert_eq!(
            format_option_label("3 frames", &format_duration_range(Some((0.1, 0.1))), delta),
            "3 frames / 100 ms / +100.0 MB"
        );
    }
}
