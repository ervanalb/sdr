use crate::{
    clip_convert::ConvertPrefill,
    core::{DocumentEditIntent, DocumentView},
    document::{ClipId, Document, ProcessorId},
    format::format_freq_compact,
    processor::{ProcessorParameters, ProcessorUi, SpecificProcessorParameters},
    ui::{CLIP_NAME_BAR_HEIGHT, Viewport, optional_duration_drag_value, paint_elided_text},
    ui_glyphs,
};
use std::collections::{BTreeMap, BTreeSet};

type ProcessorInstanceId = usize;

/// Height of the processor band's header bar, in screen pixels. The bar is the
/// band's only drag target and matches the clip name bar's height.
const BAND_HEADER_HEIGHT: f32 = CLIP_NAME_BAR_HEIGHT;
/// Width of each explicit bandwidth-resize grip at the header's ends. Grips are
/// capped to a third of the header width so a short header still has a retune
/// region between them.
const BAND_HEADER_HANDLE_WIDTH: f32 = 14.0;
/// A bandwidth drag never commits a zero/negative width. The upper bound is
/// the clip's sample rate: wider target bands cannot be synthesized from that
/// clip's STFT without exceeding its bins.
const MIN_BANDWIDTH_HZ: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BandDragMode {
    /// Drag the header: move the center frequency, keep the width.
    Retune,
    /// Drag the header's left grip: change the width symmetrically about the
    /// center.
    ResizeTop,
    /// Drag the header's right grip: change the width symmetrically about the
    /// center.
    ResizeBottom,
}

impl BandDragMode {
    fn cursor(self) -> egui::CursorIcon {
        match self {
            BandDragMode::Retune => egui::CursorIcon::Grab,
            BandDragMode::ResizeTop | BandDragMode::ResizeBottom => {
                egui::CursorIcon::ResizeVertical
            }
        }
    }

    fn hint(self) -> &'static str {
        match self {
            BandDragMode::Retune => "drag the header to retune",
            BandDragMode::ResizeTop | BandDragMode::ResizeBottom => {
                "drag an end grip to resize bandwidth"
            }
        }
    }
}

/// A processor's target band, in document units (Hz).
#[derive(Clone, Copy, Debug, PartialEq)]
struct BandSpec {
    frequency: f64,
    bandwidth: f64,
}

/// The processor band selected on the canvas. The document ID is part of the
/// key so selection state never applies to a replaced document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProcessorSelection {
    processor_id: ProcessorId,
    document_id: u64,
}

/// What drawing a clip's processor overlays produced this frame.
pub struct ProcessorOverlayOutput {
    /// Whether an overlay edit committed a document change.
    pub changed: bool,
    /// Document edits requested by this frame's overlay interactions.
    pub edits: Vec<DocumentEditIntent>,
    /// Whether a primary press or click landed on a processor band.
    pub band_clicked: bool,
    /// Whether a processor band or its header is hovered or being dragged.
    pub band_hovered: bool,
    /// Drawn bands with their body and header responses and document-space
    /// region bounds, so the canvas can attach context-menu behavior to both.
    pub bands: Vec<ProcessorBandInteraction>,
}

/// Interaction handles and region bounds for one drawn processor band.
pub struct ProcessorBandInteraction {
    pub processor_id: ProcessorId,
    pub region: ConvertPrefill,
    pub body_response: egui::Response,
    pub header_response: Option<egui::Response>,
}

/// What drawing one processor band produced this frame.
struct BandDrawOutcome {
    changed: bool,
    band_clicked: bool,
    band_hovered: bool,
    body_response: egui::Response,
    header_response: Option<egui::Response>,
}

/// Screen rect of a processor band's header bar.
///
/// The bar sits just above the band's visible top edge and spans the visible
/// band width, so a clip that extends past the viewport keeps a header on
/// screen. When the band reaches the top of the figure, the bar is pinned to
/// the figure's top edge so it stays reachable.
fn band_header_rect(visible_band: egui::Rect, figure_rect: egui::Rect) -> egui::Rect {
    let top = (visible_band.top() - BAND_HEADER_HEIGHT).max(figure_rect.top());
    egui::Rect::from_min_size(
        egui::pos2(visible_band.left(), top),
        egui::vec2(visible_band.width(), BAND_HEADER_HEIGHT),
    )
    .intersect(figure_rect)
}

/// Keep a band header from covering the clip's name bar.
///
/// The clip name bar is registered after the processor overlay, so a press that
/// lands on an overlapping header would be routed to the band instead of
/// starting a clip drag. Shift the header above the name bar; when there is no
/// room there (the bar reaches the figure top), collapse the header to an empty
/// rect so the clip bar keeps the press. The band then has no reachable header
/// at that clip position, which is the conservative choice: clip dragging is
/// never lost, and the header still works wherever it does not overlap.
fn band_header_rect_avoiding_clip_bar(
    header: egui::Rect,
    clip_name_bar: Option<egui::Rect>,
    figure_rect: egui::Rect,
) -> egui::Rect {
    let Some(clip_name_bar) = clip_name_bar else {
        return header;
    };
    if !header.intersects(clip_name_bar) {
        return header;
    }
    let top = (clip_name_bar.top() - header.height()).max(figure_rect.top());
    let bottom = clip_name_bar.top().min(figure_rect.bottom());
    if bottom <= top {
        egui::Rect::NOTHING
    } else {
        egui::Rect::from_min_max(
            egui::pos2(header.left(), top),
            egui::pos2(header.right(), bottom),
        )
    }
}

/// Which drag a press inside a header starts. The center retunes; the end grips
/// resize bandwidth. A press outside the header starts nothing.
fn header_hit(pos: egui::Pos2, header_rect: egui::Rect) -> Option<BandDragMode> {
    if !header_rect.contains(pos) || header_rect.width() <= 0.0 {
        return None;
    }
    let grip = BAND_HEADER_HANDLE_WIDTH.min(header_rect.width() / 3.0);
    if pos.x <= header_rect.left() + grip {
        Some(BandDragMode::ResizeTop)
    } else if pos.x >= header_rect.right() - grip {
        Some(BandDragMode::ResizeBottom)
    } else {
        Some(BandDragMode::Retune)
    }
}

/// The drag a primary press starts, if any. A drag already in progress blocks a
/// second one; presses outside the header never start a band drag.
fn band_drag_start(
    press: egui::Pos2,
    header_rect: egui::Rect,
    drag_active: bool,
) -> Option<BandDragMode> {
    if drag_active {
        None
    } else {
        header_hit(press, header_rect)
    }
}

/// The band a drag would produce. Retuning moves only the center. Resizing
/// keeps the center fixed and changes the total width by twice the pointer's
/// frequency delta, so both edges move symmetrically.
///
/// The result is always finite: a bad delta leaves the original value intact.
/// Frequency is free (zero-padded processing supports out-of-clip targets);
/// bandwidth is clamped above zero and to `max_bandwidth`.
fn band_drag_preview(
    original: BandSpec,
    mode: BandDragMode,
    delta_hz: f64,
    max_bandwidth: f64,
) -> BandSpec {
    match mode {
        BandDragMode::Retune => {
            let frequency = original.frequency + delta_hz;
            BandSpec {
                frequency: if frequency.is_finite() {
                    frequency.max(0.0)
                } else {
                    original.frequency
                },
                bandwidth: original.bandwidth,
            }
        }
        BandDragMode::ResizeTop | BandDragMode::ResizeBottom => {
            let bandwidth = original.bandwidth + 2.0 * delta_hz;
            let max_bandwidth = max_bandwidth.max(MIN_BANDWIDTH_HZ);
            BandSpec {
                frequency: original.frequency,
                bandwidth: if bandwidth.is_finite() {
                    bandwidth.clamp(MIN_BANDWIDTH_HZ, max_bandwidth)
                } else {
                    original.bandwidth
                },
            }
        }
    }
}

/// An in-progress canvas band drag. It lives on `ProcessorGraphics` rather
/// than in egui temporary memory so a band drawn on several clips shares one
/// state; only the clip that owns the press commits it.
#[derive(Clone, Debug)]
struct ProcessorBandDrag {
    processor_id: ProcessorId,
    clip_id: ClipId,
    /// Document ID the drag started in; processor ids restart per document.
    document_id: u64,
    mode: BandDragMode,
    original: BandSpec,
    /// Pointer frequency where the primary press started.
    press_frequency: f64,
    preview: BandSpec,
    /// Upper bandwidth bound for this drag (the owning clip's sample rate).
    max_bandwidth: f64,
}

/// UI id for a processor's temporary egui data (name-edit buffer and Setup
/// flag). The document ID is part of the key so a replaced document never
/// reads the previous document's temporary edit state.
fn processor_ui_id(root: egui::Id, document_id: u64, processor_id: ProcessorId) -> egui::Id {
    root.with(("processor", document_id, processor_id))
}

struct ProcessorUiEntry {
    instance_id: ProcessorInstanceId,
    ui: Box<dyn ProcessorUi>,
}

#[derive(Clone, Copy, Debug)]
struct PendingPacketSelection {
    processor_id: ProcessorId,
    clip_id: ClipId,
    packet_id: usize,
}

pub struct ProcessorGraphics {
    uis: BTreeMap<ProcessorId, ProcessorUiEntry>,
    filter_enabled: bool,
    /// In-progress canvas band edit, if any.
    band_drag: Option<ProcessorBandDrag>,
    /// Processor band selected on the canvas, if any.
    selected: Option<ProcessorSelection>,
    /// Clip whose drawn copy of the selected band was interacted with.
    selected_clip: Option<ClipId>,
    /// Packet selection requested for a processor UI that has not drawn yet.
    pending_packet: Option<PendingPacketSelection>,
}

impl ProcessorGraphics {
    pub fn new() -> Self {
        ProcessorGraphics {
            uis: BTreeMap::new(),
            filter_enabled: false,
            band_drag: None,
            selected: None,
            selected_clip: None,
            pending_packet: None,
        }
    }

    /// Select a packet in a processor's history UI. The selection is applied
    /// immediately when the processor UI exists, otherwise it is applied when
    /// that processor next draws.
    pub fn select_packet(
        &mut self,
        histories: &BTreeMap<
            ProcessorId,
            (
                usize,
                std::sync::Arc<std::sync::Mutex<Box<dyn crate::processor::ProcessorHistory>>>,
            ),
        >,
        processor_id: ProcessorId,
        clip_id: ClipId,
        packet_id: usize,
    ) -> bool {
        self.pending_packet = Some(PendingPacketSelection {
            processor_id,
            clip_id,
            packet_id,
        });
        self.apply_pending_packet(histories)
    }

    fn apply_pending_packet(
        &mut self,
        histories: &BTreeMap<
            ProcessorId,
            (
                usize,
                std::sync::Arc<std::sync::Mutex<Box<dyn crate::processor::ProcessorHistory>>>,
            ),
        >,
    ) -> bool {
        let Some(pending) = self.pending_packet else {
            return false;
        };
        let Some((instance_id, handle)) = histories.get(&pending.processor_id) else {
            self.pending_packet = None;
            return false;
        };
        let Some(entry) = self.uis.get_mut(&pending.processor_id) else {
            return false;
        };
        if entry.instance_id != *instance_id {
            self.pending_packet = None;
            return false;
        }
        let mut guard = handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let selected = entry
            .ui
            .select_packet(&mut guard, pending.clip_id, pending.packet_id);
        self.pending_packet = None;
        selected
    }

    /// Clear the selected canvas band. Called when a click lands outside every
    /// processor band.
    pub fn clear_selection(&mut self) {
        self.selected = None;
        self.selected_clip = None;
    }

    /// Processor selected on the canvas for `document_id`, if any.
    pub fn selected_processor(&self, document_id: u64) -> Option<ProcessorId> {
        self.selected
            .filter(|selection| selection.document_id == document_id)
            .map(|selection| selection.processor_id)
    }

    /// Document-space region bounds of the selected processor band, if any.
    pub fn selected_region(&self, document: &Document) -> Option<ConvertPrefill> {
        let selection = self.selected?;
        let clip_id = self.selected_clip?;
        let parameters = &document.processors.get(&selection.processor_id)?.parameters;
        let clip = document.clips.get(&clip_id)?;
        if !parameters.enabled || !parameters.processes_clip(clip_id, &clip.descriptor) {
            return None;
        }
        let start_time = clip.descriptor.time(clip.chunks.start_index() as f64);
        let end_time = clip.descriptor.time(clip.chunks.end_index() as f64);
        let (frequency, bandwidth) = parameters.specific_parameters.band_center_bandwidth();
        if !frequency.is_finite() || !bandwidth.is_finite() || bandwidth <= 0.0 {
            return None;
        }
        let half_bandwidth = 0.5 * bandwidth;
        Some(ConvertPrefill {
            clip_id,
            time_start: Some(start_time.min(end_time)),
            time_end: Some(start_time.max(end_time)),
            frequency_low: Some(frequency - half_bandwidth),
            frequency_high: Some(frequency + half_bandwidth),
        })
    }

    /// Render the entire right sidebar with all processors.
    ///
    /// `document_id` scopes the per-processor temporary egui data so a
    /// document replacement never shows or applies the old document's pending
    /// name edit or Setup toggle.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        document: &DocumentView,
        dt: f64,
        document_id: u64,
        continuous_start_time: Option<f64>,
    ) -> Vec<DocumentEditIntent> {
        let mut edits = Vec::new();
        let mut pending_packet = self.pending_packet.take();
        ui.add_space(8.0);
        let processors_root_ui_id = ui.scope_id();

        // Header with "Processors" title and the add control
        ui.horizontal(|ui| {
            ui.heading("Processors");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let add_response =
                    ui.menu_button(format!("{} Add processor", ui_glyphs::ADD), |ui| {
                        for (type_name, create_fn) in SpecificProcessorParameters::available_types()
                        {
                            if ui.button(type_name).clicked() {
                                edits.push(DocumentEditIntent::AddProcessor {
                                    parameters: create_fn(),
                                    start_time: continuous_start_time,
                                    name: None,
                                });
                                ui.close();
                            }
                        }
                    });
                add_response.response.on_hover_text("Add processor");
            });
        });

        // Filter row with the enabled checkbox
        ui.horizontal(|ui| {
            ui.label("Filter:");
            ui.checkbox(&mut self.filter_enabled, "enabled");
        });

        ui.separator();

        if document.document.processors.is_empty() {
            ui.label("No processors. Use Add processor to create one.");
        }

        let clips = &document.document.clips;
        let histories = &document.histories;

        let mut active_processor_ids = BTreeSet::new();
        let mut remove_processor = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (processor_id, original_entry) in &document.document.processors {
                let original_parameters = &original_entry.parameters;
                let mut parameters = original_parameters.clone();
                let mut processor_changed = false;
                let id = processor_ui_id(processors_root_ui_id, document_id, *processor_id);
                let setup_id = id.with("processor_setup_open");
                let mut show_setup = ui.data(|d| d.get_temp::<bool>(setup_id).unwrap_or(false));

                // Apply "enabled" filter
                if !show_setup && self.filter_enabled && !parameters.enabled {
                    continue;
                }

                ui.push_id(id, |ui| {
                    egui::Frame::group(ui.style())
                        .fill(ui.visuals().window_fill)
                        .show(ui, |ui| {
                            // Header row with checkbox, name, setup toggle, and delete button
                            ui.allocate_ui_with_layout(
                                egui::vec2(ui.available_width(), 26.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    if ui.checkbox(&mut parameters.enabled, "").changed() {
                                        processor_changed = true;
                                    }

                                    let name_edit_id = id.with("processor_name_editing");
                                    let editing_name = ui.data(|d| {
                                        d.get_temp::<Option<String>>(name_edit_id).flatten()
                                    });

                                    if let Some(mut temp_name) = editing_name {
                                        // We're in edit mode
                                        let available_width =
                                            (ui.available_width() - 100.0).max(0.); // Leave space for Setup and X buttons
                                        let response = ui.add(
                                            egui::TextEdit::singleline(&mut temp_name)
                                                .desired_width(available_width),
                                        );

                                        let accept = ui.input(|i| i.key_pressed(egui::Key::Enter));
                                        let cancel = ui.input(|i| i.key_pressed(egui::Key::Escape))
                                            || response.lost_focus();

                                        if accept {
                                            let generated_title = parameters.generated_title();
                                            parameters.name = if temp_name.trim().is_empty()
                                                || temp_name == generated_title
                                            {
                                                String::new()
                                            } else {
                                                temp_name
                                            };
                                            processor_changed = true;
                                            ui.data_mut(|d| {
                                                d.insert_temp(name_edit_id, None::<String>)
                                            });
                                        } else if cancel {
                                            ui.data_mut(|d| {
                                                d.insert_temp(name_edit_id, None::<String>)
                                            });
                                        } else {
                                            // Update the temp value and request focus
                                            ui.data_mut(|d| {
                                                d.insert_temp(name_edit_id, Some(temp_name))
                                            });
                                            if !response.has_focus() {
                                                response.request_focus();
                                            }
                                        }
                                    } else {
                                        // Not editing - show as heading
                                        let display_title = parameters.display_title();
                                        let response = ui.heading(&display_title);
                                        if response.clicked() {
                                            ui.data_mut(|d| {
                                                d.insert_temp(
                                                    name_edit_id,
                                                    Some(display_title.clone()),
                                                )
                                            });
                                        }
                                    }

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .button(ui_glyphs::DELETE)
                                                .on_hover_text("Delete")
                                                .clicked()
                                            {
                                                remove_processor = Some(*processor_id);
                                            }

                                            ui.toggle_value(&mut show_setup, "Setup");
                                        },
                                    );
                                },
                            );

                            ui.data_mut(|d| d.insert_temp(setup_id, show_setup));

                            // Draw setup UI if toggle is on
                            if show_setup {
                                egui::Frame::new()
                                    .stroke(egui::Stroke::new(
                                        1.0,
                                        ui.visuals().widgets.noninteractive.bg_stroke.color,
                                    ))
                                    .inner_margin(egui::Margin::same(8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        // Clip association applies to every processor type.
                                        if clip_association_ui(ui, id, &mut parameters, clips) {
                                            processor_changed = true;
                                        }
                                        ui.separator();
                                        if parameters.specific_parameters.draw_setup(ui) {
                                            processor_changed = true;
                                        }
                                    });
                            }

                            // Draw history UI if processor is enabled and exists
                            if parameters.enabled
                                && let Some((instance_id, handle)) = histories.get(processor_id)
                            {
                                let mut guard = handle
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                let history = &mut *guard;
                                if !self.uis.contains_key(processor_id) {
                                    self.uis.insert(
                                        *processor_id,
                                        ProcessorUiEntry {
                                            instance_id: *instance_id,
                                            ui: history.new_ui(),
                                        },
                                    );
                                }
                                let entry =
                                    self.uis.get_mut(processor_id).expect("UI inserted above");
                                if entry.instance_id != *instance_id {
                                    entry.instance_id = *instance_id;
                                    entry.ui.on_processor_replaced();
                                }
                                if pending_packet
                                    .as_ref()
                                    .is_some_and(|pending| pending.processor_id == *processor_id)
                                {
                                    let pending = pending_packet.take();
                                    if let Some(pending) = pending {
                                        entry.ui.select_packet(
                                            history,
                                            pending.clip_id,
                                            pending.packet_id,
                                        );
                                    }
                                }
                                active_processor_ids.insert(*processor_id);
                                entry
                                    .ui
                                    .draw(history, ui, egui::Id::unique(processor_id), dt);
                            }
                        });
                });

                if processor_changed
                    && remove_processor != Some(*processor_id)
                    && parameters != *original_parameters
                {
                    edits.push(DocumentEditIntent::UpdateProcessor {
                        processor_id: *processor_id,
                        parameters,
                    });
                }
            }
        });

        if let Some(processor_id) = remove_processor {
            edits.push(DocumentEditIntent::RemoveProcessor { processor_id });
            active_processor_ids.remove(&processor_id);
        }

        // Clean up UIs for processors that are no longer active
        self.uis
            .retain(|processor_id, _| active_processor_ids.contains(processor_id));

        if let Some(pending) = pending_packet
            && document
                .document
                .processors
                .contains_key(&pending.processor_id)
        {
            self.pending_packet = Some(pending);
        }

        edits
    }

    /// Draw processor UI overlays on the canvas for a specific clip.
    ///
    /// The editable frequency band is drawn from the live
    /// `ProcessorParameters`, not from the (possibly stale) history, so a
    /// committed edit is visible immediately. A committed band edit is returned
    /// as a [`DocumentEditIntent`] for the application to apply through Core.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_clip(
        &mut self,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        dt: f64,
        clip_id: ClipId,
        clip_response: &mut egui::Response,
        clip_name_bar: Option<egui::Rect>,
        document: &Document,
        histories: &BTreeMap<
            ProcessorId,
            (
                usize,
                std::sync::Arc<std::sync::Mutex<Box<dyn crate::processor::ProcessorHistory>>>,
            ),
        >,
        document_id: u64,
        region_menu: &mut dyn FnMut(
            &mut egui::Ui,
            ClipId,
            ConvertPrefill,
            Option<f64>,
            ProcessorId,
        ),
    ) -> ProcessorOverlayOutput {
        // A drag or selection from a replaced document is discarded:
        // processor ids restart per document.
        if self
            .band_drag
            .as_ref()
            .is_some_and(|drag| drag.document_id != document_id)
        {
            self.band_drag = None;
        }
        if self.selected.is_some_and(|selection| {
            selection.document_id != document_id
                || !document
                    .processors
                    .get(&selection.processor_id)
                    .is_some_and(|parameters| parameters.enabled)
        }) {
            self.selected = None;
            self.selected_clip = None;
        }

        let Some(clip) = document.clips.get(&clip_id) else {
            return ProcessorOverlayOutput {
                changed: false,
                edits: Vec::new(),
                band_clicked: false,
                band_hovered: false,
                bands: Vec::new(),
            };
        };
        let start_time = clip.descriptor.time(clip.chunks.start_index() as f64);
        let end_time = clip.descriptor.time(clip.chunks.end_index() as f64);
        let sample_rate = clip.descriptor.sample_rate;

        let mut edits = Vec::new();
        let mut band_clicked = false;
        let mut band_hovered = false;
        let mut bands = Vec::new();
        let uis = &mut self.uis;
        let band_drag = &mut self.band_drag;
        let selected = &mut self.selected;
        let selected_clip = &mut self.selected_clip;
        for (processor_id, entry) in &document.processors {
            let parameters = &entry.parameters;
            // Associated processors overlay only the clip they are bound to.
            if !parameters.enabled || !parameters.processes_clip(clip_id, &clip.descriptor) {
                continue;
            }
            let mut updated = parameters.clone();
            let display_title = parameters.display_title();
            let (frequency, bandwidth) = parameters.specific_parameters.band_center_bandwidth();
            let (time_start, time_end) = (start_time.min(end_time), start_time.max(end_time));
            let half_bandwidth = 0.5 * bandwidth;
            let band_region = ConvertPrefill {
                clip_id,
                time_start: Some(time_start),
                time_end: Some(time_end),
                frequency_low: Some(frequency - half_bandwidth),
                frequency_high: Some(frequency + half_bandwidth),
            };

            ui.push_id(ui.scope_id().with(("processor", processor_id)), |ui| {
                // The band is registered before transmission overlays, so
                // transmission clicks/context menus keep priority in their
                // own regions.
                if let Some(outcome) = draw_processor_band(
                    ui,
                    figure_painter,
                    figure_rect,
                    viewport,
                    start_time,
                    end_time,
                    sample_rate,
                    *processor_id,
                    clip_id,
                    document_id,
                    &display_title,
                    &mut updated.specific_parameters,
                    clip_name_bar,
                    band_drag,
                    selected,
                    selected_clip,
                ) {
                    if outcome.changed {
                        edits.push(DocumentEditIntent::UpdateProcessor {
                            processor_id: *processor_id,
                            parameters: updated.clone(),
                        });
                    }
                    band_clicked |= outcome.band_clicked;
                    band_hovered |= outcome.band_hovered;
                    bands.push(ProcessorBandInteraction {
                        processor_id: *processor_id,
                        region: band_region,
                        body_response: outcome.body_response,
                        header_response: outcome.header_response,
                    });
                }

                if let Some((instance_id, handle)) = histories.get(processor_id)
                    && let Some(entry) = uis.get_mut(processor_id)
                    && entry.instance_id == *instance_id
                {
                    let mut guard = handle
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let history = &mut *guard;
                    let mut processor_region_menu = |ui: &mut egui::Ui, frequency: Option<f64>| {
                        region_menu(ui, clip_id, band_region, frequency, *processor_id);
                    };
                    entry.ui.draw_clip(
                        history,
                        ui,
                        figure_painter,
                        figure_rect,
                        viewport,
                        dt,
                        clip_id,
                        clip_response,
                        &mut processor_region_menu,
                    );
                }
            });
        }

        let changed = !edits.is_empty();
        ProcessorOverlayOutput {
            changed,
            edits,
            band_clicked,
            band_hovered,
            bands,
        }
    }

    /// Add a processor's export actions to an open region context menu.
    pub fn draw_region_export_menu_items(
        &mut self,
        ui: &mut egui::Ui,
        histories: &BTreeMap<
            ProcessorId,
            (
                usize,
                std::sync::Arc<std::sync::Mutex<Box<dyn crate::processor::ProcessorHistory>>>,
            ),
        >,
        processor_id: ProcessorId,
        clip_id: ClipId,
        time: Option<f64>,
    ) {
        let Some((instance_id, handle)) = histories.get(&processor_id) else {
            return;
        };
        let Some(entry) = self.uis.get_mut(&processor_id) else {
            return;
        };
        if entry.instance_id != *instance_id {
            return;
        }
        let mut guard = handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        entry
            .ui
            .draw_export_menu_items(&mut guard, ui, clip_id, time);
    }
}

/// Draw and edit one processor's target band across the clip's time range.
///
/// The band body selects the band on click. A header bar above it is shown
/// while the band is hovered or selected and is the drag target: dragging the
/// center retunes and dragging either end grip resizes bandwidth. `specific`
/// is the live processor parameters; the document is never mutated during a
/// preview, only once on release.
#[allow(clippy::too_many_arguments)]
fn draw_processor_band(
    ui: &mut egui::Ui,
    figure_painter: &egui::Painter,
    figure_rect: egui::Rect,
    viewport: &Viewport,
    start_time: f64,
    end_time: f64,
    sample_rate: f64,
    processor_id: ProcessorId,
    clip_id: ClipId,
    document_id: u64,
    name: &str,
    specific: &mut SpecificProcessorParameters,
    clip_name_bar: Option<egui::Rect>,
    drag: &mut Option<ProcessorBandDrag>,
    selected: &mut Option<ProcessorSelection>,
    selected_clip: &mut Option<ClipId>,
) -> Option<BandDrawOutcome> {
    let (frequency, bandwidth) = specific.band_center_bandwidth();
    if !frequency.is_finite() || !bandwidth.is_finite() || bandwidth <= 0.0 {
        return None;
    }

    if drag
        .as_ref()
        .is_some_and(|state| state.processor_id != processor_id || state.document_id != document_id)
    {
        return None;
    }

    // Escape cancels the whole drag without touching the processor.
    if drag
        .as_ref()
        .is_some_and(|state| state.processor_id == processor_id && state.document_id == document_id)
        && ui.input(|i| i.key_pressed(egui::Key::Escape))
    {
        *drag = None;
        return None;
    }

    let active_mode = drag
        .as_ref()
        .and_then(|state| (state.processor_id == processor_id).then_some(state.mode));
    let drawn = drag
        .as_ref()
        .filter(|state| state.processor_id == processor_id)
        .map_or(
            BandSpec {
                frequency,
                bandwidth,
            },
            |state| state.preview,
        );

    let half = 0.5 * drawn.bandwidth;
    let x_left = figure_rect.left() + viewport.screen_space_x(start_time);
    let x_right = figure_rect.left() + viewport.screen_space_x(end_time);
    let top_y = figure_rect.top() + viewport.screen_space_y(drawn.frequency + half);
    let bottom_y = figure_rect.top() + viewport.screen_space_y(drawn.frequency - half);
    let center_y = figure_rect.top() + viewport.screen_space_y(drawn.frequency);

    let band_rect = egui::Rect::from_min_max(
        egui::pos2(x_left.min(x_right), top_y.min(bottom_y)),
        egui::pos2(x_left.max(x_right), top_y.max(bottom_y)),
    );
    let visible_rect = band_rect.intersect(figure_rect);
    if !visible_rect.is_positive() {
        return None;
    }

    // The header is the band's only drag target. It sits above the band top
    // and is pinned to the figure edge when the band reaches it. Only the
    // header senses drags, so a press on the band body never starts a retune
    // or resize. The body senses clicks to select the band; the canvas keeps
    // the clip context menu available over it through the returned response.
    // Registered before the header so the header stays on top where the two
    // overlap.
    let body_response = ui.interact(
        visible_rect,
        ui.scope_id().with("processor_band_body"),
        egui::Sense::click(),
    );
    let header_rect = band_header_rect_avoiding_clip_bar(
        band_header_rect(visible_rect, figure_rect),
        clip_name_bar,
        figure_rect,
    );
    // An empty header (no room above the clip name bar) is not registered, so
    // a press there reaches the clip head bar underneath.
    let header_response = header_rect.is_positive().then(|| {
        ui.interact(
            header_rect,
            ui.scope_id().with("processor_band_header"),
            egui::Sense::click_and_drag(),
        )
    });

    let selection = ProcessorSelection {
        processor_id,
        document_id,
    };
    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
    let primary_clicked = ui.input(|i| i.pointer.primary_clicked());
    let body_clicked = body_response.clicked_by(egui::PointerButton::Primary);
    let header_hovered = header_response
        .as_ref()
        .is_some_and(|response| response.hovered());
    let header_pressed = header_hovered && primary_pressed;
    // Interaction overlays on top of the band (such as transmissions) can
    // claim clicks from the band body, so also treat any primary click inside
    // the band region or its header as selecting this band.
    let pointer_on_band = ui.rect_contains_pointer(visible_rect)
        || (header_rect.is_positive() && ui.rect_contains_pointer(header_rect));
    let band_clicked_here = primary_clicked && pointer_on_band;
    if body_clicked || header_pressed || band_clicked_here {
        *selected = Some(selection);
        *selected_clip = Some(clip_id);
    }
    let is_selected = *selected == Some(selection);

    if let Some(pointer) = header_response
        .as_ref()
        .and_then(|response| response.hover_pos())
        && let Some(mode) = header_hit(pointer, header_rect)
    {
        ui.ctx().set_cursor_icon(mode.cursor());
    }
    if let Some(state) = drag
        .as_ref()
        .filter(|state| state.processor_id == processor_id)
    {
        ui.ctx().set_cursor_icon(state.mode.cursor());
    }

    // Start only when the press landed in the header and was a primary press.
    // Egui starts a drag for any pointer button; a secondary drag is the
    // canvas zoom and must not move the band.
    if drag.is_none()
        && header_response
            .as_ref()
            .is_some_and(|response| response.drag_started_by(egui::PointerButton::Primary))
        && let Some(press) = ui.input(|i| i.pointer.press_origin())
        && let Some(mode) = band_drag_start(press, header_rect, drag.is_some())
    {
        *selected = Some(selection);
        *selected_clip = Some(clip_id);
        let press_frequency = viewport.canvas_y(press.y - figure_rect.top());
        *drag = Some(ProcessorBandDrag {
            processor_id,
            clip_id,
            document_id,
            mode,
            original: BandSpec {
                frequency,
                bandwidth,
            },
            press_frequency,
            preview: BandSpec {
                frequency,
                bandwidth,
            },
            max_bandwidth: sample_rate,
        });
    }

    let mut committed = false;
    let primary_down = ui.input(|i| i.pointer.primary_down());
    if let Some(state) = drag.as_mut()
        && state.processor_id == processor_id
        && state.document_id == document_id
        && state.clip_id == clip_id
    {
        if let Some(pointer) = ui.input(|i| i.pointer.latest_pos()) {
            let pointer_frequency = viewport.canvas_y(pointer.y - figure_rect.top());
            state.preview = band_drag_preview(
                state.original,
                state.mode,
                pointer_frequency - state.press_frequency,
                state.max_bandwidth,
            );
        }
        if !primary_down {
            let preview = state.preview;
            *drag = None;
            let original = BandSpec {
                frequency,
                bandwidth,
            };
            if preview != original {
                specific.set_band_center_bandwidth(preview.frequency, preview.bandwidth);
                committed = true;
            }
        }
    }

    // Visuals: a translucent body with a center line, and a header bar styled
    // like the clip name bar that appears on hover or selection.
    let accent = ui.visuals().selection.bg_fill;
    let dragging_now = drag
        .as_ref()
        .is_some_and(|state| state.processor_id == processor_id);
    let hovered = header_hovered || body_response.hovered() || pointer_on_band;
    let fill_alpha = if dragging_now {
        90
    } else if hovered || is_selected {
        48
    } else {
        24
    };
    figure_painter.rect_filled(
        visible_rect,
        0.0,
        egui::Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), fill_alpha),
    );
    figure_painter.rect_stroke(
        visible_rect,
        0.0,
        egui::Stroke::new(1.0, accent),
        egui::StrokeKind::Inside,
    );
    figure_painter.hline(
        visible_rect.x_range(),
        center_y,
        egui::Stroke::new(1.0, accent),
    );
    for edge_y in [top_y, bottom_y] {
        figure_painter.hline(
            visible_rect.x_range(),
            edge_y,
            egui::Stroke::new(1.5, accent),
        );
    }

    // The header is shown only while the band is hovered or selected. An
    // empty header (fully hidden behind the clip name bar) is not drawn.
    let show_header = header_rect.is_positive() && (hovered || is_selected || dragging_now);
    if show_header {
        // Match the clip name bar: the selected color while selected,
        // otherwise the hover color, with an unrounded fill and black text.
        let header_fill = if is_selected || dragging_now {
            ui.visuals().widgets.active.fg_stroke.color
        } else {
            ui.visuals().widgets.hovered.bg_stroke.color
        };
        figure_painter.rect_filled(header_rect, 0.0, header_fill);

        let label = name.to_string();
        let padding = 4.0;
        let label_left = header_rect.left() + padding;
        let label_right = (header_rect.right() - padding).max(label_left);
        paint_elided_text(
            figure_painter,
            egui::Rect::from_min_max(
                egui::pos2(label_left, header_rect.top()),
                egui::pos2(label_right, header_rect.bottom()),
            ),
            &label,
            egui::FontId::proportional(14.0),
            egui::Color32::BLACK,
            false,
            false,
        );

        let mode_hint = active_mode.map_or(
            "drag the header to retune, or a grip to resize",
            BandDragMode::hint,
        );
        if let Some(header_response) = header_response.as_ref() {
            let _ = header_response.clone().on_hover_ui(|ui| {
                ui.label(format!(
                    "{} center, {} bandwidth — {mode_hint}",
                    format_freq_compact(drawn.frequency),
                    format_freq_compact(drawn.bandwidth),
                ));
            });
        }
    }

    Some(BandDrawOutcome {
        changed: committed,
        band_clicked: body_clicked || header_pressed || band_clicked_here || dragging_now,
        band_hovered: hovered || dragging_now,
        body_response,
        header_response,
    })
}

/// Per-processor clip association selector. "All matching clips" maps to
/// `None`; a specific clip maps to its document-scoped `ClipId`.
///
/// A dangling association is shown as missing and can only be cleared
/// explicitly; it never silently falls back to another clip.
fn clip_association_ui(
    ui: &mut egui::Ui,
    id: egui::Id,
    parameters: &mut ProcessorParameters,
    clips: &std::collections::HashMap<ClipId, crate::document::Clip>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Clip:");
        let selected_text = match parameters.associated_clip {
            None => "All matching clips".to_string(),
            Some(clip_id) => match clips.get(&clip_id) {
                Some(clip) => format!("{clip_id}: {}", clip.descriptor.name),
                None => format!("{clip_id}: (missing)"),
            },
        };
        egui::ComboBox::from_id_salt(id.with("associated_clip"))
            .selected_text(selected_text)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(parameters.associated_clip.is_none(), "All matching clips")
                    .clicked()
                {
                    parameters.associated_clip = None;
                    changed = true;
                }
                for (clip_id, clip) in clips.iter() {
                    let selected = parameters.associated_clip == Some(*clip_id);
                    let label = format!("{clip_id}: {}", clip.descriptor.name);
                    if ui.selectable_label(selected, label).clicked() {
                        parameters.associated_clip = Some(*clip_id);
                        changed = true;
                    }
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label("Time range:");
        if ui
            .add(optional_duration_drag_value(
                &mut parameters.start_time,
                0.0..=f64::MAX,
                None,
                "Beginning",
            ))
            .changed()
        {
            changed = true;
        }
        ui.label("..");
        if ui
            .add(optional_duration_drag_value(
                &mut parameters.end_time,
                0.0..=f64::MAX,
                None,
                "End",
            ))
            .changed()
        {
            changed = true;
        }
    });

    match parameters.associated_clip {
        Some(clip_id) => match clips.get(&clip_id) {
            None => {
                ui.horizontal(|ui| {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        format!("Associated clip {clip_id} is missing."),
                    );
                    if ui.button("Clear association").clicked() {
                        parameters.associated_clip = None;
                        changed = true;
                    }
                });
            }
            Some(_) => {}
        },
        None => {}
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Analysis;
    use crate::core::{AppMode, Core};

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr processor graphics test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    /// Center of the first drawn text containing `needle`. Driving the real
    /// widget needs an interaction position; egui exposes widget rects only
    /// through the shapes it produced.
    fn text_center(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
        output
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                egui::epaint::Shape::Text(text) if text.galley.text().contains(needle) => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                _ => None,
            })
    }

    fn press(pos: egui::Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::default(),
            },
        ]
    }

    fn release(pos: egui::Pos2) -> Vec<egui::Event> {
        vec![egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        }]
    }

    /// Run one real `ProcessorGraphics::ui` frame against a Core and return
    /// its output plus whether it emitted a document edit.
    fn run_frame(
        ctx: &egui::Context,
        core: &mut Core,
        graphics: &mut ProcessorGraphics,
        events: Vec<egui::Event>,
    ) -> (egui::FullOutput, bool) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            events,
            ..Default::default()
        };
        let mut edits = Vec::new();
        let mut output = ctx.run_ui(input, |root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let Core { document, .. } = &mut *core;
                edits = graphics.ui(ui, document, 1.0 / 60.0, 0, None);
            });
        });
        let changed = !edits.is_empty();
        for edit in edits {
            let _ = core.apply_document_edit(edit);
        }
        // This harness never uploads textures; discard the deltas instead of
        // tripping `TexturesDelta::drop`.
        output.textures_delta.clear();
        (output, changed)
    }

    #[test]
    fn add_processor_through_ui_reports_a_document_change() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping processor add UI test");
            return;
        };
        let mut core = Core::new(
            AppMode::Gui,
            None,
            Some(Analysis::new(device, queue)),
            None,
            None,
        );
        let mut graphics = ProcessorGraphics::new();
        let ctx = egui::Context::default();

        let (output, changed) = run_frame(&ctx, &mut core, &mut graphics, Vec::new());
        assert!(!changed);
        let add_pos =
            text_center(&output, "Add processor").expect("the real Add processor control is drawn");

        // Open the processor-type menu and click the FM entry. This emits an
        // AddProcessor edit that the harness applies through Core.
        let _ = run_frame(&ctx, &mut core, &mut graphics, press(add_pos));
        let _ = run_frame(&ctx, &mut core, &mut graphics, release(add_pos));
        let (output, _) = run_frame(&ctx, &mut core, &mut graphics, Vec::new());
        let item_pos = text_center(&output, "FM Demodulator")
            .expect("the processor type menu is open after the click");
        let _ = run_frame(&ctx, &mut core, &mut graphics, press(item_pos));
        let (_, changed) = run_frame(&ctx, &mut core, &mut graphics, release(item_pos));

        assert!(changed, "adding a processor reports a document change");
        assert_eq!(core.document.document.processors.len(), 1);
    }

    #[test]
    fn processor_unchanged_rename_through_ui_emits_no_change() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping processor rename UI test");
            return;
        };
        let mut core = Core::new(
            AppMode::Gui,
            None,
            Some(Analysis::new(device, queue)),
            None,
            None,
        );
        let processor_id = core.add_processor(
            (SpecificProcessorParameters::available_types()[0].1)(),
            None,
        );
        let parameters = core
            .document
            .document
            .processors
            .get(&processor_id)
            .unwrap();
        let display_title = parameters.display_title();
        let name = parameters.name.clone();
        assert!(name.is_empty(), "new processors have no explicit title");
        let mut graphics = ProcessorGraphics::new();
        let ctx = egui::Context::default();

        let (output, changed) = run_frame(&ctx, &mut core, &mut graphics, Vec::new());
        assert!(!changed);
        let heading_pos =
            text_center(&output, &display_title).expect("the real processor heading is drawn");

        // Clicking the heading starts an inline rename, then Enter accepts it
        // without changing the text, so no document edit is emitted.
        let _ = run_frame(&ctx, &mut core, &mut graphics, press(heading_pos));
        let (_output, changed) = run_frame(&ctx, &mut core, &mut graphics, release(heading_pos));
        assert!(!changed, "starting an edit does not change the document");
        let (_, changed) = run_frame(
            &ctx,
            &mut core,
            &mut graphics,
            vec![egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::default(),
            }],
        );
        assert!(
            !changed,
            "accepting an unchanged rename emits no document edit"
        );
        assert_eq!(
            core.document
                .document
                .processors
                .get(&processor_id)
                .unwrap()
                .name,
            name
        );
    }

    #[test]
    fn processor_temp_ids_are_scoped_to_the_document_id() {
        let root = egui::Id::unique("processors");

        // Stable within one document.
        assert_eq!(processor_ui_id(root, 1, 7), processor_ui_id(root, 1, 7));
        // A replaced document (new document ID) can never read the old edit buffer or
        // Setup flag, even though processor ids restart at 1.
        assert_ne!(processor_ui_id(root, 1, 7), processor_ui_id(root, 2, 7));
        // Distinct processors in the same document stay distinct.
        assert_ne!(processor_ui_id(root, 1, 7), processor_ui_id(root, 1, 8));
    }

    fn band(frequency: f64, bandwidth: f64) -> BandSpec {
        BandSpec {
            frequency,
            bandwidth,
        }
    }

    #[test]
    fn band_header_sits_above_the_band_and_pins_to_the_figure_top() {
        let figure = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(400.0, 300.0));
        let band = egui::Rect::from_min_max(egui::pos2(50.0, 120.0), egui::pos2(250.0, 160.0));
        let header = band_header_rect(band, figure);
        assert_eq!(header.left(), band.left());
        assert_eq!(header.right(), band.right());
        assert_eq!(header.bottom(), band.top());
        assert!((header.height() - BAND_HEADER_HEIGHT).abs() < f32::EPSILON);

        // A band reaching the figure top pins its header to the figure instead
        // of placing it off-screen.
        let at_top = egui::Rect::from_min_max(egui::pos2(50.0, 0.0), egui::pos2(250.0, 40.0));
        let pinned = band_header_rect(at_top, figure);
        assert_eq!(pinned.top(), figure.top());
        assert!((pinned.height() - BAND_HEADER_HEIGHT).abs() < f32::EPSILON);
    }

    #[test]
    fn band_header_yields_the_clip_name_bar_to_the_clip() {
        let figure = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(400.0, 300.0));
        // A band whose top edge is the clip top, and the 20 px name bar above
        // that clip body. The unadjusted header sits inside the name bar.
        let band = egui::Rect::from_min_max(egui::pos2(50.0, 120.0), egui::pos2(250.0, 160.0));
        let name_bar = egui::Rect::from_min_max(egui::pos2(50.0, 100.0), egui::pos2(250.0, 120.0));
        let header = band_header_rect(band, figure);
        assert!(header.intersects(name_bar));
        let press_in_bar = egui::pos2(200.0, 110.0);

        let adjusted = band_header_rect_avoiding_clip_bar(header, Some(name_bar), figure);
        // `Rect::intersects` counts touching edges, so compare the boundary
        // directly: the header ends where the name bar begins.
        assert!(adjusted.bottom() <= name_bar.top());
        assert!(!adjusted.contains(press_in_bar));
        assert_eq!(adjusted.bottom(), name_bar.top());
        assert!((adjusted.height() - BAND_HEADER_HEIGHT).abs() < f32::EPSILON);

        // A press in the name bar no longer starts a band drag; the shifted
        // header still retunes where it now sits.
        assert_eq!(header_hit(press_in_bar, header), Some(BandDragMode::Retune));
        assert_eq!(header_hit(press_in_bar, adjusted), None);
        assert_eq!(
            header_hit(egui::pos2(200.0, 90.0), adjusted),
            Some(BandDragMode::Retune)
        );

        // When the name bar reaches the figure top there is no room above it:
        // the header collapses so the clip bar keeps every press there.
        let pinned_header =
            egui::Rect::from_min_max(egui::pos2(50.0, 0.0), egui::pos2(250.0, 18.0));
        let top_bar = egui::Rect::from_min_max(egui::pos2(50.0, 0.0), egui::pos2(250.0, 20.0));
        let collapsed = band_header_rect_avoiding_clip_bar(pinned_header, Some(top_bar), figure);
        assert!(!collapsed.is_positive());
        assert_eq!(header_hit(egui::pos2(200.0, 10.0), collapsed), None);

        // Headers that do not overlap the bar are unchanged.
        let clear_bar = egui::Rect::from_min_max(egui::pos2(50.0, 180.0), egui::pos2(250.0, 200.0));
        assert_eq!(
            band_header_rect_avoiding_clip_bar(header, Some(clear_bar), figure),
            header
        );
    }

    #[test]
    fn header_hit_retunes_in_the_center_and_resizes_at_the_grips() {
        let header = egui::Rect::from_min_max(egui::pos2(100.0, 100.0), egui::pos2(300.0, 118.0));
        // The center is the retune region.
        assert_eq!(
            header_hit(egui::pos2(200.0, 109.0), header),
            Some(BandDragMode::Retune)
        );
        // The end grips resize bandwidth.
        assert_eq!(
            header_hit(egui::pos2(104.0, 109.0), header),
            Some(BandDragMode::ResizeTop)
        );
        assert_eq!(
            header_hit(egui::pos2(296.0, 109.0), header),
            Some(BandDragMode::ResizeBottom)
        );
        // Elsewhere, including the band body, starts nothing.
        assert_eq!(header_hit(egui::pos2(200.0, 130.0), header), None);
        assert_eq!(header_hit(egui::pos2(320.0, 109.0), header), None);

        // A header too narrow for full-width grips keeps a retune region.
        let narrow = egui::Rect::from_min_max(egui::pos2(100.0, 100.0), egui::pos2(130.0, 118.0));
        assert_eq!(
            header_hit(egui::pos2(115.0, 109.0), narrow),
            Some(BandDragMode::Retune)
        );
    }

    #[test]
    fn band_drag_starts_only_from_the_header() {
        let header = egui::Rect::from_min_max(egui::pos2(100.0, 100.0), egui::pos2(300.0, 118.0));
        // A press on the band body below the header starts no drag.
        assert_eq!(
            band_drag_start(egui::pos2(200.0, 140.0), header, false),
            None
        );
        // The header center retunes.
        assert_eq!(
            band_drag_start(egui::pos2(200.0, 109.0), header, false),
            Some(BandDragMode::Retune)
        );
        // An active drag blocks a second one.
        assert_eq!(
            band_drag_start(egui::pos2(104.0, 109.0), header, true),
            None
        );
    }

    #[test]
    fn retune_moves_only_the_center_within_finite_nonnegative_values() {
        let original = band(100e6, 200e3);
        assert_eq!(
            band_drag_preview(original, BandDragMode::Retune, 25e3, 2.4e6),
            band(100.025e6, 200e3)
        );
        // Retuning is free (zero padding), but never negative or non-finite.
        assert_eq!(
            band_drag_preview(original, BandDragMode::Retune, -200e6, 2.4e6),
            band(0.0, 200e3)
        );
        assert_eq!(
            band_drag_preview(original, BandDragMode::Retune, f64::NAN, 2.4e6),
            original
        );
    }

    #[test]
    fn resizing_is_symmetric_about_the_center_and_clamped() {
        let original = band(100e6, 200e3);
        // Moving an edge by +50 kHz adds 100 kHz of total bandwidth.
        assert_eq!(
            band_drag_preview(original, BandDragMode::ResizeTop, 50e3, 2.4e6),
            band(100e6, 300e3)
        );
        // Both edges use the same math; center never moves.
        assert_eq!(
            band_drag_preview(original, BandDragMode::ResizeBottom, 50e3, 2.4e6),
            band(100e6, 300e3)
        );
        // Downward drag narrows, but never to zero or below.
        assert_eq!(
            band_drag_preview(original, BandDragMode::ResizeTop, -500e3, 2.4e6),
            band(100e6, MIN_BANDWIDTH_HZ)
        );
        // The clip's sample rate is the upper synthesis bound.
        assert_eq!(
            band_drag_preview(original, BandDragMode::ResizeTop, 10e6, 2.4e6),
            band(100e6, 2.4e6)
        );
        assert_eq!(
            band_drag_preview(original, BandDragMode::ResizeTop, f64::INFINITY, 2.4e6),
            original
        );
    }
}
