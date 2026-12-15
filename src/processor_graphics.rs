use crate::{
    analysis::Analysis,
    document::{ActiveDocument, ClipId, Document, ProcessorId},
    processor::{ProcessorUi, SpecificProcessorParameters},
    ui::Viewport,
    ui_glyphs,
};
use std::collections::{BTreeMap, BTreeSet};

type ProcessorInstanceId = usize;

pub struct ProcessorGraphics {
    uis: BTreeMap<ProcessorInstanceId, Box<dyn ProcessorUi>>,
    filter_enabled: bool,
}

impl ProcessorGraphics {
    pub fn new() -> Self {
        ProcessorGraphics {
            uis: BTreeMap::new(),
            filter_enabled: false,
        }
    }

    /// Render the entire right sidebar with all processors
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        document: &mut ActiveDocument,
        analysis: &mut Analysis,
        dt: f64,
        delete_confirmation_processor: &mut Option<(ProcessorId, String)>,
    ) {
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
                                let next_id = document.add_processor(create_fn());
                                let name = document
                                    .document
                                    .processors
                                    .get(&next_id)
                                    .map(|processor| processor.name.clone())
                                    .unwrap_or_default();

                                // Mark this processor for initial editing and setup
                                ui.data_mut(|d| {
                                    d.insert_temp(
                                        processors_root_ui_id
                                            .with(("processor", next_id))
                                            .with("processor_name_editing"),
                                        Some(name),
                                    );
                                    d.insert_temp(
                                        processors_root_ui_id
                                            .with(("processor", next_id))
                                            .with("processor_setup_open"),
                                        true,
                                    );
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

        let mut active_instance_ids = BTreeSet::new();

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (processor_id, parameters) in document.document.processors.iter_mut() {
                let id = processors_root_ui_id.with(("processor", processor_id));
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
                                    ui.checkbox(&mut parameters.enabled, "");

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
                                            parameters.name = temp_name;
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
                                        let response = ui.heading(&parameters.name);
                                        if response.clicked() {
                                            ui.data_mut(|d| {
                                                d.insert_temp(
                                                    name_edit_id,
                                                    Some(parameters.name.clone()),
                                                )
                                            });
                                        }
                                    }

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.button(ui_glyphs::DELETE).clicked() {
                                                *delete_confirmation_processor =
                                                    Some((*processor_id, parameters.name.clone()));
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
                                        parameters.specific_parameters.draw_setup(ui);
                                    });
                            }

                            // Draw history UI if processor is enabled and exists
                            if parameters.enabled
                                && let Some((instance_id, history)) =
                                    analysis.get_processor_instance_and_history_mut(*processor_id)
                            {
                                // Get or create UI for this instance
                                let processor_ui = self
                                    .uis
                                    .entry(instance_id)
                                    .or_insert_with(|| history.new_ui());
                                active_instance_ids.insert(instance_id);

                                // Draw the processor UI
                                processor_ui.draw(history, ui, egui::Id::unique(processor_id), dt);
                            }
                        });
                });
            }
        });

        // Clean up UIs for processors that are no longer active
        self.uis
            .retain(|instance_id, _| active_instance_ids.contains(instance_id));
    }

    /// Draw processor UI overlays on the canvas for a specific clip
    pub fn draw_clip(
        &mut self,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        dt: f64,
        clip_id: ClipId,
        clip_response: &mut egui::Response,
        document: &Document,
        analysis: &mut Analysis,
    ) {
        for (processor_id, _parameters) in document.processors.iter() {
            if let Some((instance_id, history)) =
                analysis.get_processor_instance_and_history_mut(*processor_id)
                && let Some(processor_ui) = self.uis.get_mut(&instance_id)
            {
                ui.push_id(ui.scope_id().with(("processor", processor_id)), |ui| {
                    processor_ui.draw_clip(
                        history,
                        ui,
                        figure_painter,
                        figure_rect,
                        viewport,
                        dt,
                        clip_id,
                        clip_response,
                    );
                });
            }
        }
    }
}
