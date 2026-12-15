use crate::{
    analysis::Analysis,
    document::{ActiveDocument, Clip, ClipId, Document, ProcessorId},
    processor::{ProcessorParameters, ProcessorUi, SpecificProcessorParameters},
    ui::Viewport,
    ui_glyphs,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type ProcessorInstanceId = usize;

/// UI id for a processor's temporary egui data (name-edit buffer and Setup
/// flag). The document epoch is part of the key because processor ids restart
/// at 1 in every document: without it, a replaced document's processor 1 would
/// read the previous document's edit state.
fn processor_ui_id(root: egui::Id, document_epoch: u64, processor_id: ProcessorId) -> egui::Id {
    root.with(("processor", document_epoch, processor_id))
}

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

    /// Render the entire right sidebar with all processors.
    ///
    /// `document_epoch` scopes the per-processor temporary egui data so a
    /// document replacement never shows or applies the old document's pending
    /// name edit or Setup toggle.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        document: &mut ActiveDocument,
        analysis: &mut Analysis,
        dt: f64,
        delete_confirmation_processor: &mut Option<(ProcessorId, String)>,
        document_epoch: u64,
    ) -> bool {
        let mut document_changed = false;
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
                                document_changed = true;
                                let name = document
                                    .document
                                    .processors
                                    .get(&next_id)
                                    .map(|processor| processor.name.clone())
                                    .unwrap_or_default();

                                // Mark this processor for initial editing and setup
                                ui.data_mut(|d| {
                                    d.insert_temp(
                                        processor_ui_id(
                                            processors_root_ui_id,
                                            document_epoch,
                                            next_id,
                                        )
                                        .with("processor_name_editing"),
                                        Some(name),
                                    );
                                    d.insert_temp(
                                        processor_ui_id(
                                            processors_root_ui_id,
                                            document_epoch,
                                            next_id,
                                        )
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

        let document_data = &mut document.document;
        let clips = &document_data.clips;
        let processors = &mut document_data.processors;

        let mut active_instance_ids = BTreeSet::new();

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (processor_id, parameters) in processors.iter_mut() {
                let id = processor_ui_id(processors_root_ui_id, document_epoch, *processor_id);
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
                                        document_changed = true;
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
                                            parameters.name = temp_name;
                                            document_changed = true;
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
                                            if ui
                                                .button(ui_glyphs::DELETE)
                                                .on_hover_text("Delete")
                                                .clicked()
                                            {
                                                *delete_confirmation_processor =
                                                    Some((*processor_id, parameters.name.clone()));
                                            }

                                            ui.toggle_value(&mut show_setup, "Setup");
                                        },
                                    );
                                },
                            );

                            ui.data_mut(|d| d.insert_temp(setup_id, show_setup));

                            // Clip association applies to every processor type.
                            if clip_association_ui(ui, id, parameters, clips) {
                                document_changed = true;
                            }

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
                                        if parameters.specific_parameters.draw_setup(ui) {
                                            document_changed = true;
                                        }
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

        document_changed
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
        for (processor_id, parameters) in document.processors.iter() {
            // Associated processors overlay only the clip they are bound to.
            if !parameters.processes_clip(clip_id) {
                continue;
            }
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

/// Per-processor clip association selector. "All matching clips" maps to
/// `None`; a specific clip maps to its document-scoped `ClipId`.
///
/// A dangling association is shown as missing and can only be cleared
/// explicitly; it never silently falls back to another clip.
fn clip_association_ui(
    ui: &mut egui::Ui,
    id: egui::Id,
    parameters: &mut ProcessorParameters,
    clips: &BTreeMap<ClipId, Arc<Clip>>,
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
            Some(clip) => {
                if !parameters.associated_clip_covers_target(&clip.descriptor) {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!(
                            "Clip {} does not cover this processor's target band, so it will \
                             produce no data.",
                            clip.descriptor.name
                        ),
                    );
                }
            }
        },
        None => {}
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Run one real `ProcessorGraphics::ui` frame and return its output plus
    /// whether it reported a document change.
    #[allow(clippy::too_many_arguments)]
    fn run_frame(
        ctx: &egui::Context,
        document: &mut ActiveDocument,
        graphics: &mut ProcessorGraphics,
        analysis: &mut Analysis,
        delete_confirmation: &mut Option<(ProcessorId, String)>,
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
        let mut changed = false;
        let mut output = ctx.run_ui(input, |root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                changed = graphics.ui(ui, document, analysis, 1.0 / 60.0, delete_confirmation, 0);
            });
        });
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
        let mut document = ActiveDocument::new();
        let mut graphics = ProcessorGraphics::new();
        let mut analysis = Analysis::new(device, queue);
        let mut delete_confirmation = None;
        let ctx = egui::Context::default();

        let (output, changed) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            Vec::new(),
        );
        assert!(!changed);
        let add_pos =
            text_center(&output, "Add processor").expect("the real Add processor control is drawn");

        // Open the processor-type menu and click the FM entry. This runs the
        // same closure that calls `document.add_processor`.
        let _ = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            press(add_pos),
        );
        let _ = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            release(add_pos),
        );
        let (output, _) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            Vec::new(),
        );
        let item_pos = text_center(&output, "FM Demodulator")
            .expect("the processor type menu is open after the click");
        let _ = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            press(item_pos),
        );
        let (_, changed) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            release(item_pos),
        );

        assert!(changed, "adding a processor reports a document change");
        assert_eq!(document.document.processors.len(), 1);
    }

    #[test]
    fn processor_rename_through_ui_reports_a_document_change() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping processor rename UI test");
            return;
        };
        let mut document = ActiveDocument::new();
        let processor_id =
            document.add_processor((SpecificProcessorParameters::available_types()[0].1)());
        let name = document
            .document
            .processors
            .get(&processor_id)
            .unwrap()
            .name
            .clone();
        let mut graphics = ProcessorGraphics::new();
        let mut analysis = Analysis::new(device, queue);
        let mut delete_confirmation = None;
        let ctx = egui::Context::default();

        let (output, changed) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            Vec::new(),
        );
        assert!(!changed);
        let heading_pos = text_center(&output, &name).expect("the real processor heading is drawn");

        // Clicking the heading starts an inline rename, then Enter accepts it.
        let _ = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            press(heading_pos),
        );
        let (_output, changed) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            release(heading_pos),
        );
        assert!(!changed, "starting an edit does not change the document");
        let (_, changed) = run_frame(
            &ctx,
            &mut document,
            &mut graphics,
            &mut analysis,
            &mut delete_confirmation,
            vec![egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::default(),
            }],
        );
        assert!(
            changed,
            "accepting a rename reports a document change through the real UI"
        );
        assert_eq!(
            document
                .document
                .processors
                .get(&processor_id)
                .unwrap()
                .name,
            name
        );
    }

    #[test]
    fn processor_temp_ids_are_scoped_to_the_document_epoch() {
        let root = egui::Id::unique("processors");

        // Stable within one document.
        assert_eq!(processor_ui_id(root, 1, 7), processor_ui_id(root, 1, 7));
        // A replaced document (new epoch) can never read the old edit buffer or
        // Setup flag, even though processor ids restart at 1.
        assert_ne!(processor_ui_id(root, 1, 7), processor_ui_id(root, 2, 7));
        // Distinct processors in the same document stay distinct.
        assert_ne!(processor_ui_id(root, 1, 7), processor_ui_id(root, 1, 8));
    }
}
