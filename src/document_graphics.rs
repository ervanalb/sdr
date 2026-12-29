use crate::{
    document::{ClipDescriptor, ClipDirection, ClipId, Document},
    spectrogram_config::{
        ClipMemory, LEVEL_BUFFER_BYTES, SEGMENT_HEIGHT, TILE_POWER_BYTES, steady_bytes_per_second,
        tile_bytes,
    },
    spectrogram_pipeline::{SpectrogramBatch, SpectrogramViewMeta, initial_row},
    stages::spectrogram_levels::INITIAL_LEVELS,
    ui::{CLIP_NAME_BAR_HEIGHT, Viewport},
    waterfall_renderer::{WaterfallDrawInfo, WaterfallRenderer},
};
use egui::Rect;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use wgpu::{Buffer, BufferUsages, Device, Queue};

/// A UI-owned waterfall tile of averaged powers.
#[derive(Clone)]
pub(crate) struct Segment {
    pub(crate) buffer: Buffer,
    pub(crate) first_row: u64,
    pub(crate) valid_rows: u32,
}

impl Segment {
    fn new(device: &Device, first_row: u64, fft_size: usize) -> Segment {
        Segment {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Waterfall Segment Buffer"),
                size: tile_bytes(fft_size),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            first_row,
            valid_rows: 0,
        }
    }
}

/// UI-owned rendering data for one clip's spectrogram.
pub struct ClipGraphics {
    pub descriptor: ClipDescriptor,
    pub start_index: isize,
    pub end_index: isize,
    pub(crate) generation: u64,
    pub(crate) fft_size: usize,
    pub(crate) row_period: f64,
    pub(crate) segments: VecDeque<Segment>,
    pub(crate) levels_buffer: Buffer,
    pub(crate) processor_internal_bytes: u64,
    pub(crate) next_row: u64,
    pub(crate) rebuild_progress: Option<(u64, u64)>,
    pub(crate) error: Option<String>,
}

impl ClipGraphics {
    fn new(device: &Device, queue: &Queue, meta: &SpectrogramViewMeta) -> ClipGraphics {
        let levels_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Levels Buffer"),
            size: LEVEL_BUFFER_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&levels_buffer, 0, bytemuck::cast_slice(&INITIAL_LEVELS));
        ClipGraphics {
            descriptor: meta.descriptor.clone(),
            start_index: meta.start_index,
            end_index: meta.end_index,
            generation: meta.generation,
            fft_size: meta.fft_size,
            row_period: meta.row_period,
            segments: VecDeque::new(),
            levels_buffer,
            processor_internal_bytes: meta.processor_internal_bytes,
            next_row: initial_row(&meta.descriptor, meta.start_index),
            rebuild_progress: meta.rebuild_progress,
            error: meta.error.clone(),
        }
    }

    fn update_meta(&mut self, meta: &SpectrogramViewMeta) {
        self.descriptor = meta.descriptor.clone();
        self.row_period = meta.row_period;
        self.processor_internal_bytes = meta.processor_internal_bytes;
        self.rebuild_progress = meta.rebuild_progress;
        self.error = meta.error.clone();
        if meta.start_index > self.start_index {
            self.expire_to(meta.start_index);
        } else {
            self.start_index = meta.start_index;
        }
        self.end_index = meta.end_index.max(self.start_index);
    }

    fn expire_to(&mut self, new_start_index: isize) {
        let new_start_time = self.descriptor.time(new_start_index as f64);
        while let Some(segment) = self.segments.front() {
            let end_time = self.row_time(segment.first_row + segment.valid_rows as u64);
            if end_time <= new_start_time {
                self.segments.pop_front();
            } else {
                break;
            }
        }
        self.start_index = new_start_index;
        self.end_index = self.end_index.max(new_start_index);
    }

    fn ensure_segment(&mut self, device: &Device, queue: &Queue) {
        if self.segments.is_empty() {
            self.segments
                .push_back(Segment::new(device, self.next_row, self.fft_size));
            return;
        }
        let (prev_first, prev_valid, prev_buffer) = {
            let last = self.segments.back().unwrap();
            (last.first_row, last.valid_rows as u64, last.buffer.clone())
        };
        if prev_valid < SEGMENT_HEIGHT as u64 {
            return;
        }
        let first_row = prev_first + prev_valid - 1;
        let mut segment = Segment::new(device, first_row, self.fft_size);
        let row_bytes = self.fft_size as u64 * TILE_POWER_BYTES;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &prev_buffer,
            (prev_valid - 1) * row_bytes,
            &segment.buffer,
            0,
            row_bytes,
        );
        queue.submit([encoder.finish()]);
        segment.valid_rows = 1;
        self.segments.push_back(segment);
    }

    fn append_batch(&mut self, device: &Device, queue: &Queue, batch: &SpectrogramBatch) {
        if batch.generation != self.generation
            || batch.fft_size as usize != self.fft_size
            || batch.rows == 0
        {
            return;
        }
        if self.segments.is_empty() && self.next_row != batch.first_row {
            self.next_row = batch.first_row;
        }
        if batch.first_row != self.next_row {
            log::warn!(
                "discarding out-of-order spectrogram batch for clip {}: first row {}, expected {}",
                batch.clip_id,
                batch.first_row,
                self.next_row
            );
            return;
        }
        queue.write_buffer(&self.levels_buffer, 0, bytemuck::cast_slice(&batch.levels));
        let width = batch.fft_size as usize;
        let row_bytes = width as u64 * TILE_POWER_BYTES;
        for row in 0..batch.rows as usize {
            self.ensure_segment(device, queue);
            let segment = self.segments.back_mut().unwrap();
            let local_row = segment.valid_rows as u64;
            debug_assert!(local_row < SEGMENT_HEIGHT as u64);
            let start = row * width;
            queue.write_buffer(
                &segment.buffer,
                local_row * row_bytes,
                bytemuck::cast_slice(&batch.powers[start..start + width]),
            );
            segment.valid_rows += 1;
            self.next_row += 1;
        }
    }

    pub(crate) fn row_time(&self, row: u64) -> f64 {
        self.descriptor.reference_time + row as f64 * self.row_period
    }

    /// Number of waterfall tile buffers currently allocated.
    pub fn allocated_segments(&self) -> u64 {
        self.segments.len() as u64
    }

    /// Unique display rows covered by the allocated tile segments.
    pub fn retained_rows(&self) -> u64 {
        let (Some(first), Some(last)) = (self.segments.front(), self.segments.back()) else {
            return 0;
        };
        (last.first_row + last.valid_rows as u64).saturating_sub(first.first_row)
    }

    pub(crate) fn memory_usage(&self) -> ClipMemory {
        ClipMemory {
            tile_bytes: self.segments.len() as u64 * tile_bytes(self.fft_size),
            processor_internal_bytes: self.processor_internal_bytes,
        }
    }

    pub(crate) fn steady_bytes_per_second(&self) -> u64 {
        steady_bytes_per_second(self.descriptor.sample_rate, self.descriptor.averaging_count)
    }
}

/// Per-clip rebuild progress (retained source chunks encoded versus total).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebuildProgress {
    pub clip_id: ClipId,
    pub processed: u64,
    pub total: u64,
}

impl RebuildProgress {
    pub fn percent(&self) -> u8 {
        if self.total == 0 {
            100
        } else {
            ((self.processed.min(self.total) * 100) / self.total) as u8
        }
    }
}

/// Overall progress across every in-flight rebuild, weighted by chunk count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebuildSummary {
    pub clips: usize,
    pub processed: u64,
    pub total: u64,
}

impl RebuildSummary {
    pub fn is_active(&self) -> bool {
        self.clips > 0
    }

    pub fn percent(&self) -> u8 {
        if self.total == 0 {
            100
        } else {
            ((self.processed.min(self.total) * 100) / self.total) as u8
        }
    }
}

/// GUI-side view of the worker-published spectrogram tiles and clip
/// interaction state.
pub struct DocumentGraphics {
    pub clips: BTreeMap<ClipId, ClipGraphics>,
    pub selected: BTreeSet<ClipId>,
    pub hovered: BTreeSet<ClipId>,
    pub draw_order: Vec<ClipId>,
    pub rebuilds: u64,
    pub last_error: Option<String>,
}

impl DocumentGraphics {
    pub fn new() -> Self {
        DocumentGraphics {
            clips: BTreeMap::new(),
            selected: BTreeSet::new(),
            hovered: BTreeSet::new(),
            draw_order: Vec::new(),
            rebuilds: 0,
            last_error: None,
        }
    }

    /// Apply core spectrogram metadata and upload any handed-off row batches
    /// into UI-owned rendering buffers.
    ///
    /// Spectrogram compute happens on the core thread; the caller takes the
    /// pending system-memory rows out of shared state under its lock and this
    /// method uploads them to the UI's own GPU device without holding it.
    pub fn process(
        &mut self,
        device: &Device,
        queue: &Queue,
        document: &Document,
        views: &HashMap<ClipId, Arc<SpectrogramViewMeta>>,
        batches: Vec<SpectrogramBatch>,
    ) {
        crate::SPECTROGRAM_PROCESS_CALLS.fetch_add(1, Ordering::Relaxed);
        self.clips.retain(|clip_id, _| {
            document.clips.contains_key(clip_id) && views.contains_key(clip_id)
        });
        for (clip_id, meta) in views {
            if !document.clips.contains_key(clip_id) {
                continue;
            }
            // Time moves keep the same core pipeline, generation, and row
            // numbering; only the descriptor's reference time shifts, which
            // `update_meta` applies to the retained rows in place.
            let needs_reset = self.clips.get(clip_id).is_none_or(|clip| {
                clip.generation != meta.generation
                    || clip.fft_size != meta.fft_size
                    || clip.row_period != meta.row_period
            });
            if needs_reset {
                self.clips
                    .insert(*clip_id, ClipGraphics::new(device, queue, meta));
            } else if let Some(clip) = self.clips.get_mut(clip_id) {
                clip.update_meta(meta);
            }
        }
        for batch in batches {
            if let Some(clip) = self.clips.get_mut(&batch.clip_id) {
                clip.append_batch(device, queue, &batch);
            }
        }
        self.last_error = self
            .clips
            .values()
            .find_map(|clip| clip.error.as_ref().cloned());
        self.draw_order
            .retain(|clip_id| self.clips.contains_key(clip_id));
        for clip_id in document.clips.keys() {
            if self.clips.contains_key(clip_id) && !self.draw_order.contains(clip_id) {
                self.draw_order.push(*clip_id);
            }
        }
    }

    pub fn reset_document_state(&mut self) {
        self.clips.clear();
        self.selected.clear();
        self.hovered.clear();
        self.draw_order.clear();
        self.last_error = None;
    }

    pub fn rebuild_progress(&self) -> Vec<RebuildProgress> {
        self.clips
            .iter()
            .filter_map(|(clip_id, graphics)| {
                let (processed, total) = graphics.rebuild_progress?;
                Some(RebuildProgress {
                    clip_id: *clip_id,
                    processed,
                    total,
                })
            })
            .collect()
    }

    pub fn rebuild_summary(&self) -> RebuildSummary {
        let progress = self.rebuild_progress();
        let mut summary = RebuildSummary {
            clips: progress.len(),
            ..Default::default()
        };
        for clip in progress {
            summary.processed = summary.processed.saturating_add(clip.processed);
            summary.total = summary.total.saturating_add(clip.total);
        }
        summary
    }

    pub fn bring_to_top(&mut self, clip_id: ClipId) {
        if let Some(pos) = self.draw_order.iter().position(|id| *id == clip_id) {
            self.draw_order.remove(pos);
            self.draw_order.push(clip_id);
        }
    }

    pub fn document_memory_usage(&self) -> (ClipMemory, u64) {
        let mut memory = ClipMemory::default();
        let mut bytes_per_second = 0u64;
        for clip in self.clips.values() {
            memory = memory.saturating_add(clip.memory_usage());
            bytes_per_second = bytes_per_second.saturating_add(clip.steady_bytes_per_second());
        }
        (memory, bytes_per_second)
    }

    /// Counted spectrogram memory for one clip, or zero before its pipeline
    /// publishes a view.
    pub fn clip_memory_usage(&self, clip_id: ClipId) -> ClipMemory {
        self.clips
            .get(&clip_id)
            .map_or_default(|clip| clip.memory_usage())
    }
}

impl ClipGraphics {
    pub fn draw(
        &self,
        ui: &mut egui::Ui,
        figure_painter: &egui::Painter,
        figure_rect: egui::Rect,
        viewport: &Viewport,
        is_selected: bool,
        is_hovered: bool,
        is_being_dragged: bool,
    ) -> (egui::Response, Option<egui::Response>, egui::Rect) {
        let y_top = viewport.screen_space_y(self.descriptor.freq_max());
        let y_bottom = viewport.screen_space_y(self.descriptor.freq_min());

        // Tile rectangles are figure-local, so cull fully off-screen tiles
        // against the figure size before they reach the vertex buffer.
        let viewport_width = figure_rect.width();
        let viewport_height = figure_rect.height();
        let draw_list = self
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.valid_rows > 0)
            .filter_map(|(index, segment)| {
                let is_last = index + 1 == self.segments.len();
                let end_row = if is_last {
                    segment.first_row + segment.valid_rows as u64
                } else {
                    // A full tile ends at its last row's instant; the next
                    // tile's duplicated first row covers the interval after it.
                    segment.first_row + segment.valid_rows.saturating_sub(1) as u64
                };
                let x_start = viewport.screen_space_x(self.row_time(segment.first_row));
                let x_end = viewport.screen_space_x(self.row_time(end_row));
                let visible = x_end >= 0.0
                    && x_start <= viewport_width
                    && y_bottom >= 0.0
                    && y_top <= viewport_height;
                visible.then(|| WaterfallDrawInfo {
                    rect: egui::Rect::from_min_max(
                        egui::pos2(x_start, y_top),
                        egui::pos2(x_end, y_bottom),
                    ),
                    buffer: segment.buffer.clone(),
                    spectrum_len: self.fft_size as u32,
                    valid_rows: segment.valid_rows,
                    levels: self.levels_buffer.clone(),
                })
            })
            .collect();

        let id = ui.scope_id().with("waterfall");

        // Draw waterfall
        figure_painter.add(egui_wgpu::Callback::new_paint_callback(
            figure_rect,
            Callback {
                id,
                frame: ui.ctx().cumulative_frame_nr(),
                viewport_size: figure_rect.size(),
                waterfall_chunks: draw_list,
            },
        ));

        // The clip's interaction rectangle and title bar always span the full
        // document duration, independent of how many waterfall tiles have been
        // computed so far.
        let clip_x_left = viewport.screen_space_x(self.descriptor.time(self.start_index as f64));
        let clip_x_right = viewport.screen_space_x(self.descriptor.time(self.end_index as f64));

        // Create interaction area for clip
        let clip_rect = Rect::from_min_max(
            figure_rect.min + egui::vec2(clip_x_left, y_top),
            figure_rect.min + egui::vec2(clip_x_right, y_bottom),
        );

        // Extend interaction area to include name bar above the clip
        let bar_height = CLIP_NAME_BAR_HEIGHT;
        let name_bar_rect = Rect::from_min_max(
            egui::pos2(clip_rect.min.x, clip_rect.min.y - bar_height),
            egui::pos2(clip_rect.max.x, clip_rect.min.y),
        );
        let clip_rect_with_bar =
            Rect::from_min_max(clip_rect.min - egui::vec2(0.0, bar_height), clip_rect.max);

        // Intersect with figure_rect to prevent interaction outside the visible area
        let clip_interact_rect = clip_rect_with_bar.intersect(figure_rect);
        let visible_name_bar_rect = name_bar_rect.intersect(figure_rect);

        let clip_interact_id = ui.scope_id().with("clip_interact");
        // The body senses clicks and drags for selection and processor
        // overlays; clip movement starts from the head bar above it. Processor
        // overlays are registered after this widget and keep pointer priority,
        // so a press on one never reaches the clip body.
        let response = ui.interact(
            clip_interact_rect,
            clip_interact_id,
            egui::Sense::click_and_drag(),
        );

        // Create separate interaction area for the head bar to enable dragging.
        // Only register it when the bar is visible or a drag is in progress so
        // an unselected, unhovered clip has no invisible interactive strip.
        let head_bar_response =
            if head_bar_is_interactive(is_selected, is_hovered, is_being_dragged) {
                let head_bar_id = ui.scope_id().with("clip_head_bar");
                Some(
                    ui.interact(
                        visible_name_bar_rect,
                        head_bar_id,
                        egui::Sense::click_and_drag(),
                    )
                    .on_hover_cursor(egui::CursorIcon::AllScroll),
                )
            } else {
                None
            };

        // The head bar is only registered once the clip is selected or hovered,
        // so apply the move cursor directly as soon as the pointer is over the
        // visible bar.
        let pointer_on_name_bar = ui
            .input(|i| i.pointer.hover_pos())
            .is_some_and(|pos| visible_name_bar_rect.contains(pos));
        if pointer_on_name_bar && response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::AllScroll);
        }

        // Draw border based on selection and hover state
        let stroke = if is_selected {
            // Selected clips get a brighter border
            egui::Stroke::new(2.0, ui.visuals().widgets.active.fg_stroke.color)
        } else if is_hovered {
            // Hovered clips get the standard hover color
            egui::Stroke::new(1.0, ui.visuals().widgets.hovered.bg_stroke.color)
        } else {
            // No border for non-selected, non-hovered clips
            egui::Stroke::NONE
        };

        if stroke != egui::Stroke::NONE {
            figure_painter.rect_stroke(clip_rect, 0.0, stroke, egui::StrokeKind::Outside);

            // Draw name bar above the clip
            let name_bar_rect = egui::Rect::from_min_max(
                egui::pos2(clip_rect.min.x, clip_rect.min.y - bar_height),
                egui::pos2(clip_rect.max.x, clip_rect.min.y),
            )
            .expand(stroke.width);

            // Fill the bar with the border color
            figure_painter.rect_filled(name_bar_rect, 0.0, stroke.color);

            // Calculate visible text area (keep onscreen)
            let visible_bar_rect = name_bar_rect.intersect(figure_rect);

            if visible_bar_rect.width() > 0.0 {
                // Create a rect for left-aligned text with padding
                let padding = 4.0;
                let text_rect = egui::Rect::from_min_max(
                    egui::pos2(visible_bar_rect.min.x + padding, visible_bar_rect.min.y),
                    egui::pos2(visible_bar_rect.max.x - padding, visible_bar_rect.max.y),
                );

                // Draw the flag icon followed by the clip name.
                let icon = match self.descriptor.direction {
                    ClipDirection::Receive => crate::ui_glyphs::INBOX,
                    ClipDirection::Transmit => crate::ui_glyphs::OUTBOX,
                };
                let title = format!("{icon} {}", self.descriptor.name);
                crate::ui::paint_elided_text(
                    &figure_painter,
                    text_rect,
                    &title,
                    egui::FontId::proportional(14.0),
                    egui::Color32::BLACK,
                    false,
                    false,
                );
            }
        }

        (response, head_bar_response, visible_name_bar_rect)
    }
}

/// The head bar only takes input when its name bar is visible (selected or
/// hovered) or while a clip drag is already in progress.
fn head_bar_is_interactive(is_selected: bool, is_hovered: bool, is_being_dragged: bool) -> bool {
    is_selected || is_hovered || is_being_dragged
}

/// Whether a clip should keep its hover state into the next frame.
///
/// The head bar is a separate widget registered above the body, so while the
/// pointer rests on the bar egui reports the bar as hovered and the body is
/// no longer hovered. Feeding the bar's own hover back into the hover set
/// keeps `head_bar_is_interactive` true on every frame instead of letting
/// the bar alternate between registered and unregistered.
pub fn clip_keeps_hover(
    body_hovered: bool,
    head_bar_hovered: bool,
    is_being_dragged: bool,
) -> bool {
    body_hovered || head_bar_hovered || is_being_dragged
}

///////////////////////////////////////////////////////////////////////////////

pub struct StaticResources {
    target_format: wgpu::TextureFormat,
    instances: HashMap<egui::Id, CanvasResources>,
}

impl StaticResources {
    /// Evict canvases that were not drawn in `frame` or the frame before it.
    ///
    /// The GUI calls this once per frame so resources are released even when
    /// the document draws no waterfall callback at all (last clip deleted,
    /// File > New, or opening a document with no clips). Relying on
    /// [`egui_wgpu::CallbackTrait::prepare`] alone left every previous canvas
    /// alive because an empty document never creates a callback.
    pub fn begin_frame(&mut self, frame: u64) {
        self.instances
            .retain(|_, resources| canvas_still_used(resources.last_used_frame, frame));
    }
}

struct CanvasResources {
    viewport_uniform_buffer: wgpu::Buffer,
    waterfall_renderer: WaterfallRenderer,
    /// Egui frame in which `prepare` last ran for this canvas.
    last_used_frame: u64,
}

/// Whether a canvas used at `last_used_frame` is still live at
/// `current_frame`.
///
/// An instance is kept when it was used in the current or the immediately
/// preceding frame, so a deleted clip's renderer resources are released one
/// frame after the clip stops being drawn.
fn canvas_still_used(last_used_frame: u64, current_frame: u64) -> bool {
    last_used_frame.saturating_add(1) >= current_frame
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewportUniforms {
    viewport_size: [f32; 2],
}

pub fn static_init(cc: &eframe::CreationContext<'_>) {
    let wgpu_render_state = cc.wgpu_render_state.as_ref().unwrap();
    let target_format = wgpu_render_state.target_format;

    wgpu_render_state
        .renderer
        .write()
        .callback_resources
        .insert(StaticResources {
            target_format,
            instances: HashMap::new(),
        });
}

struct Callback {
    id: egui::Id,
    frame: u64,
    viewport_size: egui::Vec2,
    waterfall_chunks: Vec<WaterfallDrawInfo>,
}

impl egui_wgpu::CallbackTrait for Callback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let static_resources: &mut StaticResources = callback_resources.get_mut().unwrap();
        let target_format = static_resources.target_format;

        // Release resources for canvases that were not drawn in this frame or
        // the previous one. A clip that is deleted or scrolled away leaves no
        // further `prepare` calls, so its entry ages out here. The GUI also
        // calls `begin_frame` each frame, which covers documents that draw no
        // callback at all.
        static_resources.begin_frame(self.frame);

        // Get or create canvas resources
        let resources = static_resources
            .instances
            .entry(self.id)
            .or_insert_with(|| {
                // Create uniform buffer
                let viewport_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewport Uniform Buffer"),
                    size: std::mem::size_of::<ViewportUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                // Create waterfall renderer
                let waterfall_renderer = WaterfallRenderer::new(device, target_format);

                CanvasResources {
                    viewport_uniform_buffer,
                    waterfall_renderer,
                    last_used_frame: self.frame,
                }
            });
        resources.last_used_frame = self.frame;

        // Update uniform buffer with viewport parameters
        let uniforms = ViewportUniforms {
            viewport_size: [self.viewport_size.x, self.viewport_size.y],
        };
        queue.write_buffer(
            &resources.viewport_uniform_buffer,
            0,
            bytemuck::cast_slice(&[uniforms]),
        );

        // Prepare waterfall draw calls
        resources.waterfall_renderer.prepare(
            &self.waterfall_chunks,
            device,
            queue,
            &resources.viewport_uniform_buffer,
        );

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let static_resources: &StaticResources = callback_resources.get().unwrap();

        if let Some(resources) = static_resources.instances.get(&self.id) {
            // Draw waterfall
            resources.waterfall_renderer.render(render_pass);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_instances_age_out_one_frame_after_the_last_use() {
        assert!(canvas_still_used(10, 10));
        assert!(canvas_still_used(10, 11));
        assert!(!canvas_still_used(10, 12));
    }

    #[test]
    fn head_bar_is_inert_until_visible_or_dragging() {
        assert!(!head_bar_is_interactive(false, false, false));
        assert!(head_bar_is_interactive(true, false, false));
        assert!(head_bar_is_interactive(false, true, false));
        assert!(head_bar_is_interactive(false, false, true));
    }

    #[test]
    fn head_bar_hover_and_drag_keep_the_clip_hovered() {
        assert!(!clip_keeps_hover(false, false, false));
        assert!(clip_keeps_hover(true, false, false));
        assert!(clip_keeps_hover(false, true, false));
        assert!(clip_keeps_hover(false, false, true));
    }

    #[test]
    fn rebuild_summary_percentages() {
        let progress = RebuildProgress {
            clip_id: 1,
            processed: 25,
            total: 100,
        };
        assert_eq!(progress.percent(), 25);
        let summary = RebuildSummary {
            clips: 1,
            processed: 1,
            total: 4,
        };
        assert!(summary.is_active());
        assert_eq!(summary.percent(), 25);
        assert_eq!(RebuildSummary::default().percent(), 100);
    }
}
