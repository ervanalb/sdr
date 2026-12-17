use eframe::wgpu;
use std::collections::HashMap;
use std::ops::Range;

/// Initial vertex-buffer capacity, in tiles.
const BUFFER_LEN: usize = 4096;

/// Hard cap on the number of tiles submitted in one frame.
///
/// Tiles are six vertices each, so this bounds the vertex buffer at about
/// `MAX_TILES * 6 * size_of::<WaterfallVertex>()` (12 MiB at 65,536 tiles).
/// Longer clips are clamped and the most recent tiles are drawn.
const MAX_TILES: usize = 65536;

const VERTICES_PER_TILE: usize = 6;

fn vertex_buffer_size(tiles: usize) -> u64 {
    (tiles * VERTICES_PER_TILE * std::mem::size_of::<WaterfallVertex>()) as u64
}

fn create_vertex_buffer(device: &wgpu::Device, tiles: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Waterfall Vertex Buffer"),
        size: vertex_buffer_size(tiles),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Returns the range of input tiles to draw when only `max_tiles` fit.
///
/// The most recent tiles are kept because a clip's newest data is the part a
/// live or panned view is most likely to show.
fn tiles_to_draw(total: usize, max_tiles: usize) -> Range<usize> {
    let start = total.saturating_sub(max_tiles);
    start..total
}

/// Everything needed to draw one tile of a clip's waterfall.
///
/// A tile owns a storage buffer of `valid_rows * spectrum_len` `f32` powers.
/// Tiles are drawn as non-overlapping quads; the first row of a tile is a
/// duplicate of the previous tile's last row, so the shared boundary is
/// continuous without cross-tile filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallDrawInfo {
    pub rect: egui::Rect, // in figure-local pixel coordinates
    pub buffer: wgpu::Buffer,
    pub spectrum_len: u32,
    pub valid_rows: u32,
    /// Adaptive display levels: `[state_min, state_max, min_db, max_db]`.
    pub levels: wgpu::Buffer,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct WaterfallVertex {
    position: [f32; 2],
    uv: [f32; 2],
    dims: [f32; 2],
}

pub struct WaterfallRenderer {
    render_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    vertex_buffer: wgpu::Buffer,
    /// Vertex-buffer capacity in tiles.
    vertex_capacity: usize,
    vertices: Vec<WaterfallVertex>,
    draw_calls: Vec<DrawCall>,
    /// Geometry from the last `prepare`. Repeating it needs no GPU work.
    cached_chunks: Vec<WaterfallDrawInfo>,
    /// Bind groups keyed by the uniform, levels, and segment buffers they
    /// bind. The adaptive levels live in a per-clip buffer the shader reads,
    /// so level changes invalidate neither vertices nor bind groups.
    bind_groups: HashMap<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer), wgpu::BindGroup>,
    /// Number of full vertex-buffer uploads, for cache tests.
    #[cfg(test)]
    vertex_uploads: u64,
    /// Whether the tile limit has already been logged for the current
    /// over-limit streak, so the warning is not repeated every frame.
    tile_limit_reported: bool,
}

impl WaterfallRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Waterfall Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("waterfall_shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Waterfall Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Waterfall Pipeline Layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Waterfall Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<WaterfallVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 8,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 16,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let vertex_buffer = create_vertex_buffer(device, BUFFER_LEN);

        Self {
            render_pipeline,
            bind_group_layout,
            vertex_buffer,
            vertex_capacity: BUFFER_LEN,
            vertices: vec![],
            draw_calls: vec![],
            cached_chunks: vec![],
            bind_groups: HashMap::new(),
            #[cfg(test)]
            vertex_uploads: 0,
            tile_limit_reported: false,
        }
    }

    pub fn prepare(
        &mut self,
        chunks: &[WaterfallDrawInfo],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform_buffer: &wgpu::Buffer,
    ) {
        // The same visible geometry as last frame renders identically from the
        // buffers already uploaded, so skip all driver work.
        if chunks == self.cached_chunks.as_slice() {
            return;
        }

        self.draw_calls.clear();
        self.vertices.clear();

        // Bound the tile count by both the explicit limit and the device's
        // maximum buffer size. Drop the oldest tiles when clamping.
        let device_max_tiles =
            (device.limits().max_buffer_size / vertex_buffer_size(1)).max(1) as usize;
        let max_tiles = MAX_TILES.min(device_max_tiles);
        let draw_start = tiles_to_draw(chunks.len(), max_tiles).start;
        if draw_start > 0 {
            if !self.tile_limit_reported {
                log::warn!(
                    "waterfall tile count {} exceeds the {max_tiles}-tile limit; \
                     drawing the most recent {} tiles",
                    chunks.len(),
                    chunks.len() - draw_start,
                );
                self.tile_limit_reported = true;
            }
        } else {
            self.tile_limit_reported = false;
        }

        // Grow the vertex buffer to the tiles actually drawn. Growth doubles
        // to avoid reallocating on every small increase, and never exceeds
        // `max_tiles` because the input has already been clamped there.
        let needed_tiles = chunks.len() - draw_start;
        if needed_tiles > self.vertex_capacity {
            let new_capacity = needed_tiles.next_power_of_two().min(max_tiles);
            self.vertex_buffer = create_vertex_buffer(device, new_capacity);
            self.vertex_capacity = new_capacity;
        }

        let mut next_bind_groups = HashMap::with_capacity(chunks.len() - draw_start);
        for chunk in chunks.iter().skip(draw_start) {
            let x_left = chunk.rect.min.x;
            let x_right = chunk.rect.max.x;
            let y_top = chunk.rect.min.y;
            let y_bottom = chunk.rect.max.y;

            let dims = [chunk.valid_rows as f32, chunk.spectrum_len as f32];

            let vertices_start = self.vertices.len();
            self.vertices.push(WaterfallVertex {
                position: [x_left, y_top],
                uv: [0., 1.],
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_top],
                uv: [1., 1.],
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_left, y_bottom],
                uv: [0., 0.],
                dims,
            });

            self.vertices.push(WaterfallVertex {
                position: [x_left, y_bottom],
                uv: [0., 0.],
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_top],
                uv: [1., 1.],
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_bottom],
                uv: [1., 0.],
                dims,
            });

            let key = (
                uniform_buffer.clone(),
                chunk.levels.clone(),
                chunk.buffer.clone(),
            );
            let bind_group = match self.bind_groups.get(&key) {
                Some(bind_group) => bind_group.clone(),
                None => {
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Waterfall Bind Group"),
                        layout: &self.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.levels.as_entire_binding(),
                            },
                        ],
                    });
                    self.bind_groups.insert(key.clone(), bind_group.clone());
                    bind_group
                }
            };
            next_bind_groups.insert(key, bind_group.clone());

            self.draw_calls.push(DrawCall {
                vertices_range: vertices_start as u32..self.vertices.len() as u32,
                bind_group,
            });
        }
        // Retain only the bind groups for the segments drawn this frame.
        self.bind_groups = next_bind_groups;

        debug_assert!(
            self.vertices.len() <= self.vertex_capacity * VERTICES_PER_TILE,
            "waterfall vertices {} exceed buffer capacity {} tiles",
            self.vertices.len(),
            self.vertex_capacity,
        );
        if !self.vertices.is_empty() {
            queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&self.vertices));
            #[cfg(test)]
            {
                self.vertex_uploads += 1;
            }
        }
        self.cached_chunks = chunks.to_vec();
    }

    pub fn render(&self, render_pass: &mut wgpu::RenderPass) {
        render_pass.set_pipeline(&self.render_pipeline);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));

        for draw_call in &self.draw_calls {
            render_pass.set_bind_group(0, &draw_call.bind_group, &[]);
            render_pass.draw(draw_call.vertices_range.clone(), 0..1);
        }
    }
}

pub struct DrawCall {
    pub vertices_range: Range<u32>,
    pub bind_group: wgpu::BindGroup,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_to_draw_keeps_the_most_recent_tiles_at_the_limit() {
        assert_eq!(tiles_to_draw(0, 10), 0..0);
        assert_eq!(tiles_to_draw(10, 10), 0..10);
        assert_eq!(tiles_to_draw(11, 10), 1..11);
        assert_eq!(tiles_to_draw(MAX_TILES + 25, MAX_TILES), 25..MAX_TILES + 25);
    }

    #[test]
    fn prepare_grows_the_vertex_buffer_past_the_initial_capacity() {
        let _ = env_logger::builder().is_test(true).try_init();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("no GPU adapter, skipping waterfall buffer growth test: {error}");
                return;
            }
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr waterfall buffer growth test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("device");

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test viewport uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_data = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test tile data"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let levels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test levels"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // More tiles than the renderer's original fixed capacity of 4096.
        let tile_count = BUFFER_LEN + 17;
        let chunks: Vec<WaterfallDrawInfo> = (0..tile_count)
            .map(|index| {
                let x = index as f32;
                WaterfallDrawInfo {
                    rect: egui::Rect::from_min_max(egui::pos2(x, 0.0), egui::pos2(x + 1.0, 1.0)),
                    buffer: tile_data.clone(),
                    spectrum_len: 64,
                    valid_rows: 2,
                    levels: levels.clone(),
                }
            })
            .collect();

        let mut renderer = WaterfallRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.prepare(&chunks, &device, &queue, &uniform_buffer);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let validation_error = pollster::block_on(error_scope.pop());
        assert!(
            validation_error.is_none(),
            "prepare raised a validation error: {validation_error:?}"
        );

        assert_eq!(renderer.draw_calls.len(), tile_count);
        assert_eq!(renderer.vertices.len(), tile_count * VERTICES_PER_TILE);
        assert!(renderer.vertex_capacity >= tile_count);
        assert_eq!(
            renderer.vertex_buffer.size(),
            vertex_buffer_size(renderer.vertex_capacity)
        );
        assert!(renderer.vertex_buffer.size() >= vertex_buffer_size(tile_count));
        for draw_call in &renderer.draw_calls {
            assert!(draw_call.vertices_range.end as usize <= renderer.vertices.len());
            assert!(
                draw_call.vertices_range.end as usize
                    <= renderer.vertex_capacity * VERTICES_PER_TILE
            );
        }
    }

    #[test]
    fn prepare_reuses_bind_groups_and_skips_unchanged_uploads() {
        let _ = env_logger::builder().is_test(true).try_init();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("no GPU adapter, skipping waterfall cache test: {error}");
                return;
            }
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr waterfall cache test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("device");

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test viewport uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let levels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test levels"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let draw_info = |buffer: wgpu::Buffer, x: f32, valid_rows: u32| WaterfallDrawInfo {
            rect: egui::Rect::from_min_max(egui::pos2(x, 0.0), egui::pos2(x + 1.0, 1.0)),
            buffer,
            spectrum_len: 64,
            valid_rows,
            levels: levels.clone(),
        };

        let tile_a = tile("tile a");
        let tile_b = tile("tile b");
        let chunks = vec![
            draw_info(tile_a.clone(), 0.0, 2),
            draw_info(tile_b.clone(), 1.0, 3),
        ];

        let mut renderer = WaterfallRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        renderer.prepare(&chunks, &device, &queue, &uniform_buffer);
        assert_eq!(renderer.vertex_uploads, 1);
        let first_bind_group = renderer.draw_calls[0].bind_group.clone();
        let second_bind_group = renderer.draw_calls[1].bind_group.clone();

        // An unchanged frame performs no upload and creates no bind groups.
        renderer.prepare(&chunks, &device, &queue, &uniform_buffer);
        assert_eq!(
            renderer.vertex_uploads, 1,
            "unchanged frame must not upload"
        );
        assert_eq!(renderer.draw_calls[0].bind_group, first_bind_group);
        assert_eq!(renderer.draw_calls[1].bind_group, second_bind_group);

        // New rows dirty the vertices but keep both segment bind groups.
        let mut grown = chunks.clone();
        grown[1].valid_rows = 4;
        renderer.prepare(&grown, &device, &queue, &uniform_buffer);
        assert_eq!(renderer.vertex_uploads, 2);
        assert_eq!(renderer.draw_calls[0].bind_group, first_bind_group);
        assert_eq!(renderer.draw_calls[1].bind_group, second_bind_group);

        // Replacing a segment creates only the bind group for the new buffer.
        let tile_c = tile("tile c");
        let mut replaced = chunks.clone();
        replaced[0].buffer = tile_c;
        renderer.prepare(&replaced, &device, &queue, &uniform_buffer);
        assert_eq!(renderer.vertex_uploads, 3);
        assert_ne!(renderer.draw_calls[0].bind_group, first_bind_group);
        assert_eq!(renderer.draw_calls[1].bind_group, second_bind_group);
        assert_eq!(renderer.bind_groups.len(), 2, "removed segment is evicted");
    }

    #[test]
    fn render_pipeline_builds() {
        let _ = env_logger::builder().is_test(true).try_init();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("no GPU adapter, skipping waterfall render test: {error}");
                return;
            }
        };
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("sdr waterfall render test"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .expect("device");
        let _renderer = WaterfallRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    }
}
