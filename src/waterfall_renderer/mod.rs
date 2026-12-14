use eframe::wgpu;
use std::ops::Range;

const BUFFER_LEN: usize = 4096;

/// Everything needed to draw one tile of a clip's waterfall.
///
/// A tile owns a storage buffer of `valid_rows * spectrum_len` `f32` powers.
/// Tiles are drawn as non-overlapping quads; the first row of a tile is a
/// duplicate of the previous tile's last row, so the shared boundary is
/// continuous without cross-tile filtering.
#[derive(Debug, Clone)]
pub struct WaterfallDrawInfo {
    pub rect: egui::Rect, // in figure-local pixel coordinates
    pub buffer: wgpu::Buffer,
    pub spectrum_len: u32,
    pub valid_rows: u32,
    pub min_db: f32,
    pub max_db: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct WaterfallVertex {
    position: [f32; 2],
    uv: [f32; 2],
    db_range: [f32; 2],
    dims: [f32; 2],
}

pub struct WaterfallRenderer {
    render_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    vertex_buffer: wgpu::Buffer,
    vertices: Vec<WaterfallVertex>,
    draw_calls: Vec<DrawCall>,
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
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 3,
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

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Vertex Buffer"),
            size: (BUFFER_LEN * std::mem::size_of::<WaterfallVertex>() * 6) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            render_pipeline,
            bind_group_layout,
            vertex_buffer,
            vertices: vec![],
            draw_calls: vec![],
        }
    }

    pub fn prepare(
        &mut self,
        chunks: Vec<WaterfallDrawInfo>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform_buffer: &wgpu::Buffer,
    ) {
        self.draw_calls.clear();
        self.vertices.clear();

        for chunk in chunks {
            let x_left = chunk.rect.min.x;
            let x_right = chunk.rect.max.x;
            let y_top = chunk.rect.min.y;
            let y_bottom = chunk.rect.max.y;

            let db_range = [chunk.min_db, chunk.max_db];
            let dims = [chunk.valid_rows as f32, chunk.spectrum_len as f32];

            let vertices_start = self.vertices.len();
            self.vertices.push(WaterfallVertex {
                position: [x_left, y_top],
                uv: [0., 1.],
                db_range,
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_top],
                uv: [1., 1.],
                db_range,
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_left, y_bottom],
                uv: [0., 0.],
                db_range,
                dims,
            });

            self.vertices.push(WaterfallVertex {
                position: [x_left, y_bottom],
                uv: [0., 0.],
                db_range,
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_top],
                uv: [1., 1.],
                db_range,
                dims,
            });
            self.vertices.push(WaterfallVertex {
                position: [x_right, y_bottom],
                uv: [1., 0.],
                db_range,
                dims,
            });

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
                ],
            });

            self.draw_calls.push(DrawCall {
                vertices_range: vertices_start as u32..self.vertices.len() as u32,
                bind_group,
            });
        }

        if !self.vertices.is_empty() {
            queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&self.vertices));
        }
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
