//! GPU resources and egui paint callback for the map panel.
//!
//! All map geometry is uploaded once when the map opens. Per-frame drawing
//! only updates a 32-byte view uniform; vertex shaders transform lon/lat
//! positions and expand line/point quads in screen space.

use super::source::{
    LINE_ADMIN1, LINE_COUNTRIES, LINE_LAKES, LINE_LAYER_COUNT, LINE_RIVERS, LINE_ROADS, MapGeometry,
};
use std::ops::Range;
use std::sync::Arc;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    view_x: [f32; 4],
    view_y: [f32; 4],
    view_z: [f32; 4],
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct StyleUniform {
    color: [f32; 4],
    params: [f32; 4],
}

/// View parameters for one map render (panel callback or offscreen PNG).
#[derive(Clone, Copy, Debug)]
pub struct MapViewParams {
    pub center_lon: f32,
    pub center_lat: f32,
    /// Logical points per degree at the globe center.
    pub scale: f32,
    pub pixels_per_point: f32,
    pub viewport_width: f32,
    pub viewport_height: f32,
}

fn srgb_color(r: u8, g: u8, b: u8, a: u8) -> [f32; 4] {
    [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

fn create_style(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    color: [u8; 4],
    params: [f32; 4],
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let uniform = StyleUniform {
        color: srgb_color(color[0], color[1], color[2], color[3]),
        params,
    };
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<StyleUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&[uniform]));
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    (buffer, bind_group)
}

struct MapStyles {
    land_fill: wgpu::BindGroup,
    lake_fill: wgpu::BindGroup,
    lines: [wgpu::BindGroup; LINE_LAYER_COUNT],
    places: wgpu::BindGroup,
}

/// GPU-resident map geometry and pipelines for one open map panel.
pub struct MapGpuData {
    ocean_pipeline: wgpu::RenderPipeline,
    fill_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    point_pipeline: wgpu::RenderPipeline,
    view_buffer: wgpu::Buffer,
    view_bind_group: wgpu::BindGroup,
    fill_vertex_buffer: wgpu::Buffer,
    fill_index_buffer: wgpu::Buffer,
    country_indices: Range<u32>,
    lake_indices: Range<u32>,
    _line_buffer: wgpu::Buffer,
    _line_min_zoom_buffer: wgpu::Buffer,
    line_bind_group: wgpu::BindGroup,
    _place_buffer: wgpu::Buffer,
    place_bind_group: wgpu::BindGroup,
    place_count: u32,
    line_ranges: [Range<u32>; LINE_LAYER_COUNT],
    styles: MapStyles,
    _style_buffers: Vec<wgpu::Buffer>,
    memory_bytes: u64,
}

impl MapGpuData {
    /// Create pipelines and upload all map geometry. The CPU geometry can be
    /// dropped after this returns; only the place labels remain on the CPU.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        geometry: &MapGeometry,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Map Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("map_shader.wgsl").into()),
        });

        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Map View Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let style_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Map Style Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Map Storage Bind Group Layout"),
            entries: &[storage_entry(0), storage_entry(1)],
        });

        let fill_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Map Fill Pipeline Layout"),
            bind_group_layouts: &[Some(&view_layout), Some(&style_layout)],
            immediate_size: 0,
        });
        let ocean_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Map Ocean Pipeline Layout"),
                bind_group_layouts: &[Some(&view_layout)],
                immediate_size: 0,
            });
        let geometry_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Map Geometry Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&view_layout),
                    Some(&style_layout),
                    Some(&storage_layout),
                ],
                immediate_size: 0,
            });

        let pipeline =
            |label: &str,
             layout: &wgpu::PipelineLayout,
             vertex_entry: &str,
             fragment_entry: &str,
             topology: wgpu::PrimitiveTopology,
             vertex_buffers: &[Option<wgpu::VertexBufferLayout>]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex_entry),
                        buffers: vertex_buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment_entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology,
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
                })
            };

        let ocean_pipeline = pipeline(
            "Map Ocean Pipeline",
            &ocean_pipeline_layout,
            "ocean_vs",
            "ocean_fs",
            wgpu::PrimitiveTopology::TriangleList,
            &[],
        );
        let fill_pipeline = pipeline(
            "Map Fill Pipeline",
            &fill_pipeline_layout,
            "fill_vs",
            "fill_fs",
            wgpu::PrimitiveTopology::TriangleList,
            &[Some(wgpu::VertexBufferLayout {
                array_stride: (2 * std::mem::size_of::<f32>()) as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                }],
            })],
        );
        let line_pipeline = pipeline(
            "Map Line Pipeline",
            &geometry_pipeline_layout,
            "line_vs",
            "line_fs",
            wgpu::PrimitiveTopology::TriangleStrip,
            &[],
        );
        let point_pipeline = pipeline(
            "Map Point Pipeline",
            &geometry_pipeline_layout,
            "point_vs",
            "point_fs",
            wgpu::PrimitiveTopology::TriangleStrip,
            &[],
        );

        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Map View Uniform Buffer"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Map View Bind Group"),
            layout: &view_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: view_buffer.as_entire_binding(),
            }],
        });

        let fill_vertex_buffer = upload_buffer(
            device,
            queue,
            "Map Fill Vertex Buffer",
            wgpu::BufferUsages::VERTEX,
            bytemuck::cast_slice(&geometry.fill_vertices),
            8,
        );
        let fill_index_buffer = upload_buffer(
            device,
            queue,
            "Map Fill Index Buffer",
            wgpu::BufferUsages::INDEX,
            bytemuck::cast_slice(&geometry.fill_indices),
            4,
        );
        let line_buffer = upload_buffer(
            device,
            queue,
            "Map Line Storage Buffer",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&geometry.lines),
            16,
        );
        let line_min_zoom_buffer = upload_buffer(
            device,
            queue,
            "Map Line Min Zoom Buffer",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&geometry.line_min_zoom),
            4,
        );
        let place_buffer = upload_buffer(
            device,
            queue,
            "Map Place Storage Buffer",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&geometry.places),
            16,
        );

        let line_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Map Line Bind Group"),
            layout: &storage_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: line_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: line_min_zoom_buffer.as_entire_binding(),
                },
            ],
        });
        let place_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Map Place Bind Group"),
            layout: &storage_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: place_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: line_min_zoom_buffer.as_entire_binding(),
                },
            ],
        });

        let mut style_buffers = Vec::new();
        let mut style = |label: &str, color: [u8; 4], params: [f32; 4]| {
            let (buffer, bind_group) =
                create_style(device, queue, &style_layout, label, color, params);
            style_buffers.push(buffer);
            bind_group
        };

        let land_fill = style("Map Land Fill Style", [0, 0, 0, 255], [0.0, 0.0, 0.0, 0.0]);
        let lake_fill = style(
            "Map Lake Fill Style",
            [52, 52, 52, 255],
            [0.0, 0.0, 0.0, 0.0],
        );

        let line_styles = [
            (LINE_COUNTRIES, [220, 220, 220, 240], 0.9_f32),
            (LINE_ADMIN1, [150, 150, 150, 210], 0.55_f32),
            (LINE_RIVERS, [255, 255, 255, 225], 0.75_f32),
            (LINE_LAKES, [255, 255, 255, 225], 0.55_f32),
            (LINE_ROADS, [92, 92, 92, 210], 0.45_f32),
        ];
        let mut built_styles: Vec<Option<wgpu::BindGroup>> =
            (0..LINE_LAYER_COUNT).map(|_| None).collect();
        for (layer, color, width) in line_styles {
            let offset = geometry.line_ranges[layer].start as f32;
            let bind_group = style(
                match layer {
                    LINE_COUNTRIES => "Map Country Border Style",
                    LINE_ADMIN1 => "Map Admin 1 Border Style",
                    LINE_RIVERS => "Map River Style",
                    LINE_LAKES => "Map Lake Outline Style",
                    LINE_ROADS => "Map Road Style",
                    _ => "Map Line Style",
                },
                color,
                [width, 0.0, offset, 0.0],
            );
            built_styles[layer] = Some(bind_group);
        }
        let line_bindings: [wgpu::BindGroup; LINE_LAYER_COUNT] =
            std::array::from_fn(|index| built_styles[index].take().expect("line style built"));

        let places = style(
            "Map Place Style",
            [255, 255, 255, 255],
            [2.0, 0.0, 0.0, 0.0],
        );

        let line_ranges = geometry.line_ranges.clone();
        let place_count = geometry.places.len() as u32;
        let memory_bytes = view_buffer.size()
            + fill_vertex_buffer.size()
            + fill_index_buffer.size()
            + line_buffer.size()
            + line_min_zoom_buffer.size()
            + place_buffer.size()
            + style_buffers.iter().map(wgpu::Buffer::size).sum::<u64>();

        Self {
            ocean_pipeline,
            fill_pipeline,
            line_pipeline,
            point_pipeline,
            view_buffer,
            view_bind_group,
            fill_vertex_buffer,
            fill_index_buffer,
            country_indices: geometry.country_indices.clone(),
            lake_indices: geometry.lake_indices.clone(),
            _line_buffer: line_buffer,
            _line_min_zoom_buffer: line_min_zoom_buffer,
            line_bind_group,
            _place_buffer: place_buffer,
            place_bind_group,
            place_count,
            line_ranges,
            styles: MapStyles {
                land_fill,
                lake_fill,
                lines: line_bindings,
                places,
            },
            _style_buffers: style_buffers,
            memory_bytes,
        }
    }

    /// Retained GPU buffer bytes; place-label bytes are added by the panel.
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn write_view(&self, queue: &wgpu::Queue, view: &MapViewParams) {
        let lon = (view.center_lon as f64).to_radians();
        let lat = (view.center_lat as f64).to_radians();
        let east = [-lon.sin(), lon.cos(), 0.0];
        let north = [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()];
        let forward = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
        let radius_px = view.scale.max(1e-6) as f64 * 180.0 / std::f64::consts::PI;
        let uniform = ViewUniform {
            view_x: [east[0] as f32, east[1] as f32, east[2] as f32, 0.0],
            view_y: [north[0] as f32, north[1] as f32, north[2] as f32, 0.0],
            view_z: [forward[0] as f32, forward[1] as f32, forward[2] as f32, 0.0],
            viewport: [
                view.viewport_width.max(1.0),
                view.viewport_height.max(1.0),
                view.pixels_per_point.max(1.0),
                radius_px as f32,
            ],
        };
        queue.write_buffer(&self.view_buffer, 0, bytemuck::cast_slice(&[uniform]));
    }

    pub fn render(&self, render_pass: &mut wgpu::RenderPass) {
        render_pass.set_pipeline(&self.ocean_pipeline);
        render_pass.set_bind_group(0, &self.view_bind_group, &[]);
        render_pass.draw(0..3, 0..1);

        render_pass.set_pipeline(&self.fill_pipeline);
        render_pass.set_bind_group(0, &self.view_bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.fill_vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.fill_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        if !self.country_indices.is_empty() {
            render_pass.set_bind_group(1, &self.styles.land_fill, &[]);
            render_pass.draw_indexed(self.country_indices.clone(), 0, 0..1);
        }
        if !self.lake_indices.is_empty() {
            render_pass.set_bind_group(1, &self.styles.lake_fill, &[]);
            render_pass.draw_indexed(self.lake_indices.clone(), 0, 0..1);
        }

        render_pass.set_pipeline(&self.line_pipeline);
        render_pass.set_bind_group(0, &self.view_bind_group, &[]);
        render_pass.set_bind_group(2, &self.line_bind_group, &[]);
        for (range, style) in self.line_ranges.iter().zip(self.styles.lines.iter()) {
            let count = range.end.saturating_sub(range.start);
            if count == 0 {
                continue;
            }
            render_pass.set_bind_group(1, style, &[]);
            render_pass.draw(0..4, 0..count);
        }

        if self.place_count > 0 {
            render_pass.set_pipeline(&self.point_pipeline);
            render_pass.set_bind_group(0, &self.view_bind_group, &[]);
            render_pass.set_bind_group(1, &self.styles.places, &[]);
            render_pass.set_bind_group(2, &self.place_bind_group, &[]);
            render_pass.draw(0..4, 0..self.place_count);
        }
    }
}

fn upload_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
    minimum_size: u64,
) -> wgpu::Buffer {
    let size = (bytes.len() as u64).max(minimum_size);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

/// Render map geometry for a given view to RGBA8 PNG bytes using an offscreen
/// `Rgba8Unorm` target. Used by the headless/GUI MCP `map_render_png` tool.
pub fn render_map_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    geometry: &MapGeometry,
    view: MapViewParams,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be greater than zero".to_string());
    }
    let gpu = MapGpuData::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, geometry);
    let rgba = gpu.render_rgba8(device, queue, view, width, height)?;
    encode_png(width, height, &rgba)
}

impl MapGpuData {
    fn render_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: MapViewParams,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        self.write_view(queue, &view);
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Map PNG Texture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let buffer_size = bytes_per_row as u64 * height as u64;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Map PNG Readback Buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Map PNG Encoder"),
        });
        {
            let background = wgpu::Color {
                r: 27.0 / 255.0,
                g: 27.0 / 255.0,
                b: 27.0 / 255.0,
                a: 1.0,
            };
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Map PNG Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(background),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass;
            self.render(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        match receiver.recv() {
            Ok(Ok(())) => {
                let data = slice
                    .get_mapped_range()
                    .map_err(|error| error.to_string())?;
                let row_bytes = width as usize * 4;
                let mut rgba = Vec::with_capacity(row_bytes * height as usize);
                for row in 0..height as usize {
                    let start = row * bytes_per_row as usize;
                    rgba.extend_from_slice(&data[start..start + row_bytes]);
                }
                drop(data);
                readback.unmap();
                Ok(rgba)
            }
            Ok(Err(error)) => Err(error.to_string()),
            Err(error) => Err(error.to_string()),
        }
    }
}

fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
        writer
            .write_image_data(rgba)
            .map_err(|error| error.to_string())?;
        writer.finish().map_err(|error| error.to_string())?;
    }
    Ok(bytes)
}

/// egui paint callback holding the map's GPU resources for the current frame.
#[cfg(feature = "ui")]
pub struct MapCallback {
    pub gpu: Arc<MapGpuData>,
    pub view: MapViewParams,
}

#[cfg(feature = "ui")]
impl egui_wgpu::CallbackTrait for MapCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        _callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.gpu.write_view(queue, &self.view);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &egui_wgpu::CallbackResources,
    ) {
        self.gpu.render(render_pass);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn map_shader_parses_and_validates() {
        let source = include_str!("map_shader.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    }
}
