//! GPU-resident adaptive display levels for a waterfall clip.
//!
//! The row quantile reduction reports a low and high dB value per display
//! row. [`SpectrogramLevels`] smooths those values across batches with an
//! exponential moving average and writes the rendered `min_db`/`max_db` pair
//! into a small storage buffer that the waterfall shader reads directly. The
//! smoothing state never leaves the GPU, so a batch submission needs no
//! readback or device wait.
//!
//! # Buffer layout
//!
//! The level buffer holds four `f32` values:
//!
//! | index | meaning |
//! |-------|---------|
//! | 0 | smoothed low level (EMA state) |
//! | 1 | smoothed high level (EMA state) |
//! | 2 | rendered `min_db` |
//! | 3 | rendered `max_db` |
//!
//! The state starts at `NaN` so the first batch initializes it instead of
//! blending. Until then, and whenever the state is not a finite pair, the
//! rendered values fall back to `-100`/`-20` dB, matching a clip that has not
//! produced a row yet.
//!
//! # Semantics
//!
//! Each input row is clamped to `[db_floor, db_ceiling]`. Rows whose high
//! quantile lies in the lowest histogram bin carry no signal (for example
//! zero-padded samples outside a clip's retained time range) and leave the
//! state unchanged, so silent padding cannot drag the display levels to the
//! floor. When both state values are finite and `min <= max`, the state moves
//! toward the new pair by `alpha`; otherwise the pair replaces the state. A
//! high value less than one dB above the low value is raised to `low + 1.0`.
//! Rows are processed in submission order by a single invocation, so the
//! arithmetic order matches a sequential CPU implementation.

use wgpu::{Buffer, BufferUsages, Device};

use crate::spectrogram_config::{ADAPTIVE_QUANTILE_BINS, F32_BYTES, LEVEL_BUFFER_BYTES};

/// Rendered low level before any row has been processed.
pub const DEFAULT_MIN_DB: f32 = -100.0;
/// Rendered high level before any row has been processed.
pub const DEFAULT_MAX_DB: f32 = -20.0;

pub struct SpectrogramLevels {
    buffer: Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Device pipeline shared by every clip with the same smoothing coefficient
/// and dB bounds.
///
/// The coefficient and bounds are baked into the shader, so the pipeline is
/// keyed by them. Each [`SpectrogramLevels`] still owns its level buffer, which
/// carries the per-clip smoothing state.
#[derive(Debug)]
pub struct SpectrogramLevelsPipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl SpectrogramLevelsPipeline {
    /// Build the smoothing pipeline for a coefficient and dB bounds.
    ///
    /// `alpha` is the per-row EMA coefficient and the dB bounds define the
    /// clamp range.
    pub fn new(device: &Device, alpha: f32, db_floor: f32, db_ceiling: f32) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Waterfall Levels Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Waterfall Levels Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Waterfall Levels Shader"),
            source: wgpu::ShaderSource::Wgsl(level_shader(alpha, db_floor, db_ceiling).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Waterfall Levels Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            pipeline,
        }
    }
}

impl SpectrogramLevels {
    /// Build a per-clip levels buffer around a shared device pipeline.
    pub fn with_pipeline(
        device: &Device,
        pipeline: &SpectrogramLevelsPipeline,
    ) -> SpectrogramLevels {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Waterfall Levels Buffer"),
            size: LEVEL_BUFFER_BYTES,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let initial = [f32::NAN, f32::NAN, DEFAULT_MIN_DB, DEFAULT_MAX_DB];
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("levels buffer map")
            .copy_from_slice(bytemuck::cast_slice(&initial));
        buffer.unmap();

        SpectrogramLevels {
            buffer,
            bind_group_layout: pipeline.bind_group_layout.clone(),
            pipeline: pipeline.pipeline.clone(),
        }
    }

    /// The buffer the waterfall shader reads (`[state_min, state_max,
    /// display_min, display_max]`).
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Record the smoothing pass over `rows` quantile pairs into `encoder`.
    ///
    /// `quantiles` holds `rows * 2` `f32` dB values (`low`, `high` per row)
    /// and must have `STORAGE` usage. Nothing is submitted; the caller
    /// finishes and submits the encoder.
    pub fn encode(
        &self,
        device: &Device,
        quantiles: &Buffer,
        rows: u32,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if rows == 0 {
            return;
        }
        let bytes = rows as u64 * 2 * F32_BYTES;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Waterfall Levels Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: quantiles,
                        offset: 0,
                        size: wgpu::BufferSize::new(bytes),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Waterfall Levels"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

/// WGSL for the sequential EMA and the rendered level pair.
fn level_shader(alpha: f32, db_floor: f32, db_ceiling: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> quantiles: array<f32>;

struct Levels {{
    state_min: f32,
    state_max: f32,
    display_min: f32,
    display_max: f32,
}}

@group(0) @binding(1) var<storage, read_write> levels: Levels;

const ALPHA: f32 = {alpha:?};
const DB_FLOOR: f32 = {db_floor:?};
const DB_CEILING: f32 = {db_ceiling:?};
const EMPTY_ROW_CEILING: f32 = {empty_row_ceiling:?};
const DEFAULT_MIN: f32 = {default_min:?};
const DEFAULT_MAX: f32 = {default_max:?};

// Rust's `f32::clamp` returns NaN for a NaN input, while WGSL's `clamp`
// returns a bound; propagate NaN explicitly to keep the semantics identical.
fn clamp_db(value: f32) -> f32 {{
    return select(clamp(value, DB_FLOOR, DB_CEILING), value, value != value);
}}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let rows = arrayLength(&quantiles) / 2u;
    var min_db = levels.state_min;
    var max_db = levels.state_max;

    for (var row = 0u; row < rows; row = row + 1u) {{
        let new_min = clamp_db(quantiles[row * 2u]);
        let new_max = clamp_db(quantiles[row * 2u + 1u]);
        if (new_max <= EMPTY_ROW_CEILING) {{
            continue;
        }}
        if (min_db == min_db && max_db == max_db && min_db <= max_db) {{
            min_db = min_db + ALPHA * (new_min - min_db);
            max_db = max_db + ALPHA * (new_max - max_db);
        }} else {{
            min_db = new_min;
            max_db = new_max;
        }}
        if (max_db - min_db < 1.0) {{
            max_db = min_db + 1.0;
        }}
    }}

    levels.state_min = min_db;
    levels.state_max = max_db;
    levels.display_min = select(DEFAULT_MIN, min_db, min_db == min_db);
    levels.display_max = select(DEFAULT_MAX, max_db, max_db == max_db && max_db > levels.display_min);
}}
"#,
        alpha = alpha,
        db_floor = db_floor,
        db_ceiling = db_ceiling,
        empty_row_ceiling = db_floor + (db_ceiling - db_floor) / ADAPTIVE_QUANTILE_BINS as f32,
        default_min = DEFAULT_MIN_DB,
        default_max = DEFAULT_MAX_DB,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "level shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "level shader failed to validate:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn level_shader_validates() {
        for (alpha, floor, ceiling) in [
            (0.003f32, -140.0f32, 0.0f32),
            (0.5, -120.0, 10.0),
            (1.0, -200.0, -50.0),
        ] {
            validate(&level_shader(alpha, floor, ceiling));
        }
    }
    #[test]
    fn empty_rows_leave_adaptive_levels_unchanged() {
        let Some((device, queue)) = gpu() else {
            return;
        };
        let pipeline = SpectrogramLevelsPipeline::new(
            &device,
            0.5,
            crate::spectrogram_config::ADAPTIVE_DB_FLOOR,
            crate::spectrogram_config::ADAPTIVE_DB_CEILING,
        );
        let levels = SpectrogramLevels::with_pipeline(&device, &pipeline);
        // Row 0 and row 2 are pure zero regions (quantiles in the floor bin);
        // row 1 is the active signal. Empty rows must not drag the state.
        let quantiles_data: [f32; 6] = [
            -138.90625, -138.90625, -100.0, -10.0, -138.90625, -138.90625,
        ];
        let quantiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test quantiles"),
            size: std::mem::size_of_val(&quantiles_data) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&quantiles, 0, bytemuck::cast_slice(&quantiles_data));
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test levels readback"),
            size: LEVEL_BUFFER_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        levels.encode(&device, &quantiles, 3, &mut encoder);
        encoder.copy_buffer_to_buffer(levels.buffer(), 0, &readback, 0, LEVEL_BUFFER_BYTES);
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        receiver.recv().expect("map result").expect("map");
        let data = slice.get_mapped_range().expect("mapped range");
        let values: &[f32] = bytemuck::cast_slice(&data);
        assert_eq!(values.len(), 4);
        assert!((values[0] - -100.0).abs() < 1e-3, "state min {}", values[0]);
        assert!((values[1] - -10.0).abs() < 1e-3, "state max {}", values[1]);
        assert!(
            (values[2] - -100.0).abs() < 1e-3,
            "display min {}",
            values[2]
        );
        assert!(
            (values[3] - -10.0).abs() < 1e-3,
            "display max {}",
            values[3]
        );
        drop(data);
        readback.unmap();
    }

    fn gpu() -> Option<(Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdr spectrogram levels test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }
}
