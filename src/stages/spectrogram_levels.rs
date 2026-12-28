//! Adaptive spectrogram display-level stage.
//!
//! [`SpectrogramLevels`] takes the low/high dB quantile pair produced per
//! spectrogram display row (for example by [`RowQuantiles`](super::RowQuantiles)) and smooths it
//! into a slowly adapting display range. The smoothed state persists across
//! calls, so each batch continues the previous clip's adaptation, and the
//! rendered `min_db`/`max_db` pair is written into a small storage buffer that
//! the waterfall shader reads directly.
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{SpectrogramLevels, TypedBufferSlice};
//!
//! # fn run(device: &wgpu::Device, queue: &wgpu::Queue, quantiles: wgpu::Buffer) -> sdr::Result<()> {
//! let rows = 8u64;
//! let mut levels = SpectrogramLevels::new(device, 0.125, -140.0, 0.0)?;
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("levels"),
//!     size: levels.output_size(),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! levels.encode(
//!     device,
//!     TypedBufferSlice::new(quantiles.slice(..), [rows, 2, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [4, 1, 1])?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Details
//!
//! Each input row is a pair of real `f32` quantile levels in dB. The stage
//! clamps both values to `[db_floor, db_ceiling]`. Rows whose high quantile
//! lies in the lowest [`RowQuantiles`](super::RowQuantiles) histogram bin carry no signal (for
//! example zero-padded samples outside a clip's retained time range) and leave
//! the state unchanged, so silent padding cannot drag the display levels to
//! the floor. When the state is valid, the stage moves it toward the new pair
//! by `alpha`:
//!
//! ```text
//! min_db = min_db + alpha * (new_min - min_db)
//! max_db = max_db + alpha * (new_max - max_db)
//! ```
//!
//! The first non-empty row initializes the state instead of blending, and a
//! high level less than one dB above the low level is raised to `min_db + 1`.
//! [`SpectrogramLevels::reset_state`] discards the smoothed state and returns
//! to the initial uninitialized state, whose rendered levels fall back to
//! [`DEFAULT_MIN_DB`] / [`DEFAULT_MAX_DB`].
//!
//! The EMA uses the same parallel segment scan as [`DcBlocker`](super::DcBlocker)
//! and shares its WGSL EMA kernel: segments of rows compute affine transform
//! summaries in parallel, then a compact prefix pass composes those summaries
//! with the persistent state and writes the rendered level pair. The number of
//! rows is unrestricted apart from the device's storage-buffer binding size;
//! segment count is capped at 4096, matching the DC blocker scan.
//!
//! # Buffer contract
//!
//! `input` and `output` need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage
//! and must not alias. The stage owns its persistent state and scan scratch.
//!
//! | buffer | type  | shape          | bytes             |
//! |--------|-------|----------------|-------------------|
//! | input  | `f32` | `[rows, 2, 1]` | `rows * 8`        |
//! | output | `f32` | `[4, 1, 1]`    | `16`              |
//!
//! The output buffer holds four `f32` values:
//!
//! | index | meaning |
//! |-------|---------|
//! | 0 | smoothed low level (EMA state) |
//! | 1 | smoothed high level (EMA state) |
//! | 2 | rendered `min_db` |
//! | 3 | rendered `max_db` |
//!
//! The state starts uninitialized (the state slots are `NaN` until a non-empty
//! row is processed) and the rendered values fall back to
//! [`DEFAULT_MIN_DB`] / [`DEFAULT_MAX_DB`]. Callers that display the output
//! before the first `encode` can initialize it with [`INITIAL_LEVELS`].
//! Slice byte offsets must be aligned to the device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
//! and each used region must fit within the device's maximum storage-buffer
//! binding size.

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::ema;
use super::row_quantiles::BINS as QUANTILE_BINS;
use super::shared::{self, F32_BYTES};

/// Rendered low level before any row has been processed.
pub const DEFAULT_MIN_DB: f32 = -100.0;
/// Rendered high level before any row has been processed.
pub const DEFAULT_MAX_DB: f32 = -20.0;
/// Bytes in the level output buffer.
pub const LEVEL_BUFFER_BYTES: u64 = 4 * F32_BYTES;
/// Initial contents of a level output buffer.
pub const INITIAL_LEVELS: [f32; 4] = [f32::NAN, f32::NAN, DEFAULT_MIN_DB, DEFAULT_MAX_DB];

/// Shared compiled pipelines for [`SpectrogramLevels`] streams.
///
/// The EMA coefficient and dB bounds are baked into the shaders, so pipelines
/// are keyed by them. Each [`SpectrogramLevels`] still owns its persistent
/// state and output buffers, so streams remain independent.
#[derive(Debug)]
pub struct SpectrogramLevelsPipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    transform_pipeline: wgpu::ComputePipeline,
    prefix_pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
}

impl SpectrogramLevelsPipelines {
    /// Build shared pipelines for a smoothing coefficient and dB bounds.
    ///
    /// `alpha` is the per-row EMA coefficient and must be finite in `(0, 1]`.
    /// `db_floor` and `db_ceiling` define the clamp range and must be finite
    /// with `db_floor < db_ceiling`.
    pub fn new(device: &wgpu::Device, alpha: f32, db_floor: f32, db_ceiling: f32) -> Result<Self> {
        if !alpha.is_finite() || !(alpha > 0.0 && alpha <= 1.0) {
            return Err(Error::InvalidParameter {
                name: "alpha",
                reason: "must be finite and in (0, 1]",
            });
        }
        if !db_floor.is_finite() || !db_ceiling.is_finite() || db_floor >= db_ceiling {
            return Err(Error::InvalidParameter {
                name: "db range",
                reason: "must be finite with db_floor < db_ceiling",
            });
        }

        let limits = shared::kernel_limits(device)?;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "spectrogram levels bind group layout",
            &[read, write, write, write, read],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "spectrogram levels pipeline layout",
            &bind_group_layout,
        );
        let source = level_shader(alpha, db_floor, db_ceiling);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spectrogram levels"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let make_pipeline = |entry_point: &'static str, label: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let transform_pipeline = make_pipeline("transform_main", "spectrogram levels transform");
        let prefix_pipeline = make_pipeline("prefix_main", "spectrogram levels prefix");

        Ok(Self {
            bind_group_layout,
            transform_pipeline,
            prefix_pipeline,
            bind: limits.bind,
        })
    }
}

/// An adaptive spectrogram level smoother.
///
/// See the [module documentation](self) for the algorithm, an example, and the
/// buffer contract, and the [stage conventions](crate::stages) for the shared
/// API shape.
#[derive(Debug)]
pub struct SpectrogramLevels {
    /// Persistent state: `[state_min, state_max, valid, unused]`.
    state: wgpu::Buffer,
    /// Per-segment summaries for the active call.
    scratch: Option<wgpu::Buffer>,
    bind_group_layout: wgpu::BindGroupLayout,
    transform_pipeline: wgpu::ComputePipeline,
    prefix_pipeline: wgpu::ComputePipeline,
    bind: shared::BindLimits,
}

impl SpectrogramLevels {
    /// Build a level smoother for one stream.
    ///
    /// `alpha` is the per-row EMA coefficient and must be finite in `(0, 1]`.
    /// `db_floor` and `db_ceiling` define the clamp range and must be finite
    /// with `db_floor < db_ceiling`.
    pub fn new(device: &wgpu::Device, alpha: f32, db_floor: f32, db_ceiling: f32) -> Result<Self> {
        let pipelines = SpectrogramLevelsPipelines::new(device, alpha, db_floor, db_ceiling)?;
        Self::with_pipelines(device, &pipelines)
    }

    /// Build a level smoother around shared device pipelines.
    pub fn with_pipelines(
        device: &wgpu::Device,
        pipelines: &SpectrogramLevelsPipelines,
    ) -> Result<Self> {
        let state = shared::storage_buffer(
            device,
            "spectrogram levels state",
            &[0u8; 16],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        Ok(Self {
            state,
            scratch: None,
            bind_group_layout: pipelines.bind_group_layout.clone(),
            transform_pipeline: pipelines.transform_pipeline.clone(),
            prefix_pipeline: pipelines.prefix_pipeline.clone(),
            bind: pipelines.bind,
        })
    }

    /// Bytes written to the level output buffer.
    pub fn output_size(&self) -> u64 {
        LEVEL_BUFFER_BYTES
    }

    /// Discard the smoothed state and return to the uninitialized state.
    ///
    /// Records the reset into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`SpectrogramLevels::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the level smoothing pass into `encoder`.
    ///
    /// `input` is a typed slice of `f32` shaped `[rows, 2, 1]` holding
    /// `(low, high)` dB quantile pairs; `output` is a typed slice of `f32`
    /// shaped `[4, 1, 1]` receiving the rendered level buffer. Both backing
    /// buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`] usage, and the slices must not alias.
    /// Rows are processed in order.
    ///
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment),
    /// and each used region must fit within the device's maximum storage-buffer
    /// binding size. Nothing is submitted; the caller finishes and submits the
    /// encoder. `device` must be the device this stage was constructed with;
    /// it is used only to create the per-call bind group, scratch, and
    /// parameter buffers.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        if input_shape[1] != 2 || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, 2, 1]",
                actual: input_shape,
            });
        }
        let rows = input_shape[0];
        if output.shape() != [4, 1, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[4, 1, 1]",
                actual: output.shape(),
            });
        }
        if rows == 0 {
            return Ok(());
        }
        if rows > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow { what: "row count" });
        }
        if input.buffer() == output.buffer() {
            return Err(Error::InvalidParameter {
                name: "output",
                reason: "must not alias input",
            });
        }

        let input_bytes = rows
            .checked_mul(2)
            .and_then(|values| values.checked_mul(F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        self.bind.check("input", &input, input_bytes)?;
        self.bind.check("output", &output, LEVEL_BUFFER_BYTES)?;

        let (segment_rows, segment_count) = ema::scan_geometry(rows, 1);
        let scratch_bytes =
            u64::from(segment_count)
                .checked_mul(3 * 16)
                .ok_or(Error::AddressOverflow {
                    what: "scan scratch size",
                })?;
        if self
            .scratch
            .as_ref()
            .is_none_or(|buffer| buffer.size() < scratch_bytes)
        {
            self.scratch = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spectrogram levels scan scratch"),
                size: scratch_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
        }
        let scratch = self
            .scratch
            .as_ref()
            .expect("scan scratch allocated above")
            .clone();

        let mut param_bytes = Vec::with_capacity(16);
        for value in [rows as u32, segment_rows, segment_count, 0u32] {
            param_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let params = shared::storage_buffer(
            device,
            "spectrogram levels params",
            &param_bytes,
            wgpu::BufferUsages::STORAGE,
        );

        let input_binding = shared::bind_slice(&input, input_bytes);
        let output_binding = shared::bind_slice(&output, LEVEL_BUFFER_BYTES);
        let bind_group = shared::create_bind_group(
            device,
            &self.bind_group_layout,
            "spectrogram levels bind group",
            &[
                wgpu::BindingResource::Buffer(input_binding),
                wgpu::BindingResource::Buffer(output_binding),
                self.state.as_entire_binding(),
                scratch.as_entire_binding(),
                params.as_entire_binding(),
            ],
        );

        let workgroups = segment_count.div_ceil(ema::SCAN_WORKGROUP_SIZE).max(1);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spectrogram levels segment transforms"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.transform_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spectrogram levels prefix"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.prefix_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        Ok(())
    }
}

const LEVEL_SHADER_TEMPLATE: &str = r#"
@group(0) @binding(0) var<storage, read> quantiles: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> segments: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> params: array<u32>;

const ALPHA: f32 = @ALPHA@;
const RETAIN: f32 = @RETAIN@;
const DB_FLOOR: f32 = @DB_FLOOR@;
const DB_CEILING: f32 = @DB_CEILING@;
const EMPTY_ROW_CEILING: f32 = @EMPTY_ROW_CEILING@;
const DEFAULT_MIN: f32 = @DEFAULT_MIN@;
const DEFAULT_MAX: f32 = @DEFAULT_MAX@;
const NO_FLOOR: f32 = -1.0e38;

@EMA_WGSL@

// Rust's `f32::clamp` returns NaN for a NaN input, while WGSL's `clamp`
// returns a bound; propagate NaN explicitly to keep the semantics identical.
fn clamp_db(value: f32) -> f32 {
    return select(clamp(value, DB_FLOOR, DB_CEILING), value, value != value);
}

@compute @workgroup_size(@WORKGROUP_SIZE@, 1, 1)
fn transform_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let segment_count = params[2];
    if (id.x >= segment_count) {
        return;
    }
    let bounds = ema_segment_bounds(id.x, params[0], params[1]);
    var all_a = 1.0;
    var all_min = 0.0;
    var all_max = 0.0;
    var all_floor = NO_FLOOR;
    var suffix_a = 1.0;
    var suffix_min = 0.0;
    var suffix_max = 0.0;
    var suffix_floor = NO_FLOOR;
    var first_min = 0.0;
    var first_max = 0.0;
    var started = false;

    for (var row = bounds.x; row < bounds.y; row = row + 1u) {
        let pair = quantiles[row];
        let new_min = clamp_db(pair.x);
        let new_max = clamp_db(pair.y);
        if (new_max <= EMPTY_ROW_CEILING) {
            continue;
        }
        if (!started) {
            first_min = new_min;
            first_max = max(new_max, new_min + 1.0);
            started = true;
        } else {
            suffix_min = ema_update(suffix_min, 0.0, new_min, ALPHA).x;
            suffix_max = ema_update(suffix_max, 0.0, new_max, ALPHA).x;
            suffix_a = ema_apply(RETAIN, 0.0, suffix_a);
            suffix_floor = max(
                ema_update(suffix_floor, 0.0, new_max, ALPHA).x,
                suffix_min + 1.0,
            );
        }
        all_min = ema_update(all_min, 0.0, new_min, ALPHA).x;
        all_max = ema_update(all_max, 0.0, new_max, ALPHA).x;
        all_a = ema_apply(RETAIN, 0.0, all_a);
        all_floor = max(
            ema_update(all_floor, 0.0, new_max, ALPHA).x,
            all_min + 1.0,
        );
    }

    let base = id.x * 3u;
    segments[base] = vec4<f32>(all_a, all_min, all_max, all_floor);
    segments[base + 1u] = vec4<f32>(suffix_a, suffix_min, suffix_max, suffix_floor);
    segments[base + 2u] = vec4<f32>(first_min, first_max, select(0.0, 1.0, started), 0.0);
}

@compute @workgroup_size(1, 1, 1)
fn prefix_main() {
    let segment_count = params[2];
    let nan_value = bitcast<f32>(0x7fc00000u);
    let stored = state[0];
    var valid = stored.z > 0.5;
    var min_db = nan_value;
    var max_db = nan_value;
    if (valid) {
        min_db = stored.x;
        max_db = stored.y;
    }

    for (var seg = 0u; seg < segment_count; seg = seg + 1u) {
        let base = seg * 3u;
        let info = segments[base + 2u];
        if (info.z <= 0.5) {
            continue;
        }
        let first_min = info.x;
        let first_max = info.y;
        if (valid) {
            let all = segments[base];
            let old_min = min_db;
            min_db = ema_apply(all.x, all.y, min_db);
            max_db = max(
                ema_apply(all.x, all.z, max_db),
                ema_apply(all.x, all.w, old_min),
            );
        } else {
            let suffix = segments[base + 1u];
            min_db = ema_apply(suffix.x, suffix.y, first_min);
            max_db = max(
                ema_apply(suffix.x, suffix.z, first_max),
                ema_apply(suffix.x, suffix.w, first_min),
            );
            valid = true;
        }
    }

    if (valid) {
        state[0] = vec4<f32>(min_db, max_db, 1.0, 0.0);
    } else {
        state[0] = vec4<f32>(nan_value, nan_value, 0.0, 0.0);
    }

    let display_min = select(DEFAULT_MIN, min_db, min_db == min_db);
    let display_max = select(DEFAULT_MAX, max_db, max_db == max_db && max_db > display_min);
    output[0] = min_db;
    output[1] = max_db;
    output[2] = display_min;
    output[3] = display_max;
}
"#;

/// WGSL for the parallel segment transform and rendered level pair.
fn level_shader(alpha: f32, db_floor: f32, db_ceiling: f32) -> String {
    LEVEL_SHADER_TEMPLATE
        .replace("@ALPHA@", &format!("{alpha:?}"))
        .replace("@RETAIN@", &format!("{:?}", 1.0 - alpha))
        .replace("@DB_FLOOR@", &format!("{db_floor:?}"))
        .replace("@DB_CEILING@", &format!("{db_ceiling:?}"))
        .replace(
            "@EMPTY_ROW_CEILING@",
            &format!(
                "{:?}",
                db_floor + (db_ceiling - db_floor) / QUANTILE_BINS as f32
            ),
        )
        .replace("@DEFAULT_MIN@", &format!("{DEFAULT_MIN_DB:?}"))
        .replace("@DEFAULT_MAX@", &format!("{DEFAULT_MAX_DB:?}"))
        .replace("@WORKGROUP_SIZE@", &ema::SCAN_WORKGROUP_SIZE.to_string())
        .replace("@EMA_WGSL@", ema::EMA_WGSL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_shader_validates() {
        for (alpha, floor, ceiling) in [
            (0.003f32, -140.0f32, 0.0f32),
            (0.5, -120.0, 10.0),
            (1.0, -200.0, -50.0),
        ] {
            shared::validate_wgsl(&level_shader(alpha, floor, ceiling));
        }
    }

    #[test]
    fn pipeline_and_stage_validate_parameters() {
        let Some((device, _queue)) = crate::test_gpu::gpu() else {
            return;
        };
        for alpha in [0.0f32, -0.1, f32::NAN, 1.1] {
            assert!(SpectrogramLevelsPipelines::new(&device, alpha, -140.0, 0.0).is_err());
        }
        assert!(SpectrogramLevelsPipelines::new(&device, 0.5, 0.0, 0.0).is_err());
        assert!(SpectrogramLevelsPipelines::new(&device, 0.5, -140.0, f32::NAN).is_err());
        assert!(SpectrogramLevelsPipelines::new(&device, 0.5, -140.0, 0.0).is_ok());
    }
}
