//! Streaming threshold peak detector stage.
//!
//! [`PeakDetector`] scans a real `f32` stream for the first sample above a
//! threshold. From that trigger it examines a fixed `window` of samples,
//! writes the index of the largest value in that window, and resumes scanning
//! `holdoff` samples after the detected peak. The result is an ordered list of
//! peak indices whose peaks are at least `holdoff` samples apart.
//!
//! The detector keeps the previous `window - 1` samples so a window can
//! continue across call boundaries. Indices in the output are relative to the
//! current call's first input sample, so a peak inside retained history has a
//! negative index:
//!
//! ```text
//! index in [-(window - 1), input_len - 1]
//! ```
//!
//! # Algorithm
//!
//! The scan is inherently sequential, while the GPU is best at parallel work.
//! The stage splits it into three dispatches:
//!
//! 1. A small parallel clear of the per-call trigger bit mask.
//! 2. One invocation per candidate window start: it tests the threshold,
//!    records the trigger bit, finds the window maximum offset, and (in the
//!    same dispatch) updates the retained sample history for the next call.
//! 3. One invocation walks the compact trigger bit mask in order, applying
//!    the holdoff rule and emitting peak indices.
//!
//! The bit mask makes the serial pass cheap when triggers are sparse: whole
//! 32-sample words with no triggers are skipped with one load.
//!
//! # Output capacity and overrun
//!
//! The output buffer has a caller-chosen capacity. Peaks that do not fit are
//! discarded, but the `count` output always records the total number of peaks
//! found in the call, so a caller can detect an overrun by comparing it with
//! the capacity. Unused output slots beyond the written peaks are filled with
//! the sentinel `i32::MIN`, so callers can pass the buffer directly to a
//! sentinel-terminated consumer such as [`super::Slicer`].
//!
//! # Example
//!
//! ```rust,no_run
//! use sdr::{PeakDetector, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> sdr::Result<()> {
//! let mut detector = PeakDetector::new(device, 0.8, 4, 16)?;
//! let samples = input.size() / 4;
//! let capacity = 64u64;
//!
//! let peaks = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("peaks"),
//!     size: detector.output_size(capacity),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let count = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("peak count"),
//!     size: 4,
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let [trigger_bytes, offset_bytes] = detector.scratch_sizes(samples);
//! let trigger_scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("trigger scratch"),
//!     size: trigger_bytes,
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//! let offset_scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("offset scratch"),
//!     size: offset_bytes,
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! detector.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
//!     TypedBufferSlice::new(peaks.slice(..), [capacity, 1, 1])?,
//!     TypedBufferSlice::new(count.slice(..), [1, 1, 1])?,
//!     [trigger_scratch.slice(..), offset_scratch.slice(..)],
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Streaming
//!
//! Successive calls continue the stream: the scan positions across calls
//! partition the input stream without gaps or overlaps, and the holdoff skip
//! is carried across call boundaries. [`PeakDetector::reset_state`] clears the
//! retained samples and holdoff state.
//!
//! `threshold` must be finite, `window >= 1`, and `holdoff >= 1`.
//!
//! # Buffer contract
//!
//! | buffer        | type    | shape                  | bytes                      |
//! |---------------|---------|------------------------|----------------------------|
//! | `input`       | `f32`   | any                    | `n * 4`                    |
//! | `peaks`       | `i32`   | `[capacity, 1, 1]`     | `capacity * 4`             |
//! | `count`       | `u32`   | `[1, 1, 1]`            | `4`                        |
//! | scratch 0     | —       | trigger bit mask       | `trigger_bits_size(n)`     |
//! | scratch 1     | —       | window maximum offsets | `peak_offsets_size(n)`     |
//!
//! All buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE) usage. The two
//! scratch buffers must be distinct and are dead after the call; the input,
//! peaks, and count buffers must not alias.

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, F32_BYTES, WORKGROUP_SIZE};

/// A streaming threshold peak detector.
///
/// See the [module documentation](self) for the detection rule, an example,
/// and the buffer contract, and the
/// [stage conventions](crate::stages) for the shared API shape.
#[derive(Debug)]
pub struct PeakDetector {
    window: u32,

    /// Ping-pong history of the previous `window - 1` input samples.
    history: [wgpu::Buffer; 2],
    active: usize,
    /// Initial scan positions to skip at the start of the next call.
    skip: wgpu::Buffer,
    /// Destination used when the caller provides zero peak capacity.
    dummy_peak: wgpu::Buffer,

    clear_layout: wgpu::BindGroupLayout,
    scan_layout: wgpu::BindGroupLayout,
    reduce_layout: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    scan_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,

    bind: shared::BindLimits,
    max_workgroups: u32,
}

impl PeakDetector {
    /// Build a peak detector.
    ///
    /// `threshold` is the sample level that starts a detection window,
    /// `window` is the number of samples searched for the maximum, and
    /// `holdoff` is the minimum distance in samples between detected peaks.
    pub fn new(
        device: &wgpu::Device,
        threshold: f32,
        window: usize,
        holdoff: usize,
    ) -> Result<Self> {
        if !threshold.is_finite() {
            return Err(Error::InvalidParameter {
                name: "threshold",
                reason: "must be finite",
            });
        }
        if window == 0 {
            return Err(Error::InvalidParameter {
                name: "window",
                reason: "must be at least 1",
            });
        }
        if holdoff == 0 {
            return Err(Error::InvalidParameter {
                name: "holdoff",
                reason: "must be at least 1",
            });
        }
        let window = u32::try_from(window).map_err(|_| Error::InvalidParameter {
            name: "window",
            reason: "must fit in 32 bits",
        })?;
        let holdoff = u32::try_from(holdoff).map_err(|_| Error::InvalidParameter {
            name: "holdoff",
            reason: "must fit in 32 bits",
        })?;
        if window > i32::MAX as u32 || holdoff > i32::MAX as u32 {
            return Err(Error::InvalidParameter {
                name: "window/holdoff",
                reason: "must fit in signed 32-bit indices",
            });
        }

        let limits = shared::kernel_limits(device)?;
        let history_samples = window.saturating_sub(1);
        let history_bytes = u64::from(history_samples.max(1)) * F32_BYTES;
        let history = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("peak detector history {index}"),
                &vec![0u8; history_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let skip = shared::storage_buffer(
            device,
            "peak detector skip",
            &vec![0u8; F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let dummy_peak = shared::storage_buffer(
            device,
            "peak detector dummy peak",
            &vec![0u8; F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let clear_layout = shared::create_bind_group_layout(
            device,
            "peak detector clear bind group layout",
            &[write],
        );
        let scan_layout = shared::create_bind_group_layout(
            device,
            "peak detector scan bind group layout",
            &[read, read, write, write, write],
        );
        let reduce_layout = shared::create_bind_group_layout(
            device,
            "peak detector reduce bind group layout",
            &[read, read, write, write, write],
        );

        let clear_pipeline = shared::create_pipeline(
            device,
            &shared::create_pipeline_layout(
                device,
                "peak detector clear pipeline layout",
                &clear_layout,
            ),
            &clear_shader(),
            "peak detector clear",
        );
        let scan_pipeline = shared::create_pipeline(
            device,
            &shared::create_pipeline_layout(
                device,
                "peak detector scan pipeline layout",
                &scan_layout,
            ),
            &scan_shader(threshold, window),
            "peak detector scan",
        );
        let reduce_pipeline = shared::create_pipeline(
            device,
            &shared::create_pipeline_layout(
                device,
                "peak detector reduce pipeline layout",
                &reduce_layout,
            ),
            &reduce_shader(window, holdoff),
            "peak detector reduce",
        );

        Ok(Self {
            window,
            history,
            active: 0,
            skip,
            dummy_peak,
            clear_layout,
            scan_layout,
            reduce_layout,
            clear_pipeline,
            scan_pipeline,
            reduce_pipeline,
            bind: limits.bind,
            max_workgroups: limits.max_workgroups,
        })
    }

    /// Bytes required for the trigger bit-mask scratch buffer.
    pub fn trigger_bits_size(&self, input_elements: u64) -> u64 {
        input_elements.div_ceil(32).saturating_mul(4).max(4)
    }

    /// Bytes required for the window-maximum offset scratch buffer.
    pub fn peak_offsets_size(&self, input_elements: u64) -> u64 {
        input_elements.saturating_mul(4).max(4)
    }

    /// Scratch buffer sizes in binding order: `[trigger bit mask, window
    /// maximum offsets]`.
    pub fn scratch_sizes(&self, input_elements: u64) -> [u64; 2] {
        [
            self.trigger_bits_size(input_elements),
            self.peak_offsets_size(input_elements),
        ]
    }

    /// Bytes reserved for `capacity` peak indices.
    pub fn output_size(&self, capacity: u64) -> u64 {
        capacity.saturating_mul(4)
    }

    /// Clear retained samples and holdoff state.
    ///
    /// Records the reset into `encoder`; nothing is submitted.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history[0], 0, None);
        encoder.clear_buffer(&self.history[1], 0, None);
        encoder.clear_buffer(&self.skip, 0, None);
        self.active = 0;
    }

    /// Record one peak-detection call into `encoder`.
    ///
    /// `input` holds real `f32` samples of any shape, processed in raveled
    /// order. `peaks` is shaped `[capacity, 1, 1]`; up to `capacity` indices
    /// are written. `count` is shaped `[1, 1, 1]` and receives the total
    /// number of peaks found, including any that did not fit. `scratch` holds
    /// two distinct buffers sized with [`scratch_sizes`](Self::scratch_sizes).
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        peaks: TypedBufferSlice<'_, i32>,
        count: TypedBufferSlice<'_, u32>,
        scratch: [wgpu::BufferSlice<'_>; 2],
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let elements = input
            .shape()
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::AddressOverflow {
                what: "input element count",
            })?;
        if elements == 0 {
            return Ok(());
        }
        if elements > i32::MAX as u64
            || elements.saturating_add(u64::from(self.window)) > i32::MAX as u64
        {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }
        let peak_shape = peaks.shape();
        if peak_shape[1] != 1 || peak_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "peaks",
                expected: "[capacity, 1, 1]",
                actual: peak_shape,
            });
        }
        if count.shape() != [1, 1, 1] {
            return Err(Error::InvalidShape {
                name: "count",
                expected: "[1, 1, 1]",
                actual: count.shape(),
            });
        }

        let capacity = peak_shape[0];
        let input_bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let peak_bytes = capacity.checked_mul(4).ok_or(Error::AddressOverflow {
            what: "peak output byte length",
        })?;
        let [trigger_bytes, offset_bytes] = self.scratch_sizes(elements);
        if trigger_bytes > u64::from(u32::MAX) || offset_bytes > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "peak detector scratch",
            });
        }

        self.bind.check("input", &input, input_bytes)?;
        if capacity > 0 {
            self.bind.check("peaks", &peaks, peak_bytes)?;
        }
        self.bind.check("count", &count, 4)?;
        self.bind
            .check("trigger scratch", &scratch[0], trigger_bytes)?;
        self.bind
            .check("offset scratch", &scratch[1], offset_bytes)?;

        let trigger_binding = shared::bind_slice(&scratch[0], trigger_bytes);
        let offset_binding = shared::bind_slice(&scratch[1], offset_bytes);

        // Pass 0: clear the per-call trigger bit mask.
        let words = elements.div_ceil(32);
        let clear_workgroups = words.div_ceil(u64::from(WORKGROUP_SIZE)).max(1);
        let (clear_x, clear_y) = shared::split_dispatch(clear_workgroups, self.max_workgroups)?;
        let clear_group = shared::create_bind_group(
            device,
            &self.clear_layout,
            "peak detector clear",
            &[wgpu::BindingResource::Buffer(trigger_binding.clone())],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("peak detector clear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &clear_group, &[]);
            pass.dispatch_workgroups(clear_x, clear_y, 1);
        }

        // Pass 1: evaluate candidate windows and update the retained samples.
        let history_samples = u64::from(self.window.saturating_sub(1));
        let work_items = elements.max(history_samples);
        let scan_workgroups = work_items.div_ceil(u64::from(WORKGROUP_SIZE)).max(1);
        let (scan_x, scan_y) = shared::split_dispatch(scan_workgroups, self.max_workgroups)?;
        let scan_group = shared::create_bind_group(
            device,
            &self.scan_layout,
            "peak detector scan",
            &[
                wgpu::BindingResource::Buffer(shared::bind_slice(&input, input_bytes)),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                wgpu::BindingResource::Buffer(trigger_binding.clone()),
                wgpu::BindingResource::Buffer(offset_binding.clone()),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("peak detector scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.scan_pipeline);
            pass.set_bind_group(0, &scan_group, &[]);
            pass.dispatch_workgroups(scan_x, scan_y, 1);
        }

        // Pass 2: serialized trigger walk with holdoff.
        let peak_binding = if capacity > 0 {
            shared::bind_slice(&peaks, peak_bytes)
        } else {
            wgpu::BufferBinding {
                buffer: &self.dummy_peak,
                offset: 0,
                size: std::num::NonZeroU64::new(4),
            }
        };
        let reduce_group = shared::create_bind_group(
            device,
            &self.reduce_layout,
            "peak detector reduce",
            &[
                wgpu::BindingResource::Buffer(trigger_binding),
                wgpu::BindingResource::Buffer(offset_binding),
                self.skip.as_entire_binding(),
                wgpu::BindingResource::Buffer(peak_binding),
                wgpu::BindingResource::Buffer(shared::bind_slice(&count, 4)),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("peak detector reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_pipeline);
            pass.set_bind_group(0, &reduce_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        self.active = 1 - self.active;
        Ok(())
    }
}

fn clear_shader() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> bits: array<u32>;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    if (index < arrayLength(&bits)) {{
        bits[index] = 0u;
    }}
}}
"#,
        workgroup_size = WORKGROUP_SIZE,
    )
}

fn scan_shader(threshold: f32, window: u32) -> String {
    let history = window.saturating_sub(1);
    format!(
        r#"
const HISTORY: u32 = {history}u;
const WINDOW: u32 = {window}u;
const THRESHOLD: f32 = {threshold:.9e};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> history_previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> history_next: array<f32>;
@group(0) @binding(3) var<storage, read_write> trigger_bits: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> peak_offsets: array<u32>;

fn combined(position: u32) -> f32 {{
    if (position < HISTORY) {{
        return history_previous[position];
    }}
    return input[position - HISTORY];
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let i = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let n = arrayLength(&input);

    if (i < n) {{
        if (combined(i) > THRESHOLD) {{
            var best_value = combined(i);
            var best_offset = 0u;
            var k = 1u;
            loop {{
                if (k >= WINDOW) {{ break; }}
                let value = combined(i + k);
                if (value > best_value) {{
                    best_value = value;
                    best_offset = k;
                }}
                k = k + 1u;
            }}
            peak_offsets[i] = best_offset;
            atomicOr(&trigger_bits[i >> 5u], 1u << (i & 31u));
        }} else {{
            peak_offsets[i] = 0u;
        }}
    }}

    if (i < HISTORY) {{
        history_next[i] = combined(n + i);
    }}
}}
"#,
        history = history,
        window = window,
        threshold = threshold,
        workgroup_size = WORKGROUP_SIZE,
    )
}

fn reduce_shader(window: u32, holdoff: u32) -> String {
    let history = window.saturating_sub(1);
    format!(
        r#"
const HISTORY: u32 = {history}u;
const HOLDOFF: u32 = {holdoff}u;
const SENTINEL: i32 = -2147483647i - 1i;

@group(0) @binding(0) var<storage, read> trigger_bits: array<u32>;
@group(0) @binding(1) var<storage, read> peak_offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> skip_state: array<u32>;
@group(0) @binding(3) var<storage, read_write> peaks: array<i32>;
@group(0) @binding(4) var<storage, read_write> count: array<u32>;

fn lowest_bit(bits: u32) -> u32 {{
    var bit = 0u;
    loop {{
        if ((bits & (1u << bit)) != 0u) {{
            return bit;
        }}
        if (bit >= 31u) {{
            return 31u;
        }}
        bit = bit + 1u;
    }}
    return 31u;
}}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    let n = arrayLength(&peak_offsets);
    let words = arrayLength(&trigger_bits);
    let capacity = arrayLength(&peaks);

    var next_scan = skip_state[0];
    var written = 0u;
    var total = 0u;

    var w = 0u;
    loop {{
        if (w >= words) {{ break; }}
        let word_start = w * 32u;
        var bits = trigger_bits[w];

        if (bits != 0u) {{
            if (next_scan >= word_start + 32u) {{
                bits = 0u;
            }} else if (next_scan > word_start) {{
                bits = bits & (~0u << (next_scan - word_start));
            }}

            loop {{
                if (bits == 0u) {{ break; }}
                let bit = lowest_bit(bits);
                bits = bits & (bits - 1u);
                let j = word_start + bit;
                if (j >= n) {{
                    continue;
                }}
                if (j < next_scan) {{
                    continue;
                }}
                let peak_combined = j + peak_offsets[j];
                total = total + 1u;
                if (written < capacity) {{
                    peaks[written] = i32(peak_combined) - i32(HISTORY);
                    written = written + 1u;
                }}
                let remaining = 0xffffffffu - peak_combined;
                var candidate = peak_combined + min(HOLDOFF, remaining);
                if (candidate > next_scan) {{
                    next_scan = candidate;
                }}
                if (next_scan >= word_start + 32u) {{
                    bits = 0u;
                }} else if (next_scan > word_start) {{
                    bits = bits & (~0u << (next_scan - word_start));
                }}
            }}
        }}
        w = w + 1u;
    }}

    var pad = written;
    loop {{
        if (pad >= capacity) {{ break; }}
        peaks[pad] = SENTINEL;
        pad = pad + 1u;
    }}

    count[0] = total;
    if (next_scan > n) {{
        skip_state[0] = next_scan - n;
    }} else {{
        skip_state[0] = 0u;
    }}
}}
"#,
        history = history,
        holdoff = holdoff,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_shaders_validate() {
        crate::stages::shared::validate_wgsl(&clear_shader());
        for (threshold, window, holdoff) in [
            (0.0f32, 1u32, 1u32),
            (0.5, 4, 16),
            (-100.0, 64, 1),
            (1.0e-6, 8, 4096),
        ] {
            crate::stages::shared::validate_wgsl(&scan_shader(threshold, window));
            crate::stages::shared::validate_wgsl(&reduce_shader(window, holdoff));
        }
    }
}
