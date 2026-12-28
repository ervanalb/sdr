//! GPU-assisted receive-level metering.
//!
//! Captured IQ chunks are uploaded once into GPU clip storage and reduce with
//! [`crate::IqPowerPeak`] to a single dB power value per stream: the
//! second-largest sample power in a 1024-sample window, a P99.9 estimate. The
//! meter copies the most recent samples on the GPU from the stored chunk
//! buffers, reads the result back asynchronously, smooths it on the CPU with
//! an asymmetric peak filter, and exposes it per stream for the GUI's VU
//! meter. Filter timing follows captured signal time (chunk sample count over
//! the stream's sample rate), never wall-clock gaps between delivered chunks;
//! a stream leaves the reading set when the hardware source reports it
//! inactive.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crate::batch::IqFormat;
use crate::clip_gpu;
use crate::document::{Chunk, GpuReceiveChunk};
use crate::hardware::StreamId;
use crate::{ByteCopy, IqPowerPeak, TypedBufferSlice};

/// Number of samples in each GPU peak-analysis window.
pub const METER_SET_SIZE: usize = 1024;
/// One-based rank selected from each window; rank 2 is the second-largest
/// sample, approximating the 99.9th percentile of a 1024-sample set.
pub const METER_RANK: usize = 2;
/// Lowest dB level displayed by the meter and the CPU release target.
pub const METER_DB_FLOOR: f32 = -120.0;
/// Highest dB level displayed by the meter (full-scale complex power
/// `|1 + 1i|^2 = 2` is +3.01 dB).
pub const METER_DB_CEILING: f32 = 3.0;
/// Time constant of the CPU-side leaky-integrator release.
pub const METER_FILTER_TIME_CONSTANT_SECONDS: f64 = 0.3;

const FLOAT_BYTES: u64 = 4;
const OUTPUT_BYTES: u64 = FLOAT_BYTES;

/// A filtered peak receive power reading for one stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterReading {
    /// Filtered peak level in dBFS.
    pub peak_db: f32,
}

impl Default for MeterReading {
    fn default() -> Self {
        Self {
            peak_db: METER_DB_FLOOR,
        }
    }
}

/// Asymmetric peak filter: increases pass through immediately, while decreases
/// follow a leaky integrator `y[n] = y[n-1] + a * (x[n] - y[n-1])` with
/// `a = 1 - exp(-dt / tau)`. The first sample initializes the state.
#[derive(Clone, Debug)]
pub struct PeakFilter {
    state: f32,
    time_constant_seconds: f64,
    initialized: bool,
}

impl PeakFilter {
    pub fn new(time_constant_seconds: f64) -> Self {
        Self {
            state: 0.0,
            time_constant_seconds,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.state = 0.0;
        self.initialized = false;
    }

    pub fn update(&mut self, input: f32, dt: f64) -> f32 {
        if !input.is_finite() {
            return self.state;
        }
        if !self.initialized || input >= self.state {
            self.state = input;
            self.initialized = true;
            return self.state;
        }
        let alpha = if dt.is_finite()
            && dt > 0.0
            && self.time_constant_seconds.is_finite()
            && self.time_constant_seconds > 0.0
        {
            (1.0 - (-dt / self.time_constant_seconds).exp()) as f32
        } else {
            0.0
        };
        self.state += alpha * (input - self.state);
        self.state
    }
}

struct PendingReadback {
    buffer: wgpu::Buffer,
    result: Arc<Mutex<Option<bool>>>,
    /// Captured signal duration represented by this readback, in seconds.
    duration_seconds: f64,
}

/// Current filtered reading and release target for one stream.
struct StreamLevel {
    filter: PeakFilter,
    target_db: f32,
    reading: MeterReading,
    has_reading: bool,
}

impl StreamLevel {
    fn new() -> Self {
        Self {
            filter: PeakFilter::new(METER_FILTER_TIME_CONSTANT_SECONDS),
            target_db: METER_DB_FLOOR,
            reading: MeterReading::default(),
            has_reading: false,
        }
    }

    /// Apply one measured readback and advance the release by the captured
    /// signal duration it covers.
    ///
    /// The meter has no wall-clock update path: between readbacks the reading
    /// does not change, and inactive streams are removed by
    /// [`ReceiveMeter::retain_streams`].
    fn update(&mut self, value: f32, dt: f64) {
        self.has_reading = true;
        self.target_db = value.max(METER_DB_FLOOR);
        self.filter.update(self.target_db, dt);
        self.reading.peak_db = self.filter.state;
    }
}

struct StreamMeter {
    format: IqFormat,
    input_buffer: Option<wgpu::Buffer>,
    input_capacity: u64,
    output_buffer: wgpu::Buffer,
    free_stagings: Vec<wgpu::Buffer>,
    pending: Vec<PendingReadback>,
    level: StreamLevel,
}

impl StreamMeter {
    fn new(device: &wgpu::Device, format: IqFormat) -> Self {
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("receive meter output"),
            size: OUTPUT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self {
            format,
            input_buffer: None,
            input_capacity: 0,
            output_buffer,
            free_stagings: Vec::new(),
            pending: Vec::new(),
            level: StreamLevel::new(),
        }
    }

    fn staging_buffer(&mut self, device: &wgpu::Device) -> wgpu::Buffer {
        self.free_stagings.pop().unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("receive meter readback"),
                size: OUTPUT_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
    }
}

/// Owns the GPU resources and filtered readings for received-stream meters.
pub struct ReceiveMeter {
    device: wgpu::Device,
    queue: wgpu::Queue,
    copy: ByteCopy,
    cs8: IqPowerPeak<i8>,
    f32: IqPowerPeak<f32>,
    cs16: HashMap<u32, IqPowerPeak<i16>>,
    streams: HashMap<StreamId, StreamMeter>,
}

impl ReceiveMeter {
    /// Build the GPU peak stages for the supplied device and queue.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> crate::Result<Self> {
        let cs8 = IqPowerPeak::<i8>::new(device, METER_SET_SIZE, METER_RANK)?;
        let f32 = IqPowerPeak::<f32>::new(device, METER_SET_SIZE, METER_RANK)?;
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            copy: ByteCopy::new(device)?,
            cs8,
            f32,
            cs16: HashMap::new(),
            streams: HashMap::new(),
        })
    }

    /// Encode the received GPU chunks for peak analysis.
    ///
    /// The chunks have already been uploaded once into clip storage; the
    /// meter copies the most recent samples into its fixed analyze window on
    /// the GPU and runs [`IqPowerPeak`] directly. `sample_rate` is the stream's
    /// sample rate in samples per second; each readback advances the CPU peak
    /// filter by the captured signal duration it covers.
    pub fn push_chunks(&mut self, chunks: &[GpuReceiveChunk], sample_rate: f64) {
        // Combine chunks per stream and format so a burst becomes one submit.
        let mut groups: Vec<(StreamId, IqFormat, Vec<&Chunk>)> = Vec::new();
        for item in chunks {
            let chunk = &item.chunk;
            if chunk.is_empty() {
                continue;
            }
            let format = chunk.format();
            if let Some((_, _, group)) = groups.iter_mut().find(|(stream_id, group_format, _)| {
                *stream_id == item.stream_id && *group_format == format
            }) {
                group.push(chunk);
            } else {
                groups.push((item.stream_id, format, vec![chunk]));
            }
        }
        for (stream_id, format, group) in groups {
            self.submit_group(stream_id, format, &group, sample_rate);
        }
    }

    fn submit_group(
        &mut self,
        stream_id: StreamId,
        format: IqFormat,
        chunks: &[&Chunk],
        sample_rate: f64,
    ) {
        let sample_bytes = format.bytes_per_sample();
        let mut total_samples: u64 = chunks.iter().map(|chunk| chunk.len() as u64).sum();
        if format == IqFormat::Cs8 && total_samples % 2 == 1 {
            // The i8 processor binds whole 32-bit words; drop an odd trailing
            // sample if a source ever delivers one.
            total_samples -= 1;
        }
        if total_samples == 0 {
            return;
        }
        let duration_seconds = if sample_rate.is_finite() && sample_rate > 0.0 {
            total_samples as f64 / sample_rate
        } else {
            0.0
        };
        let needed_bytes = METER_SET_SIZE * sample_bytes;

        let ReceiveMeter {
            device,
            queue,
            copy,
            cs8,
            f32,
            cs16,
            streams,
        } = self;
        let stream = streams
            .entry(stream_id)
            .or_insert_with(|| StreamMeter::new(device, format));
        stream.format = format;

        if stream.input_capacity < needed_bytes as u64 {
            stream.input_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("receive meter input"),
                size: needed_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            stream.input_capacity = needed_bytes as u64;
        }
        let input_buffer = stream
            .input_buffer
            .as_ref()
            .expect("input buffer created")
            .clone();
        let staging = stream.staging_buffer(device);

        let taken = total_samples.min(METER_SET_SIZE as u64);
        let source_start = total_samples - taken;
        let dest_start = METER_SET_SIZE as u64 - taken;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("receive meter"),
        });
        encoder.clear_buffer(&input_buffer, 0, Some(needed_bytes as u64));
        let mut chunk_start = 0u64;
        let sample_bytes_u64 = sample_bytes as u64;
        for chunk in chunks {
            let chunk_samples = chunk.len() as u64;
            let chunk_end = chunk_start + chunk_samples;
            let overlap_start = source_start.max(chunk_start);
            let overlap_end = (source_start + taken).min(chunk_end);
            if overlap_start < overlap_end {
                let src_byte = (overlap_start - chunk_start) * sample_bytes_u64;
                let dst_byte = (dest_start + (overlap_start - source_start)) * sample_bytes_u64;
                let byte_len = (overlap_end - overlap_start) * sample_bytes_u64;
                if let Err(error) = clip_gpu::copy_bytes(
                    copy,
                    device,
                    &mut encoder,
                    chunk.buffer(),
                    src_byte,
                    &input_buffer,
                    dst_byte,
                    byte_len,
                ) {
                    log::warn!("receive meter copy failed: {error}");
                    stream.free_stagings.push(staging);
                    return;
                }
            }
            chunk_start = chunk_end;
        }

        let shape = [1, METER_SET_SIZE as u64, 1];
        let output_shape = [1, 1, 1];
        let input_slice = input_buffer.slice(0..needed_bytes as u64);
        let output_slice = stream.output_buffer.slice(..);
        let encode_result = match format {
            IqFormat::Cs8 => {
                let input = TypedBufferSlice::<crate::Complex<i8>>::new(input_slice, shape);
                let output = TypedBufferSlice::<f32>::new(output_slice, output_shape);
                match (input, output) {
                    (Ok(input), Ok(output)) => cs8.encode(device, input, output, &mut encoder),
                    (Err(error), _) | (_, Err(error)) => Err(error),
                }
            }
            IqFormat::F32 => {
                let input = TypedBufferSlice::<crate::Complex<f32>>::new(input_slice, shape);
                let output = TypedBufferSlice::<f32>::new(output_slice, output_shape);
                match (input, output) {
                    (Ok(input), Ok(output)) => f32.encode(device, input, output, &mut encoder),
                    (Err(error), _) | (_, Err(error)) => Err(error),
                }
            }
            IqFormat::Cs16 { full_scale_bits } => {
                if !cs16.contains_key(&full_scale_bits) {
                    match IqPowerPeak::<i16>::new(
                        device,
                        METER_SET_SIZE,
                        METER_RANK,
                        f32::from_bits(full_scale_bits),
                    ) {
                        Ok(processor) => {
                            cs16.insert(full_scale_bits, processor);
                        }
                        Err(error) => {
                            log::warn!("receive meter i16 encode failed: {error}");
                            stream.free_stagings.push(staging);
                            return;
                        }
                    }
                }
                let input = TypedBufferSlice::<crate::Complex<i16>>::new(input_slice, shape);
                let output = TypedBufferSlice::<f32>::new(output_slice, output_shape);
                match (input, output) {
                    (Ok(input), Ok(output)) => cs16
                        .get_mut(&full_scale_bits)
                        .expect("processor inserted above")
                        .encode(device, input, output, &mut encoder),
                    (Err(error), _) | (_, Err(error)) => Err(error),
                }
            }
        };
        if let Err(error) = encode_result {
            log::warn!("receive meter encode failed: {error}");
            stream.free_stagings.push(staging);
            return;
        }
        encoder.copy_buffer_to_buffer(&stream.output_buffer, 0, &staging, 0, OUTPUT_BYTES);
        queue.submit([encoder.finish()]);

        let result = Arc::new(Mutex::new(None));
        let result_callback = Arc::clone(&result);
        {
            let slice = staging.slice(0..OUTPUT_BYTES);
            slice.map_async(wgpu::MapMode::Read, move |map_result| {
                let ok = match map_result {
                    Ok(()) => true,
                    Err(error) => {
                        log::warn!("receive meter readback map failed: {error}");
                        false
                    }
                };
                if let Ok(mut slot) = result_callback.lock() {
                    *slot = Some(ok);
                }
            });
        }
        stream.pending.push(PendingReadback {
            buffer: staging,
            result,
            duration_seconds,
        });
    }

    /// Poll pending readbacks and apply each completed measurement in FIFO
    /// order, advancing the CPU peak filter by that readback's captured signal
    /// duration. This intentionally takes no elapsed-time argument: gaps
    /// between delivered chunks do not advance the meter. Inactive streams are
    /// dropped by [`retain_streams`](Self::retain_streams).
    pub fn poll(&mut self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
        for stream in self.streams.values_mut() {
            loop {
                let Some(front) = stream.pending.first() else {
                    break;
                };
                let done = front.result.lock().ok().and_then(|slot| *slot);
                let Some(ok) = done else {
                    break;
                };
                let pending = stream.pending.remove(0);
                if !ok {
                    continue;
                }
                let mut measured = None;
                {
                    let slice = pending.buffer.slice(0..OUTPUT_BYTES);
                    if let Ok(view) = slice.get_mapped_range()
                        && view.len() >= 4
                    {
                        let value = f32::from_le_bytes([view[0], view[1], view[2], view[3]]);
                        if value.is_finite() {
                            measured = Some(value);
                        }
                    }
                }
                pending.buffer.unmap();
                stream.free_stagings.push(pending.buffer);
                if let Some(value) = measured {
                    stream.level.update(value, pending.duration_seconds);
                }
            }
        }
    }

    /// Drop GPU state for streams no longer reported active by the hardware
    /// source, along with i16 scale processors no remaining stream uses.
    ///
    /// A stream with readbacks still in flight is kept until a later call
    /// after [`poll`](Self::poll) has drained them, so mapped staging buffers
    /// are not dropped mid-map.
    pub fn retain_streams(&mut self, active: &BTreeSet<StreamId>) {
        self.streams
            .retain(|stream_id, stream| active.contains(stream_id) || !stream.pending.is_empty());
        let live_cs16: BTreeSet<u32> = self
            .streams
            .values()
            .filter_map(|stream| match stream.format {
                IqFormat::Cs16 { full_scale_bits } => Some(full_scale_bits),
                IqFormat::Cs8 | IqFormat::F32 => None,
            })
            .collect();
        self.cs16.retain(|bits, _| live_cs16.contains(bits));
    }

    /// Snapshot every stream that has a completed reading.
    pub(crate) fn snapshot_readings(&self) -> BTreeMap<StreamId, MeterReading> {
        self.streams
            .iter()
            .filter(|(_, stream)| stream.level.has_reading)
            .map(|(stream_id, stream)| (*stream_id, stream.level.reading))
            .collect()
    }

    /// The latest filtered reading for `stream_id`, if any batch has completed.
    pub fn reading(&self, stream_id: StreamId) -> Option<MeterReading> {
        self.streams
            .get(&stream_id)
            .filter(|stream| stream.level.has_reading)
            .map(|stream| stream.level.reading)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::RawIqSamples;
    use num_complex::Complex;

    #[test]
    fn stream_level_advances_only_with_captured_signal_time() {
        let mut level = StreamLevel::new();
        level.update(-20.0, 0.0);
        assert_eq!(level.reading.peak_db, -20.0);

        // A lower readback releases by the signal duration it covers; another
        // readback of equal duration advances the release further.
        level.update(-40.0, 0.02);
        let first = level.reading.peak_db;
        assert!(first < -20.0 && first > -40.0);
        level.update(-40.0, 0.02);
        let second = level.reading.peak_db;
        assert!(second < first);
        for _ in 0..200 {
            level.update(-40.0, 0.02);
        }
        assert!((level.reading.peak_db - (-40.0)).abs() < 0.01);

        // An increase still snaps immediately.
        level.update(-10.0, 0.0);
        assert_eq!(level.reading.peak_db, -10.0);
    }

    #[test]
    fn peak_filter_snaps_up_and_leaks_down() {
        let mut filter = PeakFilter::new(0.15);
        assert_eq!(filter.update(-10.0, 0.005), -10.0);
        // A decrease is smoothed with the first-order leaky integrator.
        let next = filter.update(-20.0, 0.15);
        let expected = -10.0 + (1.0 - (-1.0f64).exp()) as f32 * (-10.0);
        assert!((next - expected).abs() < 1e-4);
        // An increase is captured immediately even with zero elapsed time.
        assert_eq!(filter.update(-5.0, 0.0), -5.0);
        assert_eq!(filter.update(f32::NAN, 0.15), -5.0);
    }

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("receive meter test device"),
            ..Default::default()
        }))
        .ok()
    }

    #[test]
    fn receive_meter_reads_back_and_filters_gpu_peak() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping receive meter test");
            return;
        };
        let mut meter = ReceiveMeter::new(&device, &queue).expect("meter");
        let chunk = |amplitude: f32| {
            GpuReceiveChunk::upload(
                &device,
                &queue,
                7,
                chrono::Utc::now(),
                &RawIqSamples::CF32(vec![Complex::new(amplitude, 0.0); 4096].into_boxed_slice()),
            )
        };
        // 4096 samples at 204.8 kSPS are 20 ms of captured signal time.
        let sample_rate = 204_800.0;
        meter.push_chunks(&[chunk(0.5)], sample_rate);
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        let expected = 10.0 * 0.25f32.log10();
        let reading = meter.reading(7).expect("reading after readback");
        assert!((reading.peak_db - expected).abs() < 1e-3);

        // A lower-power batch is smoothed by the leaky integrator using the
        // batch's captured signal duration.
        meter.push_chunks(&[chunk(0.05)], sample_rate);
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        let first_release = meter.reading(7).unwrap().peak_db;
        assert!(first_release < expected);
        meter.push_chunks(&[chunk(0.05)], sample_rate);
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        let smoothed = meter.reading(7).unwrap();
        assert!(smoothed.peak_db < first_release);
        let target = 10.0 * 0.0025f32.log10();
        assert!(smoothed.peak_db < expected);
        assert!(smoothed.peak_db > target);

        // A higher-power batch is captured immediately.
        meter.push_chunks(&[chunk(0.7)], sample_rate);
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        let higher = 10.0 * 0.49f32.log10();
        let updated = meter.reading(7).unwrap();
        assert!((updated.peak_db - higher).abs() < 1e-3);

        // A stream with a readback in flight survives retention until poll
        // drains it, then is dropped once it is no longer active.
        meter.push_chunks(&[chunk(0.25)], sample_rate);
        let inactive = BTreeSet::new();
        meter.retain_streams(&inactive);
        assert!(
            meter.reading(7).is_some(),
            "a pending readback keeps the stream alive"
        );
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        meter.retain_streams(&inactive);
        assert!(meter.reading(7).is_none());
    }

    #[test]
    fn receive_meter_applies_completed_readbacks_in_order() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping receive meter test");
            return;
        };
        let mut meter = ReceiveMeter::new(&device, &queue).expect("meter");
        let chunk = |amplitude: f32| {
            GpuReceiveChunk::upload(
                &device,
                &queue,
                9,
                chrono::Utc::now(),
                &RawIqSamples::CF32(vec![Complex::new(amplitude, 0.0); 4096].into_boxed_slice()),
            )
        };
        // Submit three readbacks before polling so they complete together in
        // one poll. Each readback advances the release by its captured 20 ms.
        let sample_rate = 204_800.0;
        let duration = 0.02;
        for amplitude in [0.5, 0.25, 0.05] {
            meter.push_chunks(&[chunk(amplitude)], sample_rate);
        }
        meter
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        meter.poll();
        let mut expected = PeakFilter::new(METER_FILTER_TIME_CONSTANT_SECONDS);
        for amplitude in [0.5f32, 0.25, 0.05] {
            let db = 10.0 * (amplitude * amplitude).log10();
            expected.update(db, duration);
        }
        let reading = meter.reading(9).expect("reading after readbacks");
        assert!((reading.peak_db - expected.state).abs() < 1e-3);
    }
}
