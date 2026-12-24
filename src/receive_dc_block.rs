//! GPU DC blocking for captured receive streams.
//!
//! When a receive stream enables DC blocking, captured chunks are uploaded to
//! GPU clip storage and then passed through the [`DcBlocker`] stage before the
//! receive meter or recording uses them. Each stream owns an independent stage
//! so its leaky-integrator DC estimate and dither sequence continue across
//! chunks. The stage writes a fresh GPU chunk buffer; the uploaded input chunk
//! is never mutated in place.

use std::collections::HashMap;

use num_complex::Complex;

use crate::batch::IqFormat;
use crate::document::{Chunk, GpuReceiveChunk};
use crate::hardware::StreamId;
use crate::stages::DcBlocker;
use crate::{Result, TypedBufferSlice, TypedElement};

/// Time constant of the receive DC-blocking leaky integrator, in seconds.
///
/// About 3.2 Hz high-pass cutoff: fast enough to remove a capture-start or
/// retune DC transient within a fraction of a second while staying narrow
/// enough to preserve signals offset from the center bin.
pub const DC_BLOCK_TIME_CONSTANT_SECONDS: f64 = 0.05;

/// Per-stream DC blocker configuration for one core tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcBlockStreamConfig {
    /// Whether captured chunks from this stream should be DC blocked.
    pub enabled: bool,
    /// Stream sample rate in samples per second.
    pub sample_rate: f64,
}

/// Owns per-stream GPU DC blocker stages for live capture.
#[derive(Debug, Default)]
pub struct ReceiveDcBlocker {
    streams: HashMap<StreamId, StreamBlocker>,
}

#[derive(Debug)]
struct StreamBlocker {
    key: BlockerKey,
    stage: BlockStage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockerKey {
    format: IqFormat,
    time_constant_bits: u32,
}

#[derive(Debug)]
enum BlockStage {
    I8(DcBlocker<i8>),
    I16(DcBlocker<i16>),
    F32(DcBlocker<f32>),
}

impl BlockStage {
    fn new(device: &wgpu::Device, format: IqFormat, time_constant_samples: f32) -> Result<Self> {
        Ok(match format {
            IqFormat::Cs8 => BlockStage::I8(DcBlocker::<i8>::new(device, time_constant_samples)?),
            IqFormat::F32 => BlockStage::F32(DcBlocker::<f32>::new(device, time_constant_samples)?),
            IqFormat::Cs16 { full_scale_bits } => BlockStage::I16(DcBlocker::<i16>::new(
                device,
                time_constant_samples,
                f32::from_bits(full_scale_bits),
            )?),
        })
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        chunk: &Chunk,
        output: &wgpu::Buffer,
        len: usize,
    ) -> Result<()> {
        match self {
            BlockStage::I8(stage) => encode_stage(stage, device, encoder, chunk, output, len),
            BlockStage::I16(stage) => encode_stage(stage, device, encoder, chunk, output, len),
            BlockStage::F32(stage) => encode_stage(stage, device, encoder, chunk, output, len),
        }
    }
}

fn encode_stage<T>(
    stage: &mut DcBlocker<T>,
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    chunk: &Chunk,
    output: &wgpu::Buffer,
    len: usize,
) -> Result<()>
where
    Complex<T>: TypedElement,
{
    let shape = [len as u64, 1, 1];
    let input = TypedBufferSlice::<Complex<T>>::new(chunk.buffer().slice(..), shape)?;
    let output = TypedBufferSlice::<Complex<T>>::new(output.slice(..), shape)?;
    stage.encode(device, input, output, encoder)
}

fn time_constant_samples(sample_rate: f64) -> f32 {
    if sample_rate.is_finite() && sample_rate > 0.0 {
        (sample_rate * DC_BLOCK_TIME_CONSTANT_SECONDS).clamp(1.0, f64::from(f32::MAX)) as f32
    } else {
        1.0
    }
}

impl ReceiveDcBlocker {
    /// Create an empty DC blocker registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// DC block the enabled streams in `chunks` in place.
    ///
    /// Streams that are disabled or no longer active have their per-stream
    /// stage state dropped, so re-enabling a stream starts from a zero DC
    /// estimate and a fresh dither sequence. Enabled chunks are uploaded
    /// already; each one is read by the GPU stage and replaced with a fresh
    /// GPU chunk holding the DC-blocked result. A stage failure leaves that
    /// chunk unchanged and logs a warning.
    pub fn process(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        chunks: &mut [GpuReceiveChunk],
        configs: &HashMap<StreamId, DcBlockStreamConfig>,
    ) {
        self.streams
            .retain(|stream_id, _| configs.get(stream_id).is_some_and(|config| config.enabled));

        let mut encoder: Option<wgpu::CommandEncoder> = None;
        let mut blocked = 0usize;
        for item in chunks.iter_mut() {
            let Some(config) = configs.get(&item.stream_id) else {
                continue;
            };
            if !config.enabled || item.chunk.is_empty() {
                continue;
            }
            let format = item.chunk.format();
            let time_constant = time_constant_samples(config.sample_rate);
            let key = BlockerKey {
                format,
                time_constant_bits: time_constant.to_bits(),
            };
            if self
                .streams
                .get(&item.stream_id)
                .is_none_or(|state| state.key != key)
            {
                match BlockStage::new(device, format, time_constant) {
                    Ok(stage) => {
                        self.streams
                            .insert(item.stream_id, StreamBlocker { key, stage });
                    }
                    Err(error) => {
                        log::warn!(
                            "DC blocker setup failed for stream {}: {error}",
                            item.stream_id
                        );
                        self.streams.remove(&item.stream_id);
                        continue;
                    }
                }
            }

            let stream = self
                .streams
                .get_mut(&item.stream_id)
                .expect("stage inserted above");
            let len = item.chunk.len();
            let output = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("DC blocked IQ chunk"),
                size: item.chunk.buffer().size(),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let encoder = encoder.get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("receive DC block"),
                })
            });
            match stream
                .stage
                .encode(device, encoder, &item.chunk, &output, len)
            {
                Ok(()) => {
                    item.chunk = Chunk::from_gpu_buffer(device, queue, output, format, len);
                    blocked += 1;
                }
                Err(error) => {
                    log::warn!(
                        "DC blocker encode failed for stream {}: {error}",
                        item.stream_id
                    );
                }
            }
        }

        if blocked > 0
            && let Some(encoder) = encoder
        {
            queue.submit([encoder.finish()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::RawIqSamples;
    use chrono::Utc;

    #[test]
    fn dc_block_removes_f32_offset_and_disabled_passes_through() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping receive DC blocker test");
            return;
        };
        let samples: Box<[Complex<f32>]> =
            vec![Complex::new(0.25f32, -0.125f32); 4096].into_boxed_slice();
        let raw = RawIqSamples::CF32(samples);
        let mut chunks = vec![GpuReceiveChunk::upload(
            &device,
            &queue,
            7,
            Utc::now(),
            &raw,
        )];
        let configs = HashMap::from([(
            7,
            DcBlockStreamConfig {
                enabled: false,
                sample_rate: 200.0,
            },
        )]);
        let mut blocker = ReceiveDcBlocker::new();
        blocker.process(&device, &queue, &mut chunks, &configs);
        let RawIqSamples::CF32(unchanged) = chunks[0].chunk.read_samples().unwrap() else {
            panic!("expected f32 chunk");
        };
        assert!(
            unchanged
                .iter()
                .all(|sample| *sample == Complex::new(0.25, -0.125))
        );

        // With a 10-sample time constant the offset decays almost completely.
        let configs = HashMap::from([(
            7,
            DcBlockStreamConfig {
                enabled: true,
                sample_rate: 200.0,
            },
        )]);
        blocker.process(&device, &queue, &mut chunks, &configs);
        let RawIqSamples::CF32(blocked) = chunks[0].chunk.read_samples().unwrap() else {
            panic!("expected f32 chunk");
        };
        let tail: f32 = blocked[4000..]
            .iter()
            .map(|sample| sample.re.abs().max(sample.im.abs()))
            .fold(0.0, f32::max);
        assert!(tail < 1e-3, "residual DC in tail: {tail}");
        assert!(
            blocked[0].re > 0.0 && blocked[0].re < 0.25,
            "first sample must be partially blocked: {}",
            blocked[0].re
        );
    }

    #[test]
    fn dc_block_preserves_integer_formats_and_handles_odd_i8() {
        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping receive DC blocker integer test");
            return;
        };
        let mut blocker = ReceiveDcBlocker::new();
        let time = Utc::now();

        let i8_raw = RawIqSamples::CS8(vec![Complex::new(100i8, -100i8); 3].into_boxed_slice());
        let mut chunks = vec![GpuReceiveChunk::upload(&device, &queue, 9, time, &i8_raw)];
        let configs = HashMap::from([(
            9,
            DcBlockStreamConfig {
                enabled: true,
                sample_rate: 200.0,
            },
        )]);
        blocker.process(&device, &queue, &mut chunks, &configs);
        assert_eq!(chunks[0].chunk.format(), IqFormat::Cs8);
        let RawIqSamples::CS8(i8_blocked) = chunks[0].chunk.read_samples().unwrap() else {
            panic!("expected i8 chunk");
        };
        assert_eq!(i8_blocked.len(), 3);
        assert!(i8_blocked[0].re < 100 && i8_blocked[0].im > -100);

        let i16_raw = RawIqSamples::cs16(
            vec![Complex::new(1000i16, -1000i16); 4].into_boxed_slice(),
            2048.0,
        );
        let mut chunks = vec![GpuReceiveChunk::upload(&device, &queue, 10, time, &i16_raw)];
        let configs = HashMap::from([(
            10,
            DcBlockStreamConfig {
                enabled: true,
                sample_rate: 200.0,
            },
        )]);
        blocker.process(&device, &queue, &mut chunks, &configs);
        assert_eq!(chunks[0].chunk.format(), IqFormat::cs16(2048.0));
        let RawIqSamples::CS16 {
            samples,
            full_scale,
        } = chunks[0].chunk.read_samples().unwrap()
        else {
            panic!("expected i16 chunk");
        };
        assert_eq!(full_scale, 2048.0);
        assert_eq!(samples.len(), 4);
        assert!(samples[0].re < 1000 && samples[0].im > -1000);
    }
}
