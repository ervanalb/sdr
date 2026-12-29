//! Application-level GPU helpers that drive the DSP stages over clip chunks.
//!
//! Clip storage is a deque of GPU-backed chunks. This module adapts those
//! chunks to the public [`ByteCopy`] and [`IqConvert`] stages: it assembles
//! arbitrary sample ranges from chunk buffers on the GPU and converts complex
//! `f32` stage outputs into the clip's native storage format. All kernels and
//! pipelines live in `src/stages/`; this module only orchestrates them.

use num_complex::Complex;
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device};

use crate::{ByteCopy, IqConvert, TypedBufferSlice};
use crate::{
    batch::IqFormat,
    core_state::ClipWindow,
    document::{Chunk, ClipData, ClipDescriptor},
};

/// Copy `byte_len` bytes between GPU buffers using the [`ByteCopy`] stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_bytes(
    copy: &mut ByteCopy,
    device: &Device,
    encoder: &mut CommandEncoder,
    src: &Buffer,
    src_byte: u64,
    dst: &Buffer,
    dst_byte: u64,
    byte_len: u64,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    let src_end = src_byte
        .checked_add(byte_len)
        .ok_or_else(|| "GPU copy range overflow".to_string())?;
    let dst_end = dst_byte
        .checked_add(byte_len)
        .ok_or_else(|| "GPU copy range overflow".to_string())?;
    if src_end > src.size() {
        return Err(format!(
            "GPU copy source range {src_byte}..{src_end} exceeds buffer size {}",
            src.size()
        ));
    }
    if dst_end > dst.size() {
        return Err(format!(
            "GPU copy destination range {dst_byte}..{dst_end} exceeds buffer size {}",
            dst.size()
        ));
    }
    let input = TypedBufferSlice::<u8>::new(src.slice(src_byte..src_end), [byte_len, 1, 1])
        .map_err(|error| error.to_string())?;
    let output = TypedBufferSlice::<u8>::new(dst.slice(dst_byte..dst_end), [byte_len, 1, 1])
        .map_err(|error| error.to_string())?;
    copy.encode(device, input, output, encoder)
        .map_err(|error| error.to_string())
}

/// Read-only view of a clip's retained chunk handles used by GPU copy and
/// analysis helpers.
pub(crate) trait ClipSampleSource {
    fn descriptor(&self) -> &ClipDescriptor;
    fn start_index(&self) -> isize;
    fn end_index(&self) -> isize;
    fn chunk(&self, index: isize) -> Option<&Chunk>;
}

impl ClipSampleSource for ClipData {
    fn descriptor(&self) -> &ClipDescriptor {
        &self.descriptor
    }

    fn start_index(&self) -> isize {
        self.chunks.start_index()
    }

    fn end_index(&self) -> isize {
        self.chunks.end_index()
    }

    fn chunk(&self, index: isize) -> Option<&Chunk> {
        self.chunks.get(index)
    }
}

impl ClipSampleSource for ClipWindow {
    fn descriptor(&self) -> &ClipDescriptor {
        &self.descriptor
    }

    fn start_index(&self) -> isize {
        self.start_index
    }

    fn end_index(&self) -> isize {
        self.end_index
    }

    fn chunk(&self, index: isize) -> Option<&Chunk> {
        ClipWindow::chunk(self, index)
    }
}

/// Record clearing `dst` and copying `sample_count` samples beginning at
/// `start_sample` (relative to the clip's reference time) into `dst` starting
/// at byte zero.
///
/// Samples outside the clip's retained range are zero-filled. `dst` must have
/// `COPY_DST` (for the clear) and enough space for the padded byte length.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_clip_samples(
    copy: &mut ByteCopy,
    device: &Device,
    encoder: &mut CommandEncoder,
    clip: &impl ClipSampleSource,
    format: IqFormat,
    start_sample: i128,
    sample_count: u64,
    dst: &Buffer,
) -> Result<(), String> {
    let bytes_per_sample = format.bytes_per_sample() as u128;
    let total_bytes = (sample_count as u128)
        .checked_mul(bytes_per_sample)
        .filter(|bytes| *bytes <= u64::MAX as u128)
        .ok_or_else(|| "clip sample range is too large".to_string())? as u64;
    if total_bytes == 0 {
        return Ok(());
    }
    let padded = total_bytes.next_multiple_of(4);
    if padded > dst.size() {
        return Err(format!(
            "clip sample range needs {padded} bytes but destination buffer is {} bytes",
            dst.size()
        ));
    }
    if !dst.usage().contains(BufferUsages::COPY_DST) {
        return Err("clip sample destination buffer is missing COPY_DST usage".to_string());
    }
    encoder.clear_buffer(dst, 0, Some(padded));

    let chunk_size = clip.descriptor().chunk_size as i128;
    if chunk_size <= 0 {
        return Ok(());
    }
    let retained_start_index = clip.start_index() as i128;
    let retained_end_index = clip.end_index() as i128;
    let retained_start_sample = retained_start_index * chunk_size;
    let retained_end_sample = retained_end_index * chunk_size;
    let range_start = start_sample;
    let range_end = start_sample + sample_count as i128;
    let copy_start = range_start.max(retained_start_sample);
    let copy_end = range_end.min(retained_end_sample);
    if copy_start >= copy_end {
        return Ok(());
    }
    let first_chunk = copy_start.div_euclid(chunk_size) as isize;
    let last_chunk = (copy_end - 1).div_euclid(chunk_size) as isize;
    let bytes_per_sample = bytes_per_sample as u64;
    for index in first_chunk..=last_chunk {
        let Some(chunk) = clip.chunk(index) else {
            continue;
        };
        if chunk.format() != format {
            return Err("clip combines different IQ sample formats".to_string());
        }
        let chunk_start = index as i128 * chunk_size;
        let chunk_length = (chunk.len() as i128).min(chunk_size);
        let chunk_end = chunk_start + chunk_length;
        let overlap_start = copy_start.max(chunk_start);
        let overlap_end = copy_end.min(chunk_end);
        if overlap_start >= overlap_end {
            continue;
        }
        let src_byte = ((overlap_start - chunk_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample offset overflow".to_string())?;
        let dst_byte = ((overlap_start - range_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample offset overflow".to_string())?;
        let byte_len = ((overlap_end - overlap_start) as u64)
            .checked_mul(bytes_per_sample)
            .ok_or_else(|| "clip sample length overflow".to_string())?;
        copy_bytes(
            copy,
            device,
            encoder,
            chunk.buffer(),
            src_byte,
            dst,
            dst_byte,
            byte_len,
        )?;
    }
    Ok(())
}

/// A complex `f32` to native storage format converter for the non-f32 formats.
pub(crate) enum ConvertStage {
    I8(IqConvert<i8>),
    I16(IqConvert<i16>),
}

impl ConvertStage {
    /// Build the conversion stage for `format`; fails for `F32`, which needs
    /// no conversion.
    pub(crate) fn new(device: &Device, format: IqFormat) -> Result<Self, String> {
        match format {
            IqFormat::Cs8 => IqConvert::<i8>::new(device)
                .map(ConvertStage::I8)
                .map_err(|error| error.to_string()),
            IqFormat::Cs16 { .. } => IqConvert::<i16>::new(device, format.full_scale())
                .map(ConvertStage::I16)
                .map_err(|error| error.to_string()),
            IqFormat::F32 => Err("f32 storage needs no format conversion".to_string()),
        }
    }

    /// Convert `sample_count` complex `f32` samples from the start of `src`
    /// into `dst` in the stage's storage format.
    pub(crate) fn encode(
        &mut self,
        device: &Device,
        src: &Buffer,
        sample_count: u64,
        dst: &Buffer,
        encoder: &mut CommandEncoder,
    ) -> Result<(), String> {
        let input_bytes = sample_count
            .checked_mul(8)
            .ok_or_else(|| "IQ conversion input size overflow".to_string())?;
        if input_bytes > src.size() {
            return Err(format!(
                "IQ conversion input needs {input_bytes} bytes but buffer is {} bytes",
                src.size()
            ));
        }
        let output_bytes = match self {
            ConvertStage::I8(_) => sample_count
                .checked_mul(2)
                .ok_or_else(|| "IQ conversion output size overflow".to_string())?,
            ConvertStage::I16(_) => sample_count
                .checked_mul(4)
                .ok_or_else(|| "IQ conversion output size overflow".to_string())?,
        };
        if output_bytes > dst.size() {
            return Err(format!(
                "IQ conversion output needs {output_bytes} bytes but buffer is {} bytes",
                dst.size()
            ));
        }
        let input =
            TypedBufferSlice::<Complex<f32>>::new(src.slice(0..input_bytes), [sample_count, 1, 1])
                .map_err(|error| error.to_string())?;
        let result = match self {
            ConvertStage::I8(stage) => {
                let output = TypedBufferSlice::<Complex<i8>>::new(
                    dst.slice(0..output_bytes),
                    [sample_count, 1, 1],
                )
                .map_err(|error| error.to_string())?;
                stage.encode(device, input, output, encoder)
            }
            ConvertStage::I16(stage) => {
                let output = TypedBufferSlice::<Complex<i16>>::new(
                    dst.slice(0..output_bytes),
                    [sample_count, 1, 1],
                )
                .map_err(|error| error.to_string())?;
                stage.encode(device, input, output, encoder)
            }
        };
        result.map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chunked_deque::ChunkedDeque,
        document::{Chunk, ClipData, ClipDescriptor},
        hardware::RawIqSamples,
    };

    fn gpu() -> Option<(Device, wgpu::Queue)> {
        crate::test_gpu::gpu()
    }

    fn upload(device: &Device, bytes: &[u8]) -> Buffer {
        let padded = bytes.len().max(4).next_multiple_of(4);
        let mut content = vec![0u8; padded];
        content[..bytes.len()].copy_from_slice(bytes);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip gpu test buffer"),
            size: padded as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut view = buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("mapped buffer");
            view.copy_from_slice(&content);
        }
        buffer.unmap();
        buffer
    }

    fn read_back(device: &Device, queue: &wgpu::Queue, buffer: &Buffer) -> Vec<u8> {
        let size = buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip gpu test readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        rx.recv().expect("map callback").expect("map");
        let data = slice.get_mapped_range().expect("mapped").to_vec();
        staging.unmap();
        data
    }

    #[test]
    fn copy_clip_samples_zero_fills_outside_retained_range_with_odd_cs8_chunk() {
        let Some((device, queue)) = gpu() else {
            eprintln!("no GPU adapter, skipping GPU clip copy test");
            return;
        };
        let mut copy = ByteCopy::new(&device).expect("byte copy");
        let samples = RawIqSamples::CS8(
            vec![Complex::new(1i8, 2), Complex::new(3, 4), Complex::new(5, 6)].into_boxed_slice(),
        );
        let mut chunks = ChunkedDeque::new();
        chunks.push_back(Chunk::upload(&device, &queue, &samples));
        let clip = ClipData {
            descriptor: ClipDescriptor {
                name: "odd".into(),
                direction: crate::document::ClipDirection::Receive,
                frequency: 0.0,
                sample_rate: 3.0,
                reference_time: 0.0,
                chunk_size: 3,
                fft_size: 4,
                averaging_count: 1,
            },
            chunks,
        };
        let out = upload(&device, &[0u8; 12]);
        let mut encoder = device.create_command_encoder(&Default::default());
        copy_clip_samples(
            &mut copy,
            &device,
            &mut encoder,
            &clip,
            IqFormat::Cs8,
            -1,
            5,
            &out,
        )
        .unwrap();
        queue.submit([encoder.finish()]);
        let actual = read_back(&device, &queue, &out);
        assert_eq!(
            &actual[..10],
            &[0, 0, 1, 2, 3, 4, 5, 6, 0, 0],
            "one leading zero sample, three clip samples, one trailing zero"
        );
    }
}
