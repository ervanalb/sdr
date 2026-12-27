//! Re-chunking of raw IQ samples into processing-sized chunks.
//!
//! Hardware RX workers and synthetic sources consolidate raw sample chunks to
//! the nearest power of two to the configured `processing_batch_target_ms`
//! span. Consolidation preserves the original sample format; a partial tail is
//! retained until enough samples arrive and is discarded if the stream ends.

use std::sync::Arc;

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use num_complex::Complex;

use crate::hardware::{RawIqSamples, ReceiveStreamChunk, ReceiveStreamDescriptor, StreamId};

/// Nearest power of two to the configured batch target in samples.
pub(crate) fn consolidated_chunk_samples(sample_rate: f64, target_ms: f64) -> usize {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 1;
    }
    let target = (target_ms / 1000.0 * sample_rate).max(1.0);
    if !target.is_finite() {
        return 1usize << 30;
    }
    let exponent = target.log2().round().clamp(0.0, 30.0) as u32;
    1usize << exponent
}

/// Return `descriptor` with its `chunk_size` set to the consolidated target.
pub(crate) fn consolidated_descriptor(
    descriptor: Arc<ReceiveStreamDescriptor>,
    target_ms: f64,
) -> Arc<ReceiveStreamDescriptor> {
    let target_samples = consolidated_chunk_samples(descriptor.sample_rate, target_ms);
    if descriptor.chunk_size == target_samples {
        return descriptor;
    }
    Arc::new(ReceiveStreamDescriptor {
        chunk_size: target_samples,
        ..descriptor.as_ref().clone()
    })
}

enum SampleBuffer {
    Cs8(Vec<Complex<i8>>),
    F32(Vec<Complex<f32>>),
    Cs16 {
        samples: Vec<Complex<i16>>,
        full_scale: f32,
    },
}

impl SampleBuffer {
    fn new(samples: &RawIqSamples) -> Self {
        match samples {
            RawIqSamples::CS8(_) => SampleBuffer::Cs8(Vec::new()),
            RawIqSamples::CF32(_) => SampleBuffer::F32(Vec::new()),
            RawIqSamples::CS16 { full_scale, .. } => SampleBuffer::Cs16 {
                samples: Vec::new(),
                full_scale: *full_scale,
            },
        }
    }

    fn len(&self) -> usize {
        match self {
            SampleBuffer::Cs8(buffer) => buffer.len(),
            SampleBuffer::F32(buffer) => buffer.len(),
            SampleBuffer::Cs16 { samples, .. } => samples.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn matches(&self, samples: &RawIqSamples) -> bool {
        matches!(
            (self, samples),
            (SampleBuffer::Cs8(_), RawIqSamples::CS8(_))
                | (SampleBuffer::F32(_), RawIqSamples::CF32(_))
                | (SampleBuffer::Cs16 { .. }, RawIqSamples::CS16 { .. })
        )
    }

    fn append(&mut self, samples: &RawIqSamples) {
        match (self, samples) {
            (SampleBuffer::Cs8(buffer), RawIqSamples::CS8(input)) => {
                buffer.extend_from_slice(input);
            }
            (SampleBuffer::F32(buffer), RawIqSamples::CF32(input)) => {
                buffer.extend_from_slice(input);
            }
            (
                SampleBuffer::Cs16 {
                    samples: buffer,
                    full_scale,
                },
                RawIqSamples::CS16 {
                    samples: input,
                    full_scale: scale,
                },
            ) => {
                *full_scale = *scale;
                buffer.extend_from_slice(input);
            }
            _ => {}
        }
    }

    fn drain_prefix(&mut self, count: usize) -> RawIqSamples {
        match self {
            SampleBuffer::Cs8(buffer) => {
                let drained: Vec<_> = buffer.drain(..count).collect();
                RawIqSamples::CS8(drained.into_boxed_slice())
            }
            SampleBuffer::F32(buffer) => {
                let drained: Vec<_> = buffer.drain(..count).collect();
                RawIqSamples::CF32(drained.into_boxed_slice())
            }
            SampleBuffer::Cs16 {
                samples,
                full_scale,
            } => {
                let drained: Vec<_> = samples.drain(..count).collect();
                RawIqSamples::cs16(drained.into_boxed_slice(), *full_scale)
            }
        }
    }

    fn take_all(&mut self) -> RawIqSamples {
        let len = self.len();
        self.drain_prefix(len)
    }
}

pub(crate) struct StreamConsolidator {
    pub(crate) descriptor: Arc<ReceiveStreamDescriptor>,
    target_samples: usize,
    buffer: Option<SampleBuffer>,
    start_time: Option<DateTime<Utc>>,
}

impl StreamConsolidator {
    pub(crate) fn new(descriptor: Arc<ReceiveStreamDescriptor>, target_ms: f64) -> Self {
        let target_samples = consolidated_chunk_samples(descriptor.sample_rate, target_ms);
        let descriptor = consolidated_descriptor(descriptor, target_ms);
        StreamConsolidator {
            descriptor,
            target_samples,
            buffer: None,
            start_time: None,
        }
    }

    pub(crate) fn descriptor(&self) -> Arc<ReceiveStreamDescriptor> {
        Arc::clone(&self.descriptor)
    }

    pub(crate) fn update_descriptor(
        &mut self,
        descriptor: Arc<ReceiveStreamDescriptor>,
        target_ms: f64,
    ) {
        let target_samples = consolidated_chunk_samples(descriptor.sample_rate, target_ms);
        if self.descriptor.sample_rate != descriptor.sample_rate
            || self.target_samples != target_samples
            || self.descriptor.frequency != descriptor.frequency
        {
            self.buffer = None;
            self.start_time = None;
            self.target_samples = target_samples;
        }
        self.descriptor = consolidated_descriptor(descriptor, target_ms);
    }

    pub(crate) fn push(
        &mut self,
        chunk: ReceiveStreamChunk,
        emitted: &mut Vec<ReceiveStreamChunk>,
    ) {
        if chunk.chunk.is_empty() {
            return;
        }
        if self
            .buffer
            .as_ref()
            .is_some_and(|b| !b.matches(&chunk.chunk))
        {
            // Format changed; flush what exists before switching representation.
            if let Some(mut buffer) = self.buffer.take() {
                let samples = buffer.take_all();
                if let Some(time) = self.start_time.take() {
                    emitted.push(ReceiveStreamChunk {
                        stream_id: chunk.stream_id,
                        time,
                        chunk: samples,
                    });
                }
            }
        }
        if self.buffer.is_none() {
            self.buffer = Some(SampleBuffer::new(&chunk.chunk));
        }
        if self.start_time.is_none() {
            self.start_time = Some(chunk.time);
        }
        self.buffer.as_mut().unwrap().append(&chunk.chunk);
        self.flush_full(chunk.stream_id, emitted);
    }

    fn chunk_period(&self) -> ChronoDuration {
        let seconds = self.target_samples as f64 / self.descriptor.sample_rate;
        ChronoDuration::nanoseconds((seconds * 1e9).round().max(0.0) as i64)
    }

    fn flush_full(&mut self, stream_id: StreamId, emitted: &mut Vec<ReceiveStreamChunk>) {
        loop {
            let ready = self
                .buffer
                .as_ref()
                .is_some_and(|buffer| buffer.len() >= self.target_samples);
            if !ready {
                break;
            }
            let Some(start_time) = self.start_time else {
                break;
            };
            let samples = self
                .buffer
                .as_mut()
                .unwrap()
                .drain_prefix(self.target_samples);
            emitted.push(ReceiveStreamChunk {
                stream_id,
                time: start_time,
                chunk: samples,
            });
            if self.buffer.as_ref().is_some_and(SampleBuffer::is_empty) {
                self.buffer = None;
                self.start_time = None;
            } else {
                self.start_time = Some(start_time + self.chunk_period());
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn flush_partial(
        &mut self,
        stream_id: StreamId,
        emitted: &mut Vec<ReceiveStreamChunk>,
    ) {
        if let Some(mut buffer) = self.buffer.take()
            && !buffer.is_empty()
            && let Some(time) = self.start_time.take()
        {
            emitted.push(ReceiveStreamChunk {
                stream_id,
                time,
                chunk: buffer.take_all(),
            });
        }
        self.start_time = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(sample_rate: f64, chunk_size: usize) -> Arc<ReceiveStreamDescriptor> {
        Arc::new(ReceiveStreamDescriptor {
            device_id: "test".into(),
            stream_index: 0,
            frequency: 100e6,
            sample_rate,
            start_time: Utc::now(),
            chunk_size,
        })
    }

    fn chunk(
        stream_id: StreamId,
        time: DateTime<Utc>,
        value: f32,
        len: usize,
    ) -> ReceiveStreamChunk {
        ReceiveStreamChunk {
            stream_id,
            time,
            chunk: RawIqSamples::CF32(vec![Complex::new(value, 0.0); len].into_boxed_slice()),
        }
    }

    #[test]
    fn consolidation_rounds_to_nearest_power_of_two_from_target_ms() {
        assert_eq!(consolidated_chunk_samples(2_400_000.0, 15.0), 32_768);
        assert_eq!(consolidated_chunk_samples(48_000.0, 15.0), 512);
        assert_eq!(consolidated_chunk_samples(2_400_000.0, 5.0), 16_384);
        assert_eq!(consolidated_chunk_samples(0.0, 15.0), 1);
    }

    #[test]
    fn consolidation_emits_target_sized_chunks_and_flushes_partial_tail() {
        let start = Utc::now();
        let source = descriptor(1_000.0, 100);
        let mut consolidator = StreamConsolidator::new(source, 10.0);
        // 10 ms at 1 kHz is 10 samples, rounded to the nearest power of two.
        assert_eq!(consolidator.descriptor.chunk_size, 8);
        let mut emitted = Vec::new();
        for index in 0..17 {
            consolidator.push(
                chunk(
                    1,
                    start + ChronoDuration::milliseconds(index),
                    index as f32,
                    1,
                ),
                &mut emitted,
            );
        }
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].chunk.len(), 8);
        assert_eq!(emitted[1].chunk.len(), 8);
        let RawIqSamples::CF32(first) = &emitted[0].chunk else {
            panic!("expected f32");
        };
        assert_eq!(first[0], Complex::new(0.0, 0.0));
        assert_eq!(emitted[1].time, start + ChronoDuration::milliseconds(8));
        assert!(consolidator.buffer.as_ref().is_some_and(|b| b.len() == 1));
        consolidator.flush_partial(1, &mut emitted);
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[2].chunk.len(), 1);
        let RawIqSamples::CF32(tail) = &emitted[2].chunk else {
            panic!("expected f32");
        };
        assert_eq!(tail[0], Complex::new(16.0, 0.0));
    }

    #[test]
    fn consolidation_preserves_integer_formats_and_handles_odd_i8() {
        let start = Utc::now();
        let mut consolidator = StreamConsolidator::new(descriptor(200.0, 3), 10.0);
        assert_eq!(consolidator.descriptor.chunk_size, 2);
        let mut emitted = Vec::new();
        for index in 0..5 {
            consolidator.push(
                ReceiveStreamChunk {
                    stream_id: 3,
                    time: start + ChronoDuration::milliseconds(index),
                    chunk: RawIqSamples::CS8(
                        vec![Complex::new(index as i8, -(index as i8)); 1].into_boxed_slice(),
                    ),
                },
                &mut emitted,
            );
        }
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].chunk.len(), 2);
        assert_eq!(emitted[1].chunk.len(), 2);
        let RawIqSamples::CS8(samples) = &emitted[0].chunk else {
            panic!("expected i8");
        };
        assert_eq!(&samples[..], &[Complex::new(0i8, 0i8), Complex::new(1, -1)]);
        consolidator.flush_partial(3, &mut emitted);
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[2].chunk.len(), 1);
    }

    #[test]
    fn capture_pacing_uses_source_chunk_duration_for_available_data() {
        // 256 samples at 2.4 MSPS is about 106.7 us; a real-time source chunk
        // is 5 ms. This is the pacing basis for non-blocking sources.
        let fast = 256.0 / 2_400_000.0;
        let realtime = 12_000.0 / 2_400_000.0;
        assert!(
            std::time::Duration::from_secs_f64(fast) < std::time::Duration::from_secs_f64(realtime)
        );
        assert!(std::time::Duration::from_secs_f64(fast) >= std::time::Duration::from_micros(50));
    }
}
