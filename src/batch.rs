//! Processing cadences and batch quantization.
//!
//! Processor streams and spectrogram streams each advance on their own cadence
//! targeting `processing_batch_target_ms` (15 ms by default). The processor
//! cadence is quantized to the shared processor front-end STFT FFT; the
//! spectrogram cadence is quantized to the clip's spectrogram FFT. Each stream
//! accumulates and uploads its own batches independently.
//!
//! The cadence uses an error-diffusing accumulator: incoming samples are
//! accumulated until enough whole FFT quanta are available for the next batch.
//! Because the target duration is rarely an exact multiple of an FFT period,
//! the number of FFTs in successive batches alternates slightly (for example
//! 4 and 5) so the long-run cadence matches the target. Samples that do not
//! complete the next batch stay in the stream's small remainder buffer.

use crate::{
    document::ClipDescriptor,
    hardware::RawIqSamples,
    preferences::{
        DEFAULT_PROCESSING_BATCH_TARGET_MS, DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ,
        normalize_processing_batch_target_ms,
    },
};
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide batch target, stored as `f64` bits so analysis workers can read
/// it without locking.
static BATCH_TARGET_MS_BITS: AtomicU64 =
    AtomicU64::new(DEFAULT_PROCESSING_BATCH_TARGET_MS.to_bits());

/// The configured batch target in milliseconds.
pub fn processing_batch_target_ms() -> f64 {
    f64::from_bits(BATCH_TARGET_MS_BITS.load(Ordering::Relaxed))
}

/// Apply a new batch target to this process. The unified pipeline reads the
/// value for subsequent batches without resetting processor state.
pub fn set_processing_batch_target_ms(target_ms: f64) {
    let target_ms = normalize_processing_batch_target_ms(target_ms);
    BATCH_TARGET_MS_BITS.store(target_ms.to_bits(), Ordering::Relaxed);
}

/// Wire/GPU sample format of a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqFormat {
    Cs8,
    F32,
    /// Complex `i16` samples normalized by the stored full-scale value. The
    /// scale is kept as bits so the format remains `Copy` and `Eq`.
    Cs16 {
        full_scale_bits: u32,
    },
}

impl IqFormat {
    /// Build the complex `i16` format for `full_scale`.
    pub fn cs16(full_scale: f32) -> Self {
        IqFormat::Cs16 {
            full_scale_bits: full_scale.to_bits(),
        }
    }

    /// Full-scale normalization used to map integer samples to `[-1, 1)`.
    pub fn full_scale(self) -> f32 {
        match self {
            IqFormat::Cs8 => 128.0,
            IqFormat::F32 => 1.0,
            IqFormat::Cs16 { full_scale_bits } => f32::from_bits(full_scale_bits),
        }
    }

    pub fn bytes_per_sample(self) -> usize {
        match self {
            IqFormat::Cs8 => 2,
            IqFormat::Cs16 { .. } => 4,
            IqFormat::F32 => 8,
        }
    }

    /// Stable shorthand name of this storage format.
    pub fn as_str(self) -> &'static str {
        match self {
            IqFormat::Cs8 => "i8",
            IqFormat::Cs16 { .. } => "i16",
            IqFormat::F32 => "f32",
        }
    }

    pub fn of(samples: &RawIqSamples) -> Self {
        match samples {
            RawIqSamples::CS8(_) => IqFormat::Cs8,
            RawIqSamples::CF32(_) => IqFormat::F32,
            RawIqSamples::CS16 { full_scale, .. } => IqFormat::cs16(*full_scale),
        }
    }

    pub fn bytes_of(samples: &RawIqSamples) -> &[u8] {
        match samples {
            RawIqSamples::CS8(samples) => bytemuck::cast_slice(samples),
            RawIqSamples::CF32(samples) => bytemuck::cast_slice(samples),
            RawIqSamples::CS16 { samples, .. } => bytemuck::cast_slice(samples),
        }
    }
}

/// FFT size of the shared processor front-end STFT for a clip sample rate and
/// target bin width.
pub fn processor_stft_fft_size(sample_rate: f64, target_bin_width_hz: f64) -> usize {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return 4;
    }
    let target_bin_width_hz = if target_bin_width_hz.is_finite() && target_bin_width_hz > 0.0 {
        target_bin_width_hz
    } else {
        DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ
    };
    let min_fft = (sample_rate / target_bin_width_hz).ceil();
    if !min_fft.is_finite() {
        return 1usize << (usize::BITS - 1);
    }
    (min_fft as usize).next_power_of_two().max(4)
}

/// Input quantum in samples for a clip's processor cadence: whole shared
/// processor front-end STFT chunks.
pub fn processor_quantum_samples(descriptor: &ClipDescriptor, target_bin_width_hz: f64) -> usize {
    processor_stft_fft_size(descriptor.sample_rate, target_bin_width_hz).max(1)
}

/// Input quantum in samples for a clip's spectrogram cadence: whole
/// spectrogram FFT chunks.
pub fn spectrogram_quantum_samples(descriptor: &ClipDescriptor) -> usize {
    descriptor.fft_size.max(1)
}

/// Error-diffusing cadence for one clip stream.
///
/// `desired_quanta` asks for a whole number of `quantum_samples` blocks; the
/// batch itself is `desired_quanta * quantum_samples` samples. Over successive
/// batches the fractional target error is carried in `credit_samples`, so the
/// average batch duration tracks the preference even when the target is not a
/// whole multiple of a quantum.
#[derive(Clone, Debug)]
pub struct BatchCadence {
    target_ms: f64,
    sample_rate: f64,
    quantum_samples: usize,
    target_samples: f64,
    credit_samples: f64,
    max_quanta: usize,
}

impl BatchCadence {
    pub fn new(target_ms: f64, sample_rate: f64, quantum_samples: usize) -> Self {
        let quantum_samples = quantum_samples.max(1);
        let target_ms = normalize_processing_batch_target_ms(target_ms);
        let target_samples = cadence_target_samples(target_ms, sample_rate);
        BatchCadence {
            target_ms,
            sample_rate,
            quantum_samples,
            target_samples,
            credit_samples: target_samples,
            max_quanta: cadence_max_quanta(target_samples, quantum_samples),
        }
    }

    pub fn target_ms(&self) -> f64 {
        self.target_ms
    }

    pub fn quantum_samples(&self) -> usize {
        self.quantum_samples
    }

    /// Largest number of whole quanta one batch can contain.
    pub fn max_quanta(&self) -> usize {
        self.max_quanta
    }

    /// Maximum batch size in samples for the current target.
    pub fn max_batch_samples(&self) -> u64 {
        self.max_quanta as u64 * self.quantum_samples as u64
    }

    /// Whether the batch size must remain a single quantum because the target
    /// is shorter than one FFT quantum.
    fn saturated(&self) -> bool {
        self.target_samples < self.quantum_samples as f64
    }

    /// Whole quanta requested by the next batch.
    pub fn desired_quanta(&self) -> usize {
        if self.saturated() {
            return 1;
        }
        let quanta = (self.credit_samples / self.quantum_samples as f64).floor() as usize;
        quanta.clamp(1, self.max_quanta)
    }

    /// Samples required before the next regular batch can be emitted.
    pub fn required_samples(&self) -> u64 {
        self.desired_quanta() as u64 * self.quantum_samples as u64
    }

    /// Advance the cadence after emitting one regular batch.
    pub fn commit_batch(&mut self) {
        if self.saturated() {
            self.credit_samples = self.target_samples;
            return;
        }
        let emitted = self.required_samples() as f64;
        self.credit_samples = self.credit_samples - emitted + self.target_samples;
        // Guard against floating-point drift over long streams.
        if self.credit_samples < self.target_samples {
            self.credit_samples = self.target_samples;
        }
    }

    /// Update the configured target. Returns true when the target changed and
    /// callers should re-check their GPU buffer capacities.
    pub fn set_target_ms(&mut self, target_ms: f64) -> bool {
        let target_ms = normalize_processing_batch_target_ms(target_ms);
        if target_ms == self.target_ms {
            return false;
        }
        self.target_ms = target_ms;
        self.target_samples = cadence_target_samples(target_ms, self.sample_rate);
        self.credit_samples = self.target_samples;
        self.max_quanta = cadence_max_quanta(self.target_samples, self.quantum_samples);
        true
    }
}

fn cadence_target_samples(target_ms: f64, sample_rate: f64) -> f64 {
    (target_ms / 1_000.0 * sample_rate).max(0.0)
}

fn cadence_max_quanta(target_samples: f64, quantum_samples: usize) -> usize {
    if target_samples <= 0.0 {
        1
    } else {
        ((target_samples / quantum_samples as f64).ceil() as usize).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processor_fft_size_is_a_power_of_two_at_least_four() {
        let default_bin = DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ;
        assert_eq!(processor_stft_fft_size(2_400_000.0, default_bin), 1024);
        assert_eq!(processor_stft_fft_size(20_000_000.0, default_bin), 8192);
        assert_eq!(processor_stft_fft_size(48_000.0, default_bin), 32);
        assert_eq!(processor_stft_fft_size(0.0, default_bin), 4);
        assert_eq!(processor_stft_fft_size(f64::NAN, default_bin), 4);
        assert_eq!(processor_stft_fft_size(20_000_000.0, 5_000.0), 4096);
        assert_eq!(processor_stft_fft_size(20_000_000.0, 1_250.0), 16384);
        for rate in [
            1.0,
            2_000.0,
            48_000.0,
            2_400_000.0,
            20_000_000.0,
            100_000_000.0,
        ] {
            let fft = processor_stft_fft_size(rate, default_bin);
            assert!(fft.is_power_of_two());
            assert!(fft >= 4);
        }
    }

    #[test]
    fn processor_and_spectrogram_quanta_are_independent() {
        let mut descriptor = ClipDescriptor {
            name: "Clip".into(),
            direction: crate::document::ClipDirection::Receive,
            frequency: 100e6,
            sample_rate: 2_400_000.0,
            reference_time: 0.0,
            chunk_size: 12_000,
            fft_size: 8192,
            averaging_count: 8,
        };
        let default_bin = DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ;
        assert_eq!(processor_quantum_samples(&descriptor, default_bin), 1024);
        assert_eq!(spectrogram_quantum_samples(&descriptor), 8192);
        descriptor.fft_size = 128;
        assert_eq!(processor_quantum_samples(&descriptor, default_bin), 1024);
        assert_eq!(spectrogram_quantum_samples(&descriptor), 128);

        let fm_descriptor = ClipDescriptor {
            sample_rate: 20_000_000.0,
            fft_size: 65_536,
            ..descriptor
        };
        assert_eq!(processor_quantum_samples(&fm_descriptor, default_bin), 8192);
        assert_eq!(spectrogram_quantum_samples(&fm_descriptor), 65_536);
        assert_eq!(processor_quantum_samples(&fm_descriptor, 5_000.0), 4096);
    }

    #[test]
    fn cadence_diffuses_remainder_to_hold_the_average_target() {
        // 300k samples target with a 65536-sample quantum: 4.577 quanta.
        let mut cadence = BatchCadence::new(15.0, 20_000_000.0, 65_536);
        assert_eq!(cadence.max_quanta(), 5);
        let mut total = 0u64;
        let mut sizes = Vec::new();
        for _ in 0..100 {
            let size = cadence.required_samples();
            assert_eq!(size % 65_536, 0, "batches are whole FFT quanta");
            assert!(size <= cadence.max_batch_samples());
            sizes.push(size / 65_536);
            total += size;
            cadence.commit_batch();
        }
        assert!(sizes.contains(&4));
        assert!(sizes.contains(&5));
        assert!(sizes.iter().all(|&quanta| quanta == 4 || quanta == 5));
        let average_ms = total as f64 / 100.0 / 20_000_000.0 * 1_000.0;
        assert!(
            (average_ms - 15.0).abs() < 0.05,
            "average was {average_ms} ms"
        );
    }

    #[test]
    fn cadence_never_exceeds_the_target_quantum_capacity() {
        for target in [5.0, 15.0, 30.0, 200.0] {
            for quantum in [4usize, 32, 1024, 8192, 65536, 131072] {
                for rate in [48_000.0, 2_400_000.0, 20_000_000.0, 100_000_000.0] {
                    let mut cadence = BatchCadence::new(target, rate, quantum);
                    let max = cadence.max_batch_samples();
                    for _ in 0..20 {
                        let required = cadence.required_samples();
                        assert_eq!(required % quantum as u64, 0);
                        assert!(required <= max);
                        cadence.commit_batch();
                    }
                }
            }
        }
    }

    #[test]
    fn cadence_keeps_one_quantum_when_target_is_shorter() {
        let mut cadence = BatchCadence::new(5.0, 48_000.0, 65_536);
        assert_eq!(cadence.required_samples(), 65_536);
        let first = cadence.required_samples();
        cadence.commit_batch();
        assert_eq!(cadence.required_samples(), first);
    }

    #[test]
    fn changing_target_resets_credit_and_reports_the_change() {
        let mut cadence = BatchCadence::new(15.0, 2_400_000.0, 8192);
        assert!(!cadence.set_target_ms(15.0));
        assert!(cadence.set_target_ms(30.0));
        assert_eq!(cadence.target_ms(), 30.0);
        assert!(cadence.required_samples() <= cadence.max_batch_samples());
        // Required samples is now near 30 ms worth of 8192-sample quanta.
        let ms = cadence.required_samples() as f64 / 2_400_000.0 * 1_000.0;
        assert!(ms > 15.0 && ms <= 30.0);
    }
}
