//! Resolution of per-clip spectrogram settings from user-facing targets.
//!
//! A clip bakes the resolved `fft_size` and `averaging_count` when it is
//! created. Changing the targets later only affects clips created afterwards.

/// Default target bin width in Hz.
pub const DEFAULT_TARGET_BIN_WIDTH: f64 = 500.0;
/// Default target memory use in MB/s per MSPS.
pub const DEFAULT_TARGET_MEGABYTES_PER_SECOND_PER_MSPS: f64 = 1.0;

/// User-facing spectrogram targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrogramTargets {
    /// Target frequency resolution: `sample_rate / fft_size <= target_bin_width`.
    pub target_bin_width: f64,
    /// Target display-row storage: MB/s per MSPS.
    pub target_megabytes_per_second_per_msps: f64,
}

impl Default for SpectrogramTargets {
    fn default() -> Self {
        SpectrogramTargets {
            target_bin_width: DEFAULT_TARGET_BIN_WIDTH,
            target_megabytes_per_second_per_msps:
                DEFAULT_TARGET_MEGABYTES_PER_SECOND_PER_MSPS,
        }
    }
}

/// Smallest power of two such that `sample_rate / fft_size <= target_bin_width`,
/// clamped to at least 4.
pub fn resolve_fft_size(sample_rate: f64, target_bin_width: f64) -> usize {
    let min_fft_size = if sample_rate > 0.0 && target_bin_width > 0.0 {
        (sample_rate / target_bin_width).ceil() as usize
    } else {
        4
    };
    min_fft_size.next_power_of_two().max(4)
}

/// Number of STFT spectra averaged into one display row.
///
/// A clip emits `sample_rate / (fft_size / 2) / averaging_count` rows per
/// second, each `fft_size * 4` bytes, so steady-state row storage is about
/// `8 * sample_rate / averaging_count` bytes per second, independent of FFT
/// size. Solving for the memory target gives
/// `averaging_count ≈ 8 / target_MB_per_s_per_MSPS`, rounded to an integer at
/// least 1.
pub fn resolve_averaging_count(target_megabytes_per_second_per_msps: f64) -> usize {
    if !(target_megabytes_per_second_per_msps > 0.0) {
        return 1;
    }
    (8.0 / target_megabytes_per_second_per_msps)
        .round()
        .max(1.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_targets_are_500_hz_and_1_mb_per_msps() {
        let targets = SpectrogramTargets::default();
        assert_eq!(targets.target_bin_width, 500.0);
        assert_eq!(targets.target_megabytes_per_second_per_msps, 1.0);
    }

    #[test]
    fn fft_size_is_the_smallest_power_of_two_at_the_target_bin_width() {
        assert_eq!(resolve_fft_size(2.4e6, 500.0), 8192);
        assert_eq!(resolve_fft_size(20e6, 500.0), 65536);
        assert_eq!(resolve_fft_size(48_000.0, 500.0), 128);
        assert_eq!(resolve_fft_size(2.4e6, 15e3), 256);
        assert_eq!(resolve_fft_size(2.4e6, 15.0), 262_144);
    }

    #[test]
    fn fft_size_is_at_least_4() {
        assert_eq!(resolve_fft_size(1_000.0, 500.0), 4);
        assert_eq!(resolve_fft_size(0.0, 500.0), 4);
        assert_eq!(resolve_fft_size(2.4e6, 0.0), 4);
    }

    #[test]
    fn averaging_count_follows_the_memory_formula() {
        assert_eq!(resolve_averaging_count(1.0), 8);
        assert_eq!(resolve_averaging_count(2.0), 4);
        assert_eq!(resolve_averaging_count(4.0), 2);
        assert_eq!(resolve_averaging_count(8.0), 1);
        assert_eq!(resolve_averaging_count(16.0), 1);
    }

    #[test]
    fn averaging_count_rounds_and_is_at_least_one() {
        assert_eq!(resolve_averaging_count(3.0), 3);
        assert_eq!(resolve_averaging_count(6.0), 1);
        assert_eq!(resolve_averaging_count(0.0), 1);
        assert_eq!(resolve_averaging_count(-1.0), 1);
    }
}
