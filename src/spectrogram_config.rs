//! Resolution of per-clip spectrogram settings from user-facing targets.
//!
//! A clip bakes the resolved `fft_size` and `averaging_count` when it is
//! created. Changing the targets later only affects clips created afterwards.

use std::fmt;

/// Default target bin width in Hz.
pub const DEFAULT_TARGET_BIN_WIDTH: f64 = 500.0;
/// Default target memory use in MB/s per MSPS.
pub const DEFAULT_TARGET_MEGABYTES_PER_SECOND_PER_MSPS: f64 = 1.0;

/// Rows per waterfall tile. The tile must fit in one storage buffer binding.
pub const SEGMENT_HEIGHT: u32 = 256;
/// Minimum FFT size exposed by the per-clip editor.
pub const MIN_FFT_SIZE: usize = 4;

/// Errors from validating explicit per-clip spectrogram settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpectrogramSettingError {
    FftSizeTooSmall(usize),
    FftSizeNotPowerOfTwo(usize),
    AveragingCountTooSmall(usize),
    BatchInvariant {
        averaging_count: usize,
    },
    SizeOverflow,
    DeviceLimit {
        resource: &'static str,
        required: u64,
        limit: u64,
    },
}

impl fmt::Display for SpectrogramSettingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpectrogramSettingError::FftSizeTooSmall(size) => {
                write!(
                    f,
                    "FFT size must be at least {MIN_FFT_SIZE} bins (got {size})"
                )
            }
            SpectrogramSettingError::FftSizeNotPowerOfTwo(size) => {
                write!(f, "FFT size must be a power of two (got {size})")
            }
            SpectrogramSettingError::AveragingCountTooSmall(count) => {
                write!(f, "Averaging count must be at least 1 (got {count})")
            }
            SpectrogramSettingError::BatchInvariant { averaging_count } => write!(
                f,
                "averaging count {averaging_count} does not produce whole display rows per batch"
            ),
            SpectrogramSettingError::SizeOverflow => {
                write!(
                    f,
                    "spectrogram settings are too large to size the GPU buffers"
                )
            }
            SpectrogramSettingError::DeviceLimit {
                resource,
                required,
                limit,
            } => write!(
                f,
                "{resource} needs {required} bytes, exceeding the device limit of {limit} bytes"
            ),
        }
    }
}

impl std::error::Error for SpectrogramSettingError {}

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
            target_megabytes_per_second_per_msps: DEFAULT_TARGET_MEGABYTES_PER_SECOND_PER_MSPS,
        }
    }
}

impl SpectrogramTargets {
    /// Resolve the default `(fft_size, averaging_count)` for a clip at
    /// `sample_rate`. Used by the editor's reset action and clip creation.
    pub fn resolve(&self, sample_rate: f64) -> (usize, usize) {
        (
            resolve_fft_size(sample_rate, self.target_bin_width),
            resolve_averaging_count(self.target_megabytes_per_second_per_msps),
        )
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

/// Batch shape used by `ClipGraphics` for an averaging count: the number of
/// FFT chunks per batch, the resulting spectra per batch, and the number of
/// averaged display rows per batch.
pub fn batch_grouping(averaging_count: usize) -> (usize, usize, usize) {
    let frames_per_row = averaging_count.max(1);
    // Make each batch emit a whole number of display rows. An even row uses
    // half as many chunks; an odd row uses a full row's worth of chunks.
    let batch_fft_chunks = if frames_per_row % 2 == 0 {
        frames_per_row / 2
    } else {
        frames_per_row
    }
    .max(1);
    let spectra_per_batch = 2 * batch_fft_chunks;
    let groups_per_batch = spectra_per_batch / frames_per_row;
    (batch_fft_chunks, spectra_per_batch, groups_per_batch)
}

/// Largest power-of-two FFT size (at least [`MIN_FFT_SIZE`]) whose waterfall
/// tile fits in `max_storage_buffer_binding_size`. Returns 0 if even the
/// minimum size cannot fit.
pub fn max_fft_size_for_device(max_storage_buffer_binding_size: u64) -> usize {
    let bytes_per_fft_bin = SEGMENT_HEIGHT as u64 * 4;
    let max_fft = max_storage_buffer_binding_size / bytes_per_fft_bin;
    if max_fft < MIN_FFT_SIZE as u64 {
        return 0;
    }
    let mut size = MIN_FFT_SIZE as u64;
    while size * 2 <= max_fft {
        size *= 2;
    }
    size as usize
}

/// Power-of-two FFT sizes offered by the per-clip editor, bounded by the
/// waterfall tile's device limit.
pub fn fft_size_options(max_storage_buffer_binding_size: u64) -> Vec<usize> {
    let max = max_fft_size_for_device(max_storage_buffer_binding_size);
    let mut options = Vec::new();
    let mut size = MIN_FFT_SIZE;
    while size <= max {
        options.push(size);
        size *= 2;
    }
    options
}

fn checked_bytes(factors: &[usize]) -> Result<u64, SpectrogramSettingError> {
    factors.iter().try_fold(1u64, |total, &factor| {
        total
            .checked_mul(factor as u64)
            .ok_or(SpectrogramSettingError::SizeOverflow)
    })
}

fn check_limit(
    resource: &'static str,
    required: u64,
    limit: u64,
) -> Result<(), SpectrogramSettingError> {
    if required > limit {
        Err(SpectrogramSettingError::DeviceLimit {
            resource,
            required,
            limit,
        })
    } else {
        Ok(())
    }
}

/// Validate explicit per-clip settings against the format rules and the GPU
/// buffers `ClipGraphics` will allocate. All-or-nothing callers validate every
/// selected clip before mutating any of them.
pub fn validate_spectrogram_settings(
    fft_size: usize,
    averaging_count: usize,
    max_storage_buffer_binding_size: u64,
) -> Result<(), SpectrogramSettingError> {
    if fft_size < MIN_FFT_SIZE {
        return Err(SpectrogramSettingError::FftSizeTooSmall(fft_size));
    }
    if !fft_size.is_power_of_two() {
        return Err(SpectrogramSettingError::FftSizeNotPowerOfTwo(fft_size));
    }
    if averaging_count < 1 {
        return Err(SpectrogramSettingError::AveragingCountTooSmall(
            averaging_count,
        ));
    }
    averaging_count
        .checked_mul(2)
        .ok_or(SpectrogramSettingError::SizeOverflow)?;

    let (batch_fft_chunks, spectra_per_batch, groups_per_batch) = batch_grouping(averaging_count);
    if spectra_per_batch % averaging_count != 0 {
        return Err(SpectrogramSettingError::BatchInvariant { averaging_count });
    }

    // Mirror the storage buffers created by ClipGraphics.
    let tile = checked_bytes(&[SEGMENT_HEIGHT as usize, fft_size, 4])?;
    check_limit("waterfall tile", tile, max_storage_buffer_binding_size)?;
    let input = checked_bytes(&[batch_fft_chunks, fft_size, 8])?;
    check_limit(
        "spectrogram input buffer",
        input,
        max_storage_buffer_binding_size,
    )?;
    let spectrum = checked_bytes(&[spectra_per_batch, fft_size, 4])?;
    check_limit("spectrum buffer", spectrum, max_storage_buffer_binding_size)?;
    let scratch = checked_bytes(&[spectra_per_batch, fft_size, 8])?;
    check_limit(
        "spectrum scratch buffer",
        scratch,
        max_storage_buffer_binding_size,
    )?;
    let averaged = checked_bytes(&[groups_per_batch, fft_size, 4])?;
    check_limit(
        "averaged row buffer",
        averaged,
        max_storage_buffer_binding_size,
    )?;
    let quantiles = checked_bytes(&[groups_per_batch, 2, 4])?;
    check_limit(
        "quantile buffer",
        quantiles,
        max_storage_buffer_binding_size,
    )?;
    Ok(())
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

    #[test]
    fn targets_resolve_both_values_at_a_sample_rate() {
        let targets = SpectrogramTargets::default();
        assert_eq!(targets.resolve(2.4e6), (8192, 8));
        assert_eq!(targets.resolve(48_000.0), (128, 8));
    }

    #[test]
    fn fft_size_must_be_a_power_of_two_at_least_four() {
        assert_eq!(
            validate_spectrogram_settings(2, 1, u64::MAX),
            Err(SpectrogramSettingError::FftSizeTooSmall(2))
        );
        assert_eq!(
            validate_spectrogram_settings(6, 1, u64::MAX),
            Err(SpectrogramSettingError::FftSizeNotPowerOfTwo(6))
        );
        assert_eq!(validate_spectrogram_settings(4, 1, u64::MAX), Ok(()));
        assert_eq!(validate_spectrogram_settings(8192, 8, u64::MAX), Ok(()));
    }

    #[test]
    fn averaging_count_must_be_at_least_one() {
        assert_eq!(
            validate_spectrogram_settings(8192, 0, u64::MAX),
            Err(SpectrogramSettingError::AveragingCountTooSmall(0))
        );
        assert_eq!(validate_spectrogram_settings(8192, 1, u64::MAX), Ok(()));
    }

    #[test]
    fn batches_always_emit_whole_display_rows() {
        for averaging_count in 1..=64 {
            let (_, spectra, groups) = batch_grouping(averaging_count);
            assert_eq!(spectra % averaging_count, 0, "count {averaging_count}");
            assert!(groups >= 1, "count {averaging_count}");
            assert_eq!(
                validate_spectrogram_settings(1024, averaging_count, u64::MAX),
                Ok(())
            );
        }
    }

    #[test]
    fn device_limits_are_validated_for_the_tile_and_derived_buffers() {
        // A 128-bin tile is 256 * 128 * 4 = 131072 bytes.
        assert!(validate_spectrogram_settings(128, 1, 131_072).is_ok());
        assert_eq!(
            validate_spectrogram_settings(128, 1, 131_071),
            Err(SpectrogramSettingError::DeviceLimit {
                resource: "waterfall tile",
                required: 131_072,
                limit: 131_071,
            })
        );
        // A very large averaging count overflows the derived buffers even
        // though the tile itself fits.
        assert!(matches!(
            validate_spectrogram_settings(128, 1_000_000, 131_072),
            Err(SpectrogramSettingError::DeviceLimit { .. })
        ));
    }

    #[test]
    fn fft_options_are_bounded_by_the_device_limit() {
        // 128 MB fits power-of-two tiles from 4 through 131072 bins.
        assert_eq!(fft_size_options(128 * 1024 * 1024).len(), 16);
        assert_eq!(fft_size_options(131_072), vec![4, 8, 16, 32, 64, 128]);
        assert_eq!(fft_size_options(131_071), vec![4, 8, 16, 32, 64]);
        assert!(fft_size_options(1024).is_empty());
    }
}
