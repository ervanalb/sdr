//! Resolution of per-clip spectrogram settings from user-facing targets.
//!
//! A clip bakes the resolved `fft_size` and `averaging_count` when it is
//! created. Changing the targets later only affects clips created afterwards.

use std::fmt;

/// Default target bin width in Hz.
pub const DEFAULT_TARGET_BIN_WIDTH: f64 = 1500.0;
/// Default averaging count (frames per display row).
pub const DEFAULT_AVERAGING_COUNT: usize = 8;

/// Rows per waterfall tile. The tile must fit in one storage buffer binding.
pub const SEGMENT_HEIGHT: u32 = 256;
/// Minimum FFT size exposed by the per-clip editor.
pub const MIN_FFT_SIZE: usize = 4;

/// Bytes per stored spectrogram power value in a waterfall tile.
///
/// Today tiles store `f32` power. Tickets 0006/0008 plan a 16-bit packed
/// log-power encoding; when that lands they change this constant (and add the
/// pyramid/point buffers to [`clip_memory`]) so reported memory follows the
/// active encoding instead of drifting.
pub const TILE_POWER_BYTES: u64 = 4;
/// Bytes per single-precision float in the working buffers.
pub const F32_BYTES: u64 = 4;
/// Bytes per complex single-precision value in the input and scratch buffers.
pub const COMPLEX_F32_BYTES: u64 = 8;
/// Min and max values written per averaged row by the quantile reduction.
pub const QUANTILE_VALUES_PER_GROUP: u64 = 2;
/// Bytes in the GPU-resident adaptive level buffer: `f32` state and rendered
/// min/max values. See [`crate::stages::spectrogram_levels`].
pub const LEVEL_BUFFER_BYTES: u64 = crate::stages::spectrogram_levels::LEVEL_BUFFER_BYTES;

/// Lowest dB value in the adaptive display-level histogram.
pub const ADAPTIVE_DB_FLOOR: f32 = -140.0;
/// Highest dB value in the adaptive display-level histogram.
pub const ADAPTIVE_DB_CEILING: f32 = 0.0;
/// Low quantile reported by the adaptive display-level estimate.
pub const ADAPTIVE_LOW_QUANTILE: f32 = 0.1;
/// High quantile reported by the adaptive display-level estimate.
pub const ADAPTIVE_HIGH_QUANTILE: f32 = 0.999;
/// Histogram bins in the adaptive dB quantile estimate; matches the
/// `RowQuantiles` workgroup histogram width.
pub const ADAPTIVE_QUANTILE_BINS: usize = 64;
/// Time constant in seconds used to derive the display-level smoothing
/// coefficient from a row period.
pub const ADAPTIVE_LEVEL_SMOOTHING_TIME_CONSTANT_SECONDS: f64 = 1.0;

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
    /// Number of STFT frames averaged into each display row.
    pub averaging_count: usize,
}

impl Default for SpectrogramTargets {
    fn default() -> Self {
        SpectrogramTargets {
            target_bin_width: DEFAULT_TARGET_BIN_WIDTH,
            averaging_count: DEFAULT_AVERAGING_COUNT,
        }
    }
}

impl SpectrogramTargets {
    /// Resolve the default `(fft_size, averaging_count)` for a clip at
    /// `sample_rate`. Used by the editor's reset action and clip creation.
    pub fn resolve(&self, sample_rate: f64) -> (usize, usize) {
        (
            resolve_fft_size(sample_rate, self.target_bin_width),
            self.averaging_count.max(1),
        )
    }
}

/// Smallest power of two such that `sample_rate / fft_size <= target_bin_width`,
/// clamped to at least 4.
///
/// Non-finite, zero, or negative inputs resolve to [`MIN_FFT_SIZE`]. Ratios
/// above the largest representable power of two saturate to that power of two,
/// so an extreme target cannot overflow `next_power_of_two`.
pub fn resolve_fft_size(sample_rate: f64, target_bin_width: f64) -> usize {
    if !sample_rate.is_finite()
        || !target_bin_width.is_finite()
        || sample_rate <= 0.0
        || target_bin_width <= 0.0
    {
        return MIN_FFT_SIZE;
    }
    let largest_power_of_two = 1usize << (usize::BITS - 1);
    let min_fft_size = (sample_rate / target_bin_width).ceil();
    if !min_fft_size.is_finite() || min_fft_size > largest_power_of_two as f64 {
        return largest_power_of_two;
    }
    (min_fft_size as usize)
        .next_power_of_two()
        .max(MIN_FFT_SIZE)
}

/// Retained-row data rate for an averaging count, in MB/s per MSPS.
///
/// A clip emits `sample_rate / (fft_size / 2) / averaging_count` rows per
/// second, each `fft_size * 4` bytes, so steady-state row storage is about
/// `8 * sample_rate / averaging_count` bytes per second, independent of FFT
/// size.
pub fn retained_row_mb_per_s_per_msps(averaging_count: usize) -> f64 {
    8.0 / averaging_count.max(1) as f64
}

/// Number of STFT spectra averaged into one display row resolved from a
/// retained-row target in MB/s per MSPS. Used to migrate legacy preferences.
pub fn resolve_averaging_count(target_megabytes_per_second_per_msps: f64) -> usize {
    if !target_megabytes_per_second_per_msps.is_finite()
        || target_megabytes_per_second_per_msps <= 0.0
    {
        return 1;
    }
    let count = 8.0 / target_megabytes_per_second_per_msps;
    if !count.is_finite() || count >= usize::MAX as f64 {
        return usize::MAX;
    }
    count.round().max(1.0) as usize
}

/// Row-aligned batch shape for an averaging count: the number of FFT chunks
/// per batch, the resulting spectra per batch, and the number of averaged
/// display rows per batch. Offline PNG export and the conservative settings
/// buffer check use this shape; the live pipeline sizes batches from the
/// global processing cadence instead.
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
    let spectra_per_batch = batch_fft_chunks.saturating_mul(2);
    let groups_per_batch = spectra_per_batch / frames_per_row;
    (batch_fft_chunks, spectra_per_batch, groups_per_batch)
}

/// Largest power-of-two FFT size (at least [`MIN_FFT_SIZE`]) whose waterfall
/// tile fits in `max_storage_buffer_binding_size`. Returns 0 if even the
/// minimum size cannot fit.
pub fn max_fft_size_for_device(max_storage_buffer_binding_size: u64) -> usize {
    let bytes_per_fft_bin = SEGMENT_HEIGHT as u64 * TILE_POWER_BYTES;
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

/// GPU memory retained for one clip's spectrogram, split by accounting
/// category.
///
/// Basis: the allocated waterfall tile buffers plus the state buffers
/// internal to the `Spectrogram` stage (window, twiddle table, and overlap
/// state) while the stage exists. Batch working buffers are transient and are
/// omitted.
///
/// Excluded: pipelines, bind groups, shader modules, textures, transient batch
/// working buffers, the CPU-side sample queue and readback vector, the
/// waterfall renderer, and every other GPU resource in the application. The
/// value is therefore a lower bound on total process GPU memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClipMemory {
    /// Allocated waterfall tile buffers, including unused rows in the current
    /// partial tile and any allocated-but-expired padding.
    pub tile_bytes: u64,
    /// Buffers owned by the `Spectrogram` stage while it exists.
    pub processor_internal_bytes: u64,
}

impl ClipMemory {
    /// Sum of every counted category.
    pub fn total_bytes(self) -> u64 {
        self.tile_bytes
            .saturating_add(self.processor_internal_bytes)
    }

    /// Accumulate another clip or selection into this one.
    pub fn saturating_add(self, other: ClipMemory) -> ClipMemory {
        ClipMemory {
            tile_bytes: self.tile_bytes.saturating_add(other.tile_bytes),
            processor_internal_bytes: self
                .processor_internal_bytes
                .saturating_add(other.processor_internal_bytes),
        }
    }
}

/// Bytes in one fully allocated waterfall tile of `fft_size` bins.
pub fn tile_bytes(fft_size: usize) -> u64 {
    (SEGMENT_HEIGHT as u64)
        .saturating_mul(fft_size as u64)
        .saturating_mul(TILE_POWER_BYTES)
}

/// Assemble a [`ClipMemory`] from a clip's FFT size, the number of currently
/// allocated tile buffers, and the processor's own reported buffer bytes.
pub fn clip_memory(
    fft_size: usize,
    allocated_segments: u64,
    processor_internal_bytes: u64,
) -> ClipMemory {
    ClipMemory {
        tile_bytes: allocated_segments.saturating_mul(tile_bytes(fft_size)),
        processor_internal_bytes,
    }
}

/// Steady-state retained-row bytes added per second.
///
/// A clip emits `sample_rate / (fft_size / 2) / averaging_count` rows per
/// second, each `fft_size * TILE_POWER_BYTES` bytes, so the FFT size cancels:
/// `2 * sample_rate * TILE_POWER_BYTES / averaging_count` bytes per second.
/// This rate covers tile storage only; working and processor buffers are a
/// fixed per-clip cost.
pub fn steady_bytes_per_second(sample_rate: f64, averaging_count: usize) -> u64 {
    let averaging_count = averaging_count.max(1) as f64;
    let bytes = 2.0 * sample_rate * TILE_POWER_BYTES as f64 / averaging_count;
    if bytes.is_finite() && bytes > 0.0 {
        bytes.round() as u64
    } else {
        0
    }
}

/// Difference between a candidate and the current spectrogram settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpectrogramMemoryDelta {
    /// Change in allocated waterfall tile bytes, estimated from the current
    /// allocated segment count and retained row count. Retained display rows
    /// scale by `current_fft * current_averaging / (candidate_fft *
    /// candidate_averaging)`, so retained tile bytes are largely independent
    /// of FFT size at a fixed averaging count.
    pub tile_bytes: i64,
    /// Change in retained-row bytes per second.
    pub steady_bytes_per_second: i64,
}

impl SpectrogramMemoryDelta {
    /// Whether the candidate allocation equals the current one.
    pub fn is_zero(self) -> bool {
        self.tile_bytes == 0 && self.steady_bytes_per_second == 0
    }
}

fn to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Estimated segment count after a rebuild: the same retained time span
/// produces `current_fft * current_averaging / (candidate_fft *
/// candidate_averaging)` as many display rows, and each tile holds
/// [`SEGMENT_HEIGHT`] rows.
fn estimated_segments(
    retained_rows: u64,
    current_fft_size: usize,
    current_averaging_count: usize,
    candidate_fft_size: usize,
    candidate_averaging_count: usize,
) -> u64 {
    if retained_rows == 0 || candidate_fft_size == 0 || candidate_averaging_count == 0 {
        return 0;
    }
    let current = current_fft_size.max(1) as u128 * current_averaging_count.max(1) as u128;
    let candidate = candidate_fft_size as u128 * candidate_averaging_count as u128;
    let numerator = retained_rows as u128 * current;
    let denominator = candidate * SEGMENT_HEIGHT as u128;
    let segments = numerator.div_ceil(denominator);
    u64::try_from(segments).unwrap_or(u64::MAX)
}

/// Change in allocated tile and row-rate memory for a candidate
/// `(fft_size, averaging_count)` at `sample_rate`, given the current allocated
/// segment count and retained display row count. Negative means the change
/// frees memory.
///
/// Tile bytes are an estimate: a rebuild recreates tiles from the retained
/// chunks, so the post-change count can differ by one boundary tile.
pub fn memory_delta(
    current_fft_size: usize,
    current_averaging_count: usize,
    candidate_fft_size: usize,
    candidate_averaging_count: usize,
    sample_rate: f64,
    allocated_segments: u64,
    retained_rows: u64,
) -> SpectrogramMemoryDelta {
    let current_tiles = to_i64(allocated_segments.saturating_mul(tile_bytes(current_fft_size)));
    let candidate_tiles = to_i64(
        estimated_segments(
            retained_rows,
            current_fft_size,
            current_averaging_count,
            candidate_fft_size,
            candidate_averaging_count,
        )
        .saturating_mul(tile_bytes(candidate_fft_size)),
    );
    let current_rate = to_i64(steady_bytes_per_second(
        sample_rate,
        current_averaging_count,
    ));
    let candidate_rate = to_i64(steady_bytes_per_second(
        sample_rate,
        candidate_averaging_count,
    ));
    SpectrogramMemoryDelta {
        tile_bytes: candidate_tiles.saturating_sub(current_tiles),
        steady_bytes_per_second: candidate_rate.saturating_sub(current_rate),
    }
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

/// Curated averaging counts offered by the per-clip editor. Sparse enough to
/// compare memory choices without a menu of thousands of integers.
pub const AVERAGING_COUNT_OPTIONS: &[usize] = &[
    1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
];

/// Averaging-count options including every supplied current value, so an
/// existing or reset setting always remains selectable. Sorted ascending and
/// deduplicated.
pub fn averaging_count_options(current_values: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut options = AVERAGING_COUNT_OPTIONS.to_vec();
    options.extend(current_values.into_iter().filter(|&value| value >= 1));
    options.sort_unstable();
    options.dedup();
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

/// Conservatively validate explicit per-clip settings against the format
/// rules and the GPU storage-buffer limits of a row-aligned spectrogram
/// batch. All-or-nothing callers validate every selected clip before mutating
/// any of them.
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

    // Bound the row-aligned spectrogram storage buffers.
    let tile = checked_bytes(&[SEGMENT_HEIGHT as usize, fft_size, TILE_POWER_BYTES as usize])?;
    check_limit("waterfall tile", tile, max_storage_buffer_binding_size)?;
    let input = checked_bytes(&[batch_fft_chunks, fft_size, COMPLEX_F32_BYTES as usize])?;
    check_limit(
        "spectrogram input buffer",
        input,
        max_storage_buffer_binding_size,
    )?;
    let spectrum = checked_bytes(&[spectra_per_batch, fft_size, F32_BYTES as usize])?;
    check_limit("spectrum buffer", spectrum, max_storage_buffer_binding_size)?;
    let scratch = checked_bytes(&[spectra_per_batch, fft_size, COMPLEX_F32_BYTES as usize])?;
    check_limit(
        "spectrum scratch buffer",
        scratch,
        max_storage_buffer_binding_size,
    )?;
    let averaged = checked_bytes(&[groups_per_batch, fft_size, F32_BYTES as usize])?;
    check_limit(
        "averaged row buffer",
        averaged,
        max_storage_buffer_binding_size,
    )?;
    let quantiles = checked_bytes(&[
        groups_per_batch,
        QUANTILE_VALUES_PER_GROUP as usize,
        F32_BYTES as usize,
    ])?;
    check_limit(
        "quantile buffer",
        quantiles,
        max_storage_buffer_binding_size,
    )?;
    Ok(())
}

/// Largest averaging count at or below `desired` whose working buffers fit
/// `max_storage_buffer_binding_size` for `fft_size`.
///
/// A count of 1 allocates the smallest working buffers. Even counts `2k`
/// allocate monotonically more as `k` grows, so their feasible values form a
/// prefix that can be binary-searched. An odd count needs a full row of FFT
/// chunks per batch, so when the resolved value is odd and does not fit, the
/// next even value below it is the largest candidate.
fn clamp_averaging_count(
    fft_size: usize,
    desired: usize,
    max_storage_buffer_binding_size: u64,
) -> Result<usize, SpectrogramSettingError> {
    let desired = desired.max(1);
    if validate_spectrogram_settings(fft_size, desired, max_storage_buffer_binding_size).is_ok() {
        return Ok(desired);
    }

    let max_even = desired & !1;
    let mut best_even = 0usize;
    if max_even >= 2 {
        let (mut low, mut high) = (1usize, max_even / 2);
        while low <= high {
            let mid = low + (high - low) / 2;
            // `mid` is at most `max_even / 2`, so the doubled count fits.
            let candidate = mid * 2;
            if validate_spectrogram_settings(fft_size, candidate, max_storage_buffer_binding_size)
                .is_ok()
            {
                best_even = candidate;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
    }
    if best_even >= 2 {
        return Ok(best_even);
    }

    validate_spectrogram_settings(fft_size, 1, max_storage_buffer_binding_size)?;
    Ok(1)
}

/// Resolve `targets` at `sample_rate` and clamp the result to settings the
/// device can allocate.
///
/// Resolution alone can produce an FFT whose waterfall tile exceeds the
/// device's storage-buffer binding limit, or an averaging count whose derived
/// working buffers do. This clamps the FFT to [`max_fft_size_for_device`] and
/// the averaging count to the largest value whose buffers fit, so the returned
/// pair always passes [`validate_spectrogram_settings`]. If even the minimum
/// FFT tile cannot fit, returns [`SpectrogramSettingError::DeviceLimit`] rather
/// than allowing a later assert or wgpu validation failure.
pub fn resolve_for_device(
    targets: &SpectrogramTargets,
    sample_rate: f64,
    max_storage_buffer_binding_size: u64,
) -> Result<(usize, usize), SpectrogramSettingError> {
    let (resolved_fft_size, resolved_averaging_count) = targets.resolve(sample_rate);
    let max_fft_size = max_fft_size_for_device(max_storage_buffer_binding_size);
    if max_fft_size == 0 {
        return Err(SpectrogramSettingError::DeviceLimit {
            resource: "waterfall tile",
            required: tile_bytes(MIN_FFT_SIZE),
            limit: max_storage_buffer_binding_size,
        });
    }

    let fft_size = resolved_fft_size.min(max_fft_size);
    let averaging_count = clamp_averaging_count(
        fft_size,
        resolved_averaging_count,
        max_storage_buffer_binding_size,
    )?;
    if fft_size != resolved_fft_size || averaging_count != resolved_averaging_count {
        log::warn!(
            "spectrogram targets at {sample_rate} Hz resolve to FFT size \
             {resolved_fft_size} and averaging count {resolved_averaging_count}, \
             exceeding the device's {max_storage_buffer_binding_size}-byte storage \
             buffer binding limit; using FFT size {fft_size} and averaging count \
             {averaging_count}"
        );
    }
    Ok((fft_size, averaging_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_targets_are_1500_hz_and_8_frames() {
        let targets = SpectrogramTargets::default();
        assert_eq!(targets.target_bin_width, 1500.0);
        assert_eq!(targets.averaging_count, 8);
        assert_eq!(retained_row_mb_per_s_per_msps(8), 1.0);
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
        assert_eq!(targets.resolve(2.4e6), (2048, 8));
        assert_eq!(targets.resolve(48_000.0), (32, 8));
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

    #[test]
    fn tile_and_row_storage_match_the_documented_formula() {
        assert_eq!(
            tile_bytes(8192),
            SEGMENT_HEIGHT as u64 * 8192 * TILE_POWER_BYTES
        );
        // Steady row storage is 8 * sample_rate / averaging bytes/s for f32
        // tiles, independent of FFT size.
        assert_eq!(steady_bytes_per_second(2.4e6, 8), 2_400_000);
        assert_eq!(steady_bytes_per_second(2.4e6, 16), 1_200_000);
        assert_eq!(steady_bytes_per_second(2.4e6, 1), 19_200_000);
        assert_eq!(steady_bytes_per_second(48_000.0, 8), 48_000);
        assert_eq!(steady_bytes_per_second(0.0, 8), 0);
    }

    #[test]
    fn clip_memory_counts_full_tiles() {
        // The tile is allocated at full SEGMENT_HEIGHT regardless of valid
        // rows, so an empty clip has no tile bytes while a partial tile counts
        // as full.
        assert_eq!(clip_memory(8192, 0, 0).tile_bytes, 0);
        assert_eq!(
            clip_memory(8192, 1, 0).tile_bytes,
            SEGMENT_HEIGHT as u64 * 8192 * TILE_POWER_BYTES
        );
    }

    fn retained_rows_for_segments(segments: u64) -> u64 {
        if segments == 0 {
            0
        } else {
            segments * (SEGMENT_HEIGHT as u64 - 1) + 1
        }
    }

    #[test]
    fn memory_delta_tracks_fft_and_averaging_changes() {
        // Doubling the FFT size halves the row count and doubles each row, so
        // retained tile bytes stay the same at a fixed averaging count.
        let fft_delta = memory_delta(8192, 8, 16384, 8, 2.4e6, 2, retained_rows_for_segments(2));
        assert_eq!(fft_delta.tile_bytes, 0);
        assert_eq!(fft_delta.steady_bytes_per_second, 0);

        // Doubling the averaging count halves both the retained tiles and the
        // row rate.
        let averaging_delta =
            memory_delta(8192, 8, 8192, 16, 2.4e6, 4, retained_rows_for_segments(4));
        assert_eq!(averaging_delta.tile_bytes, -(2 * tile_bytes(8192) as i64));
        assert_eq!(averaging_delta.steady_bytes_per_second, -1_200_000);
        assert!(!averaging_delta.is_zero());

        // Reverting a change gives the negated delta.
        let revert = memory_delta(16384, 8, 8192, 8, 2.4e6, 2, retained_rows_for_segments(2));
        assert_eq!(revert.tile_bytes, -fft_delta.tile_bytes);
        assert_eq!(revert.steady_bytes_per_second, 0);
        assert!(memory_delta(8192, 8, 8192, 8, 2.4e6, 4, retained_rows_for_segments(4)).is_zero());
        assert_eq!(memory_delta(8192, 8, 8192, 16, 2.4e6, 0, 0).tile_bytes, 0);
    }

    #[test]
    fn memory_delta_is_reversible_across_large_fft_changes() {
        // Two large tiles partially fill the retained span at FFT 65536;
        // switching down to 1024 packs the same span into 100 tiles.
        let down = memory_delta(65536, 8, 1024, 8, 2.4e6, 2, 400);
        assert_eq!(
            down.tile_bytes,
            100 * tile_bytes(1024) as i64 - 2 * tile_bytes(65536) as i64
        );
        let up = memory_delta(
            1024,
            8,
            65536,
            8,
            2.4e6,
            100,
            retained_rows_for_segments(100),
        );
        assert_eq!(up.tile_bytes, -down.tile_bytes);
    }

    #[test]
    fn expired_segments_reduce_reported_tile_memory() {
        let full = clip_memory(8192, 4, 512);
        let expired = clip_memory(8192, 2, 512);
        assert_eq!(
            full.tile_bytes - expired.tile_bytes,
            2 * SEGMENT_HEIGHT as u64 * 8192 * TILE_POWER_BYTES
        );
        assert_eq!(full.processor_internal_bytes, 512);
        assert_eq!(
            full.total_bytes(),
            full.tile_bytes + full.processor_internal_bytes
        );
    }

    #[test]
    fn extreme_resolution_inputs_saturate_without_panicking() {
        let largest_power_of_two = 1usize << (usize::BITS - 1);
        assert_eq!(resolve_fft_size(2.4e6, 1e-300), largest_power_of_two);
        assert_eq!(
            resolve_fft_size(2.4e6, f64::MIN_POSITIVE),
            largest_power_of_two
        );
        assert_eq!(resolve_fft_size(f64::MAX, 500.0), largest_power_of_two);
        assert_eq!(resolve_fft_size(2.4e6, f64::MAX), 4);
        assert_eq!(resolve_fft_size(f64::NAN, 500.0), 4);
        assert_eq!(resolve_fft_size(0.0, 500.0), 4);

        assert_eq!(resolve_averaging_count(1e-300), usize::MAX);
        assert_eq!(resolve_averaging_count(f64::MIN_POSITIVE), usize::MAX);
        assert_eq!(resolve_averaging_count(f64::MAX), 1);
        assert_eq!(resolve_averaging_count(f64::NAN), 1);
        assert_eq!(resolve_averaging_count(0.0), 1);

        // A saturated count must not overflow the batch shape or validation.
        let _ = batch_grouping(usize::MAX);
        assert_eq!(
            validate_spectrogram_settings(largest_power_of_two, usize::MAX, u64::MAX),
            Err(SpectrogramSettingError::SizeOverflow)
        );
    }

    #[test]
    fn device_resolution_clamps_an_oversized_fft_target() {
        // 100 Hz at 20 MSPS resolves to a 262144-bin FFT, whose 256-row tile
        // is 268435456 bytes, above a typical 128 MiB binding limit.
        let targets = SpectrogramTargets {
            target_bin_width: 100.0,
            averaging_count: 8,
        };
        let limit = 128 * 1024 * 1024;
        assert_eq!(resolve_fft_size(20e6, 100.0), 262_144);

        let (fft_size, averaging_count) = resolve_for_device(&targets, 20e6, limit).unwrap();
        assert_eq!(fft_size, 131_072);
        assert_eq!(averaging_count, 8);
        assert!(validate_spectrogram_settings(fft_size, averaging_count, limit).is_ok());
    }

    #[test]
    fn device_resolution_clamps_an_oversized_averaging_count() {
        let targets = SpectrogramTargets {
            target_bin_width: 500.0,
            averaging_count: 8000,
        };
        let limit = 128 * 1024 * 1024;
        assert_eq!(resolve_averaging_count(0.001), 8000);

        let (fft_size, averaging_count) = resolve_for_device(&targets, 2.4e6, limit).unwrap();
        assert_eq!(fft_size, 8192);
        // 2048 spectra per batch make each 8192-bin scratch buffer exactly
        // 128 MiB; 2050 would exceed the binding limit.
        assert_eq!(averaging_count, 2048);
        assert!(averaging_count < 8000);
        assert!(validate_spectrogram_settings(fft_size, averaging_count, limit).is_ok());
    }

    #[test]
    fn device_resolution_preserves_normal_values() {
        let targets = SpectrogramTargets::default();
        let limit = 128 * 1024 * 1024;
        assert_eq!(resolve_for_device(&targets, 2.4e6, limit), Ok((2048, 8)));
        assert_eq!(resolve_for_device(&targets, 48_000.0, limit), Ok((32, 8)));
    }

    #[test]
    fn averaging_options_include_curated_and_current_values() {
        assert_eq!(averaging_count_options([]), AVERAGING_COUNT_OPTIONS);
        let options = averaging_count_options([5, 8, 1000, 0]);
        assert_eq!(
            options,
            vec![
                1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1000
            ]
        );
        assert!(options.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn device_resolution_rejects_a_device_that_cannot_fit_the_minimum_tile() {
        let targets = SpectrogramTargets::default();
        assert_eq!(
            resolve_for_device(&targets, 2.4e6, 1023),
            Err(SpectrogramSettingError::DeviceLimit {
                resource: "waterfall tile",
                required: tile_bytes(MIN_FFT_SIZE),
                limit: 1023,
            })
        );
    }
}
