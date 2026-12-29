//! System-level user preferences.
//!
//! Preferences are shared by the whole application and are never written into
//! `.sdr` documents. They live in a single `preferences.json` under the user's
//! config directory (`dirs::config_dir()/sdr/preferences.json`) so tickets that
//! add more preferences (processing batches, reassigned mode) can extend this
//! one file instead of introducing another store.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::spectrogram_config::{
    DEFAULT_AVERAGING_COUNT, DEFAULT_TARGET_BIN_WIDTH, SpectrogramTargets, resolve_averaging_count,
};

/// Version of the on-disk preferences schema written by this build.
pub const CURRENT_VERSION: u32 = 4;
/// Directory under the user config directory.
pub const CONFIG_DIR_NAME: &str = "sdr";
/// Preferences file name, shared by all preference-owning tickets.
pub const PREFERENCES_FILE_NAME: &str = "preferences.json";

/// Default retained window for continuous recording/playback, in seconds.
pub const DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS: f64 = 120.0;
/// Minimum continuous recording window shown in preferences controls.
pub const MIN_CONTINUOUS_RECORDING_DURATION_SECONDS: f64 = 0.001;
/// Maximum continuous recording window shown in preferences controls.
pub const MAX_CONTINUOUS_RECORDING_DURATION_SECONDS: f64 = 1_000_000_000.0;

/// Default target bin width in Hz for the shared processor front-end STFT.
///
/// Each clip's processor STFT FFT size is the smallest power of two at or
/// above `sample_rate / processor_target_bin_width_hz`, with a minimum of 4.
pub const DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ: f64 = 2_500.0;

/// Default lookahead size of the transmit sample buffer, in milliseconds.
pub const DEFAULT_TRANSMIT_BUFFER_SIZE_MS: f64 = 100.0;
/// Lower bound for the transmit buffer size preference.
pub const MIN_TRANSMIT_BUFFER_SIZE_MS: f64 = 1.0;
/// Upper bound for the transmit buffer size preference.
pub const MAX_TRANSMIT_BUFFER_SIZE_MS: f64 = 10_000.0;

fn default_transmit_buffer_size_ms() -> f64 {
    DEFAULT_TRANSMIT_BUFFER_SIZE_MS
}

/// Clamp a transmit buffer size into the supported range.
pub fn normalize_transmit_buffer_size_ms(value: f64) -> f64 {
    value.clamp(MIN_TRANSMIT_BUFFER_SIZE_MS, MAX_TRANSMIT_BUFFER_SIZE_MS)
}

/// Default maximum span of IQ grouped into one GPU submission.
///
/// This is a scheduling parameter only: it groups fixed-size FFT frames and
/// never changes FFT size, hop, window, averaging, or processor output.
pub const DEFAULT_PROCESSING_BATCH_TARGET_MS: f64 = 15.0;
/// Lower bound: one hardware capture chunk (`STREAM_CHUNK_PERIOD`).
pub const MIN_PROCESSING_BATCH_TARGET_MS: f64 = 5.0;
/// Upper bound: forty hardware chunks. Larger targets buy fewer submissions
/// at the cost of latency and per-batch GPU memory.
pub const MAX_PROCESSING_BATCH_TARGET_MS: f64 = 200.0;

fn default_target_bin_width_hz() -> f64 {
    DEFAULT_TARGET_BIN_WIDTH
}

fn default_averaging_count() -> usize {
    DEFAULT_AVERAGING_COUNT
}

fn default_processing_batch_target_ms() -> f64 {
    DEFAULT_PROCESSING_BATCH_TARGET_MS
}

fn default_processor_target_bin_width_hz() -> f64 {
    DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ
}

fn default_continuous_recording_duration_seconds() -> f64 {
    DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS
}

/// Clamp a batch target into the supported range.
///
/// The configured value is always a maximum, so rounding happens later when
/// frames are grouped; this keeps the stored preference in whole milliseconds
/// but does not quantize the frame count.
pub fn normalize_processing_batch_target_ms(value: f64) -> f64 {
    value.clamp(
        MIN_PROCESSING_BATCH_TARGET_MS,
        MAX_PROCESSING_BATCH_TARGET_MS,
    )
}

/// Default spectrogram targets, exposed as preferences.
///
/// The JSON names are deliberately explicit about units so the values are
/// unambiguous in the file.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SpectrogramPreferences {
    /// Target frequency resolution in Hz.
    pub target_bin_width_hz: f64,
    /// Number of STFT frames averaged into each display row.
    pub averaging_count: usize,
}

impl Default for SpectrogramPreferences {
    fn default() -> Self {
        SpectrogramPreferences {
            target_bin_width_hz: default_target_bin_width_hz(),
            averaging_count: default_averaging_count(),
        }
    }
}

impl<'de> Deserialize<'de> for SpectrogramPreferences {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(default)]
        struct RawSpectrogramPreferences {
            target_bin_width_hz: f64,
            averaging_count: Option<usize>,
            target_memory_mb_per_s_per_msps: Option<f64>,
        }

        impl Default for RawSpectrogramPreferences {
            fn default() -> Self {
                Self {
                    target_bin_width_hz: default_target_bin_width_hz(),
                    averaging_count: None,
                    target_memory_mb_per_s_per_msps: None,
                }
            }
        }

        let raw = RawSpectrogramPreferences::deserialize(deserializer)?;
        // Version 1 stored a retained-row memory target in MB/s per MSPS.
        // Convert it when no explicit averaging count is present.
        let averaging_count = match raw.averaging_count {
            Some(count) => count,
            None => raw
                .target_memory_mb_per_s_per_msps
                .filter(|rate| rate.is_finite() && *rate > 0.0)
                .map_or_else(default_averaging_count, resolve_averaging_count),
        };
        Ok(SpectrogramPreferences {
            target_bin_width_hz: raw.target_bin_width_hz,
            averaging_count,
        })
    }
}

impl SpectrogramPreferences {
    /// The target bin width must be finite and strictly positive, and the
    /// averaging count must be at least one.
    pub fn validate(&self) -> Result<(), PreferenceValidationError> {
        if !self.target_bin_width_hz.is_finite() {
            return Err(PreferenceValidationError::TargetBinWidthNotFinite);
        }
        if self.target_bin_width_hz <= 0.0 {
            return Err(PreferenceValidationError::TargetBinWidthNotPositive);
        }
        if self.averaging_count == 0 {
            return Err(PreferenceValidationError::AveragingCountTooSmall);
        }
        Ok(())
    }

    /// Replace any invalid field with its default, logging a warning. Used when
    /// loading a file so a single bad value does not discard valid siblings.
    fn sanitize(&mut self) {
        let defaults = SpectrogramPreferences::default();
        if !self.target_bin_width_hz.is_finite() || self.target_bin_width_hz <= 0.0 {
            log::warn!(
                "invalid target_bin_width_hz {} in preferences; using default {}",
                self.target_bin_width_hz,
                defaults.target_bin_width_hz
            );
            self.target_bin_width_hz = defaults.target_bin_width_hz;
        }
        if self.averaging_count == 0 {
            log::warn!(
                "invalid averaging_count 0 in preferences; using default {}",
                defaults.averaging_count
            );
            self.averaging_count = defaults.averaging_count;
        }
    }
}

impl From<SpectrogramPreferences> for SpectrogramTargets {
    fn from(preferences: SpectrogramPreferences) -> Self {
        SpectrogramTargets {
            target_bin_width: preferences.target_bin_width_hz,
            averaging_count: preferences.averaging_count,
        }
    }
}

impl From<SpectrogramTargets> for SpectrogramPreferences {
    fn from(targets: SpectrogramTargets) -> Self {
        SpectrogramPreferences {
            target_bin_width_hz: targets.target_bin_width,
            averaging_count: targets.averaging_count,
        }
    }
}

/// Validation failure for a preference value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreferenceValidationError {
    TargetBinWidthNotFinite,
    TargetBinWidthNotPositive,
    AveragingCountTooSmall,
    ProcessingBatchTargetNotFinite,
    ProcessingBatchTargetNotPositive,
    ProcessorTargetBinWidthNotFinite,
    ProcessorTargetBinWidthNotPositive,
    TransmitBufferSizeNotFinite,
    TransmitBufferSizeNotPositive,
    ContinuousRecordingDurationNotFinite,
    ContinuousRecordingDurationNotPositive,
}

impl fmt::Display for PreferenceValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreferenceValidationError::TargetBinWidthNotFinite => {
                write!(f, "target bin width must be a finite number")
            }
            PreferenceValidationError::TargetBinWidthNotPositive => {
                write!(f, "target bin width must be greater than zero")
            }
            PreferenceValidationError::AveragingCountTooSmall => {
                write!(f, "averaging count must be at least 1")
            }
            PreferenceValidationError::ProcessingBatchTargetNotFinite => {
                write!(f, "processing batch target must be a finite number")
            }
            PreferenceValidationError::ProcessingBatchTargetNotPositive => {
                write!(f, "processing batch target must be greater than zero")
            }
            PreferenceValidationError::ProcessorTargetBinWidthNotFinite => {
                write!(f, "processor target bin width must be a finite number")
            }
            PreferenceValidationError::ProcessorTargetBinWidthNotPositive => {
                write!(f, "processor target bin width must be greater than zero")
            }
            PreferenceValidationError::TransmitBufferSizeNotFinite => {
                write!(f, "transmit buffer size must be a finite number")
            }
            PreferenceValidationError::TransmitBufferSizeNotPositive => {
                write!(f, "transmit buffer size must be greater than zero")
            }
            PreferenceValidationError::ContinuousRecordingDurationNotFinite => {
                write!(f, "continuous recording duration must be a finite number")
            }
            PreferenceValidationError::ContinuousRecordingDurationNotPositive => {
                write!(f, "continuous recording duration must be greater than zero")
            }
        }
    }
}

impl std::error::Error for PreferenceValidationError {}

/// The whole preferences file.
///
/// `#[serde(default)]` makes missing fields fall back to defaults, and serde's
/// normal behavior ignores unknown fields, so older/newer files degrade
/// gracefully instead of failing to load.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    /// Schema version of this file.
    pub version: u32,
    /// Default spectrogram settings for newly created clips.
    pub spectrogram: SpectrogramPreferences,
    /// Target bin width for the shared processor front-end STFT, in Hz.
    ///
    /// Changing it rebuilds existing processors because their STFT geometry
    /// changes. It is never serialized into a document.
    pub processor_target_bin_width_hz: f64,
    /// Maximum span of IQ grouped into one GPU submission, in milliseconds.
    ///
    /// This is a system-level scheduling preference; it is never serialized
    /// into a document.
    pub processing_batch_target_ms: f64,
    /// Retained time window for continuous mode, in seconds.
    pub continuous_recording_duration_seconds: f64,
    /// Lookahead size of the transmit sample buffer, in milliseconds.
    pub transmit_buffer_size_ms: f64,
}

impl Default for Preferences {
    fn default() -> Self {
        Preferences {
            version: CURRENT_VERSION,
            spectrogram: SpectrogramPreferences::default(),
            processor_target_bin_width_hz: default_processor_target_bin_width_hz(),
            processing_batch_target_ms: default_processing_batch_target_ms(),
            continuous_recording_duration_seconds: default_continuous_recording_duration_seconds(),
            transmit_buffer_size_ms: default_transmit_buffer_size_ms(),
        }
    }
}

impl Preferences {
    pub fn validate(&self) -> Result<(), PreferenceValidationError> {
        self.spectrogram.validate()?;
        if !self.processing_batch_target_ms.is_finite() {
            return Err(PreferenceValidationError::ProcessingBatchTargetNotFinite);
        }
        if self.processing_batch_target_ms <= 0.0 {
            return Err(PreferenceValidationError::ProcessingBatchTargetNotPositive);
        }
        if !self.processor_target_bin_width_hz.is_finite() {
            return Err(PreferenceValidationError::ProcessorTargetBinWidthNotFinite);
        }
        if self.processor_target_bin_width_hz <= 0.0 {
            return Err(PreferenceValidationError::ProcessorTargetBinWidthNotPositive);
        }
        if !self.continuous_recording_duration_seconds.is_finite() {
            return Err(PreferenceValidationError::ContinuousRecordingDurationNotFinite);
        }
        if self.continuous_recording_duration_seconds <= 0.0 {
            return Err(PreferenceValidationError::ContinuousRecordingDurationNotPositive);
        }
        if !self.transmit_buffer_size_ms.is_finite() {
            return Err(PreferenceValidationError::TransmitBufferSizeNotFinite);
        }
        if self.transmit_buffer_size_ms <= 0.0 {
            return Err(PreferenceValidationError::TransmitBufferSizeNotPositive);
        }
        Ok(())
    }

    /// The effective batch target: finite and clamped to the supported range.
    pub fn effective_processing_batch_target_ms(&self) -> f64 {
        normalize_processing_batch_target_ms(self.processing_batch_target_ms)
    }

    /// The effective processor front-end STFT target bin width, falling back
    /// to the default if a malformed value reaches the runtime.
    pub fn effective_processor_target_bin_width_hz(&self) -> f64 {
        if self.processor_target_bin_width_hz.is_finite()
            && self.processor_target_bin_width_hz > 0.0
        {
            self.processor_target_bin_width_hz
        } else {
            DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ
        }
    }

    /// The effective continuous recording window, falling back to the default
    /// if a malformed value reaches the runtime.
    pub fn effective_continuous_recording_duration_seconds(&self) -> f64 {
        if self.continuous_recording_duration_seconds.is_finite()
            && self.continuous_recording_duration_seconds > 0.0
        {
            self.continuous_recording_duration_seconds
        } else {
            DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS
        }
    }

    /// The effective transmit buffer size in milliseconds, clamped to the
    /// supported range and falling back to the default if malformed.
    pub fn effective_transmit_buffer_size_ms(&self) -> f64 {
        if self.transmit_buffer_size_ms.is_finite() && self.transmit_buffer_size_ms > 0.0 {
            normalize_transmit_buffer_size_ms(self.transmit_buffer_size_ms)
        } else {
            DEFAULT_TRANSMIT_BUFFER_SIZE_MS
        }
    }

    /// Repair invalid values loaded from disk, keeping valid siblings.
    pub(crate) fn sanitize(&mut self) {
        self.spectrogram.sanitize();
        if !self.processing_batch_target_ms.is_finite() || self.processing_batch_target_ms <= 0.0 {
            log::warn!(
                "invalid processing_batch_target_ms {} in preferences; using default {}",
                self.processing_batch_target_ms,
                DEFAULT_PROCESSING_BATCH_TARGET_MS
            );
            self.processing_batch_target_ms = DEFAULT_PROCESSING_BATCH_TARGET_MS;
        } else {
            let clamped = normalize_processing_batch_target_ms(self.processing_batch_target_ms);
            if clamped != self.processing_batch_target_ms {
                log::warn!(
                    "processing_batch_target_ms {} is outside {}..={}; clamping to {}",
                    self.processing_batch_target_ms,
                    MIN_PROCESSING_BATCH_TARGET_MS,
                    MAX_PROCESSING_BATCH_TARGET_MS,
                    clamped
                );
                self.processing_batch_target_ms = clamped;
            }
        }
        if !self.processor_target_bin_width_hz.is_finite()
            || self.processor_target_bin_width_hz <= 0.0
        {
            log::warn!(
                "invalid processor_target_bin_width_hz {} in preferences; using default {}",
                self.processor_target_bin_width_hz,
                DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ
            );
            self.processor_target_bin_width_hz = DEFAULT_PROCESSOR_TARGET_BIN_WIDTH_HZ;
        }
        if !self.continuous_recording_duration_seconds.is_finite()
            || self.continuous_recording_duration_seconds <= 0.0
        {
            log::warn!(
                "invalid continuous_recording_duration_seconds {} in preferences; using default {}",
                self.continuous_recording_duration_seconds,
                DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS
            );
            self.continuous_recording_duration_seconds =
                DEFAULT_CONTINUOUS_RECORDING_DURATION_SECONDS;
        }
        if !self.transmit_buffer_size_ms.is_finite() || self.transmit_buffer_size_ms <= 0.0 {
            log::warn!(
                "invalid transmit_buffer_size_ms {} in preferences; using default {}",
                self.transmit_buffer_size_ms,
                DEFAULT_TRANSMIT_BUFFER_SIZE_MS
            );
            self.transmit_buffer_size_ms = DEFAULT_TRANSMIT_BUFFER_SIZE_MS;
        } else {
            let clamped = normalize_transmit_buffer_size_ms(self.transmit_buffer_size_ms);
            if clamped != self.transmit_buffer_size_ms {
                log::warn!(
                    "transmit_buffer_size_ms {} is outside {}..={}; clamping to {}",
                    self.transmit_buffer_size_ms,
                    MIN_TRANSMIT_BUFFER_SIZE_MS,
                    MAX_TRANSMIT_BUFFER_SIZE_MS,
                    clamped
                );
                self.transmit_buffer_size_ms = clamped;
            }
        }
    }

    /// Targets passed to shared document state for clips created from now on.
    pub fn spectrogram_targets(&self) -> SpectrogramTargets {
        self.spectrogram.into()
    }
}

/// Why [`PreferencesStore::load`] returned the preferences it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreferencesLoadStatus {
    /// The file was read and its schema version is supported.
    Loaded,
    /// No file exists; defaults were returned.
    Missing,
    /// The file could not be read; defaults were returned.
    Unreadable,
    /// The file was not valid JSON; defaults were returned.
    Malformed,
    /// The file was written by a newer build; defaults were returned, and
    /// [`PreferencesStore::save`] refuses to overwrite it.
    UnsupportedVersion { found: u32 },
}

/// Preferences loaded from disk together with the reason for any fallback.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedPreferences {
    pub preferences: Preferences,
    pub status: PreferencesLoadStatus,
}

/// Loads and atomically saves `preferences.json`.
///
/// The explicit path makes the store testable without touching the real user
/// config directory.
#[derive(Clone, Debug)]
pub struct PreferencesStore {
    path: PathBuf,
}

impl PreferencesStore {
    /// The system store at `dirs::config_dir()/sdr/preferences.json`, if a
    /// config directory is available.
    pub fn system() -> Option<Self> {
        dirs::config_dir()
            .map(|dir| Self::at(dir.join(CONFIG_DIR_NAME).join(PREFERENCES_FILE_NAME)))
    }

    /// A store at an explicit path. Used for tests and alternate locations.
    pub fn at(path: impl Into<PathBuf>) -> Self {
        PreferencesStore { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load preferences, falling back to defaults on any problem.
    ///
    /// A missing file, unreadable file, malformed JSON, unsupported future
    /// version, or invalid value logs a warning and never fails. The returned
    /// status distinguishes a normal load from a fallback; in particular,
    /// [`PreferencesLoadStatus::UnsupportedVersion`] means a newer build wrote
    /// the file and [`save`](Self::save) will refuse to overwrite it.
    pub fn load(&self) -> LoadedPreferences {
        let defaults = || LoadedPreferences {
            preferences: Preferences::default(),
            status: PreferencesLoadStatus::Missing,
        };

        let data = match fs::read_to_string(&self.path) {
            Ok(data) => data,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                log::warn!(
                    "preferences file {} not found; using defaults",
                    self.path.display()
                );
                return defaults();
            }
            Err(error) => {
                log::warn!(
                    "could not read preferences file {}: {}; using defaults",
                    self.path.display(),
                    error
                );
                return LoadedPreferences {
                    preferences: Preferences::default(),
                    status: PreferencesLoadStatus::Unreadable,
                };
            }
        };

        let mut preferences: Preferences = match serde_json::from_str(&data) {
            Ok(preferences) => preferences,
            Err(error) => {
                log::warn!(
                    "could not parse preferences file {}: {}; using defaults",
                    self.path.display(),
                    error
                );
                return LoadedPreferences {
                    preferences: Preferences::default(),
                    status: PreferencesLoadStatus::Malformed,
                };
            }
        };

        if preferences.version > CURRENT_VERSION {
            log::warn!(
                "preferences file {} has unsupported version {} (supported {}); using defaults \
                 and refusing to overwrite it",
                self.path.display(),
                preferences.version,
                CURRENT_VERSION
            );
            return LoadedPreferences {
                preferences: Preferences::default(),
                status: PreferencesLoadStatus::UnsupportedVersion {
                    found: preferences.version,
                },
            };
        }

        // Normalize a missing/legacy version and repair invalid values.
        preferences.version = CURRENT_VERSION;
        preferences.sanitize();
        LoadedPreferences {
            preferences,
            status: PreferencesLoadStatus::Loaded,
        }
    }

    /// Persist preferences with a temporary file followed by a rename, so a
    /// crash mid-write never leaves a truncated `preferences.json`.
    ///
    /// If the existing file declares a version newer than [`CURRENT_VERSION`],
    /// the write is suppressed with a warning. This build loaded defaults from
    /// such a file; writing them would silently discard the newer settings.
    pub fn save(&self, preferences: &Preferences) -> io::Result<()> {
        preferences
            .validate()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;

        if let Some(version) = on_disk_version(&self.path) {
            if version > CURRENT_VERSION {
                log::warn!(
                    "refusing to overwrite preferences file {} written by version {} \
                     (this build writes version {}); leaving it unchanged",
                    self.path.display(),
                    version,
                    CURRENT_VERSION
                );
                return Ok(());
            }
        }

        let mut normalized = preferences.clone();
        normalized.version = CURRENT_VERSION;
        normalized.processing_batch_target_ms = normalized.effective_processing_batch_target_ms();

        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }

        let json = serde_json::to_string_pretty(&normalized)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let temporary_path = temporary_path(&self.path);

        let result = (|| {
            let mut file = fs::File::create(&temporary_path)?;
            file.write_all(json.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::rename(&temporary_path, &self.path)
        })();

        if result.is_err() {
            let _ = fs::remove_file(&temporary_path);
        }
        result
    }
}

fn temporary_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| PREFERENCES_FILE_NAME.to_string());
    path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()))
}

/// Only the schema version, used to decide whether an existing file may be
/// replaced. Unreadable or unparseable files return `None`, so a corrupt file
/// can still be repaired by a normal save.
#[derive(Deserialize)]
struct VersionProbe {
    version: u32,
}

fn on_disk_version(path: &Path) -> Option<u32> {
    let data = fs::read_to_string(path).ok()?;
    serde_json::from_str::<VersionProbe>(&data)
        .ok()
        .map(|probe| probe.version)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A unique temporary directory per test; never touches the real config.
    fn temp_dir(test_name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sdr-preferences-{test_name}-{}-{nanos}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn store_in(dir: &Path) -> PreferencesStore {
        PreferencesStore::at(dir.join(PREFERENCES_FILE_NAME))
    }

    #[test]
    fn missing_file_loads_defaults() {
        let dir = temp_dir("missing");
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(preferences, Preferences::default());
        assert_eq!(preferences.spectrogram.target_bin_width_hz, 1500.0);
        assert_eq!(preferences.spectrogram.averaging_count, 8);
        assert_eq!(preferences.processor_target_bin_width_hz, 2_500.0);
        assert_eq!(preferences.processing_batch_target_ms, 15.0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn processing_batch_target_falls_back_and_clamps() {
        let dir = temp_dir("batch-target");
        let path = dir.join(PREFERENCES_FILE_NAME);

        // Partial files get the default target.
        fs::write(&path, br#"{"spectrogram":{"target_bin_width_hz":250.0}}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            15.0
        );

        // Non-positive values fall back to the default.
        fs::write(&path, br#"{"processing_batch_target_ms":0.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            15.0
        );
        fs::write(&path, br#"{"processing_batch_target_ms":-4.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            15.0
        );

        // Values outside the documented bounds clamp rather than disable.
        fs::write(&path, br#"{"processing_batch_target_ms":1.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            5.0
        );
        fs::write(&path, br#"{"processing_batch_target_ms":5000.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            200.0
        );

        // A valid target round-trips without touching the document format.
        fs::write(&path, br#"{"processing_batch_target_ms":30.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.processing_batch_target_ms,
            30.0
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn processor_target_bin_width_validates_falls_back_and_round_trips() {
        let dir = temp_dir("processor-bin-width");
        let path = dir.join(PREFERENCES_FILE_NAME);

        // Partial files get the default.
        fs::write(&path, br#"{"spectrogram":{"target_bin_width_hz":250.0}}"#).unwrap();
        assert_eq!(
            store_in(&dir)
                .load()
                .preferences
                .processor_target_bin_width_hz,
            2_500.0
        );

        // Invalid values fall back to the default.
        fs::write(&path, br#"{"processor_target_bin_width_hz":0.0}"#).unwrap();
        assert_eq!(
            store_in(&dir)
                .load()
                .preferences
                .processor_target_bin_width_hz,
            2_500.0
        );
        fs::write(&path, br#"{"processor_target_bin_width_hz":-50.0}"#).unwrap();
        assert_eq!(
            store_in(&dir)
                .load()
                .preferences
                .processor_target_bin_width_hz,
            2_500.0
        );

        // A valid value round-trips.
        fs::write(&path, br#"{"processor_target_bin_width_hz":1000.0}"#).unwrap();
        let loaded = store_in(&dir).load().preferences;
        assert_eq!(loaded.processor_target_bin_width_hz, 1_000.0);

        let invalid = Preferences {
            processor_target_bin_width_hz: 0.0,
            ..Preferences::default()
        };
        assert_eq!(
            invalid.validate(),
            Err(PreferenceValidationError::ProcessorTargetBinWidthNotPositive)
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn transmit_buffer_size_defaults_validates_and_clamps() {
        assert_eq!(Preferences::default().transmit_buffer_size_ms, 100.0);
        for invalid in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let preferences = Preferences {
                transmit_buffer_size_ms: invalid,
                ..Preferences::default()
            };
            assert!(
                preferences.validate().is_err(),
                "invalid transmit buffer accepted: {invalid}"
            );
        }
        let dir = temp_dir("tx-buffer");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(&path, br#"{"transmit_buffer_size_ms":-1.0}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.transmit_buffer_size_ms,
            100.0
        );
        fs::write(&path, br#"{"transmit_buffer_size_ms":0.01}"#).unwrap();
        assert_eq!(
            store_in(&dir).load().preferences.transmit_buffer_size_ms,
            MIN_TRANSMIT_BUFFER_SIZE_MS
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupt_file_keeps_default_processing_target() {
        let dir = temp_dir("corrupt-batch");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(&path, b"{ not json").unwrap();
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(
            preferences.processing_batch_target_ms,
            DEFAULT_PROCESSING_BATCH_TARGET_MS
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupt_file_loads_defaults() {
        let dir = temp_dir("corrupt");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(&path, b"{ this is not json").unwrap();
        assert_eq!(store_in(&dir).load().preferences, Preferences::default());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn partial_file_uses_defaults_for_missing_fields() {
        let dir = temp_dir("partial");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(&path, br#"{"spectrogram":{"target_bin_width_hz":250.0}}"#).unwrap();
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(preferences.version, CURRENT_VERSION);
        assert_eq!(preferences.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(preferences.spectrogram.averaging_count, 8);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unknown_fields_and_future_version_are_tolerated_or_rejected_safely() {
        let dir = temp_dir("unknown");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(
            &path,
            br#"{"version":1,"future_section":{"x":1},"spectrogram":{"target_bin_width_hz":250.0,"averaging_count":4,"extra":true}}"#,
        )
        .unwrap();
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(preferences.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(preferences.spectrogram.averaging_count, 4);

        fs::write(
            &path,
            br#"{"version":999,"spectrogram":{"target_bin_width_hz":250.0}}"#,
        )
        .unwrap();
        assert_eq!(store_in(&dir).load().preferences, Preferences::default());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn invalid_loaded_values_fall_back_to_defaults() {
        let dir = temp_dir("invalid-values");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(
            &path,
            br#"{"spectrogram":{"target_bin_width_hz":-5.0,"averaging_count":0}}"#,
        )
        .unwrap();
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(preferences.spectrogram.target_bin_width_hz, 1500.0);
        assert_eq!(preferences.spectrogram.averaging_count, 8);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn legacy_memory_target_migrates_to_an_averaging_count() {
        let dir = temp_dir("legacy-memory");
        let path = dir.join(PREFERENCES_FILE_NAME);
        fs::write(
            &path,
            br#"{"version":1,"spectrogram":{"target_bin_width_hz":250.0,"target_memory_mb_per_s_per_msps":2.0}}"#,
        )
        .unwrap();
        let preferences = store_in(&dir).load().preferences;
        assert_eq!(preferences.version, CURRENT_VERSION);
        assert_eq!(preferences.spectrogram.target_bin_width_hz, 250.0);
        assert_eq!(preferences.spectrogram.averaging_count, 4);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = temp_dir("round-trip");
        let store = store_in(&dir);
        let preferences = Preferences {
            version: CURRENT_VERSION,
            spectrogram: SpectrogramPreferences {
                target_bin_width_hz: 125.0,
                averaging_count: 2,
            },
            ..Preferences::default()
        };

        store.save(&preferences).unwrap();
        assert_eq!(store.load().preferences, preferences);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_is_atomic_and_leaves_only_the_target_file() {
        let dir = temp_dir("atomic");
        let store = store_in(&dir);

        // Replacing an existing file must succeed and leave the new contents.
        store.save(&Preferences::default()).unwrap();
        let updated = Preferences {
            spectrogram: SpectrogramPreferences {
                target_bin_width_hz: 250.0,
                averaging_count: 1,
            },
            ..Preferences::default()
        };
        store.save(&updated).unwrap();

        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(
            entries,
            vec![std::ffi::OsString::from(PREFERENCES_FILE_NAME)],
            "temporary file must be renamed away"
        );
        assert_eq!(store.load().preferences, updated);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_clamps_out_of_range_processing_targets() {
        let dir = temp_dir("save-clamp");
        let store = store_in(&dir);
        for (requested, expected) in [
            (1.0, MIN_PROCESSING_BATCH_TARGET_MS),
            (5000.0, MAX_PROCESSING_BATCH_TARGET_MS),
        ] {
            let preferences = Preferences {
                processing_batch_target_ms: requested,
                ..Preferences::default()
            };
            store.save(&preferences).unwrap();
            let raw: Preferences =
                serde_json::from_str(&fs::read_to_string(store.path()).unwrap()).unwrap();
            assert_eq!(raw.processing_batch_target_ms, expected);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_rejects_invalid_values_without_writing() {
        let dir = temp_dir("save-invalid");
        let store = store_in(&dir);
        for spectrogram in [
            SpectrogramPreferences {
                target_bin_width_hz: 0.0,
                ..SpectrogramPreferences::default()
            },
            SpectrogramPreferences {
                target_bin_width_hz: -1.0,
                ..SpectrogramPreferences::default()
            },
            SpectrogramPreferences {
                target_bin_width_hz: f64::NAN,
                ..SpectrogramPreferences::default()
            },
            SpectrogramPreferences {
                target_bin_width_hz: f64::INFINITY,
                ..SpectrogramPreferences::default()
            },
            SpectrogramPreferences {
                averaging_count: 0,
                ..SpectrogramPreferences::default()
            },
        ] {
            let preferences = Preferences {
                spectrogram,
                ..Preferences::default()
            };
            assert_eq!(
                store.save(&preferences).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(!store.path().exists());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn validation_requires_finite_positive_targets() {
        let valid = SpectrogramPreferences::default();
        assert!(valid.validate().is_ok());

        let cases = [
            (
                SpectrogramPreferences {
                    target_bin_width_hz: f64::NAN,
                    ..valid
                },
                PreferenceValidationError::TargetBinWidthNotFinite,
            ),
            (
                SpectrogramPreferences {
                    target_bin_width_hz: f64::INFINITY,
                    ..valid
                },
                PreferenceValidationError::TargetBinWidthNotFinite,
            ),
            (
                SpectrogramPreferences {
                    target_bin_width_hz: 0.0,
                    ..valid
                },
                PreferenceValidationError::TargetBinWidthNotPositive,
            ),
            (
                SpectrogramPreferences {
                    target_bin_width_hz: -1.0,
                    ..valid
                },
                PreferenceValidationError::TargetBinWidthNotPositive,
            ),
            (
                SpectrogramPreferences {
                    averaging_count: 0,
                    ..valid
                },
                PreferenceValidationError::AveragingCountTooSmall,
            ),
        ];

        for (preferences, expected) in cases {
            assert_eq!(preferences.validate(), Err(expected));
        }
    }

    #[test]
    fn preferences_convert_to_spectrogram_targets() {
        let preferences = Preferences {
            spectrogram: SpectrogramPreferences {
                target_bin_width_hz: 125.0,
                averaging_count: 4,
            },
            ..Preferences::default()
        };
        let targets = preferences.spectrogram_targets();
        assert_eq!(targets.target_bin_width, 125.0);
        assert_eq!(targets.averaging_count, 4);
    }

    #[test]
    fn newer_version_file_is_preserved_instead_of_overwritten() {
        let dir = temp_dir("newer-version");
        let path = dir.join(PREFERENCES_FILE_NAME);
        let newer =
            br#"{"version":5,"spectrogram":{"target_bin_width_hz":250.0,"averaging_count":4}}"#;
        fs::write(&path, newer).unwrap();

        let store = store_in(&dir);
        let loaded = store.load();
        assert_eq!(loaded.preferences, Preferences::default());
        assert_eq!(
            loaded.status,
            PreferencesLoadStatus::UnsupportedVersion { found: 5 }
        );

        // A save (for example the shutdown save) must leave the newer file
        // untouched rather than writing defaults over it.
        store.save(&loaded.preferences).unwrap();
        assert_eq!(fs::read(&path).unwrap(), newer);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn load_status_distinguishes_current_missing_and_malformed_files() {
        let dir = temp_dir("load-status");
        let store = store_in(&dir);
        assert_eq!(store.load().status, PreferencesLoadStatus::Missing);

        store.save(&Preferences::default()).unwrap();
        assert_eq!(store.load().status, PreferencesLoadStatus::Loaded);

        fs::write(store.path(), b"not json").unwrap();
        assert_eq!(store.load().status, PreferencesLoadStatus::Malformed);

        fs::remove_dir_all(&dir).unwrap();
    }
}
