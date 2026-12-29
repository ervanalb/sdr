//! Persistent application state for connected hardware, preferences, and the
//! viewport frequency range.
//!
//! Hardware settings, preferences, and the saved frequency viewport live in
//! `state.json` under the user's config directory
//! (`dirs::config_dir()/sdr/state.json`), beside `preferences.json`. The file
//! remembers every radio that has been seen and its per-stream settings, and
//! mirrors the user's preferences so the two are saved together and restored
//! when the radio is present at startup or reconnects later. The time
//! viewport is not persisted. State is never stored in `.sdr` documents.

use crate::hardware::{
    HardwareDeviceId, HardwareDeviceInfo, HardwareDeviceParams, HardwareDeviceRxStreamParams,
    HardwareDeviceState, HardwareDeviceTxStreamParams,
};
use crate::preferences::{CONFIG_DIR_NAME, Preferences};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Version of the on-disk state schema written by this build.
pub const CURRENT_VERSION: u32 = 4;
/// State file name, shared with preferences and channel plans under `sdr/`.
pub const STATE_FILE_NAME: &str = "state.json";

fn default_true() -> bool {
    true
}

/// One saved receive stream's user-configurable hardware settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RxStreamState {
    #[serde(default = "default_true")]
    pub active: bool,
    pub sample_rate: Option<f64>,
    pub frequency: Option<f64>,
    pub bandwidth: Option<f64>,
    pub gains: BTreeMap<String, f64>,
    pub sample_format: Option<crate::hardware::IqSampleFormat>,
    pub full_scale: Option<f64>,
    pub dc_block: bool,
}

impl Default for RxStreamState {
    fn default() -> Self {
        Self {
            active: true,
            sample_rate: None,
            frequency: None,
            bandwidth: None,
            gains: BTreeMap::new(),
            sample_format: None,
            full_scale: None,
            dc_block: false,
        }
    }
}

impl RxStreamState {
    /// Capture the saved settings from live hardware parameters.
    pub fn from_params(params: &HardwareDeviceRxStreamParams) -> Self {
        Self {
            active: params.active,
            sample_rate: params.sample_rate,
            frequency: params.frequency,
            bandwidth: params.bandwidth,
            gains: params.gains.clone(),
            sample_format: params.sample_format,
            full_scale: params.full_scale,
            dc_block: params.dc_block,
        }
    }

    /// Convert saved settings back into hardware parameters. Hardware ranges,
    /// native format details, and available formats are filled in by the
    /// source on its next update.
    pub fn to_params(&self) -> HardwareDeviceRxStreamParams {
        HardwareDeviceRxStreamParams {
            active: self.active,
            sample_rate: self.sample_rate,
            frequency: self.frequency,
            bandwidth: self.bandwidth,
            gains: self.gains.clone(),
            sample_format: self.sample_format,
            full_scale: self.full_scale,
            dc_block: self.dc_block,
            ..Default::default()
        }
    }
}

/// One saved transmit stream's user-configurable hardware settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TxStreamState {
    #[serde(default)]
    pub active: bool,
    pub sample_rate: Option<f64>,
    pub frequency: Option<f64>,
    pub bandwidth: Option<f64>,
    pub gains: BTreeMap<String, f64>,
    pub sample_format: Option<crate::hardware::IqSampleFormat>,
    pub full_scale: Option<f64>,
}

impl Default for TxStreamState {
    fn default() -> Self {
        Self {
            active: false,
            sample_rate: None,
            frequency: None,
            bandwidth: None,
            gains: BTreeMap::new(),
            sample_format: None,
            full_scale: None,
        }
    }
}

impl TxStreamState {
    /// Capture the saved settings from live hardware parameters.
    pub fn from_params(params: &HardwareDeviceTxStreamParams) -> Self {
        Self {
            active: params.active,
            sample_rate: params.sample_rate,
            frequency: params.frequency,
            bandwidth: params.bandwidth,
            gains: params.gains.clone(),
            sample_format: params.sample_format,
            full_scale: params.full_scale,
        }
    }

    /// Convert saved settings back into hardware parameters. Hardware ranges,
    /// native format details, and available formats are filled in by the
    /// source on its next update.
    pub fn to_params(&self) -> HardwareDeviceTxStreamParams {
        HardwareDeviceTxStreamParams {
            active: self.active,
            sample_rate: self.sample_rate,
            frequency: self.frequency,
            bandwidth: self.bandwidth,
            gains: self.gains.clone(),
            sample_format: self.sample_format,
            full_scale: self.full_scale,
            ..Default::default()
        }
    }
}

/// One saved radio's settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceState {
    #[serde(default = "default_true")]
    pub active: bool,
    /// Device identity used for tiered matching and display naming.
    pub info: HardwareDeviceInfo,
    pub rx_streams: Vec<RxStreamState>,
    pub tx_streams: Vec<TxStreamState>,
}

impl Default for DeviceState {
    fn default() -> Self {
        Self {
            active: true,
            info: HardwareDeviceInfo::default(),
            rx_streams: Vec::new(),
            tx_streams: Vec::new(),
        }
    }
}

impl DeviceState {
    pub fn from_params(params: &HardwareDeviceParams) -> Self {
        Self {
            active: params.active,
            info: params.info.clone(),
            rx_streams: params
                .rx_streams
                .iter()
                .map(RxStreamState::from_params)
                .collect(),
            tx_streams: params
                .tx_streams
                .iter()
                .map(TxStreamState::from_params)
                .collect(),
        }
    }

    pub fn to_params(&self) -> HardwareDeviceParams {
        HardwareDeviceParams {
            active: self.active,
            state: HardwareDeviceState::Inactive,
            info: self.info.clone(),
            rx_streams: self
                .rx_streams
                .iter()
                .map(RxStreamState::to_params)
                .collect(),
            tx_streams: self
                .tx_streams
                .iter()
                .map(TxStreamState::to_params)
                .collect(),
        }
    }
}

/// Saved hardware state for every radio that has been seen.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareState {
    pub devices: BTreeMap<HardwareDeviceId, DeviceState>,
}

/// Saved canvas frequency viewport settings restored at startup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrequencyViewport {
    /// Visible frequency center in Hz.
    pub center: f64,
    /// Visible frequency span in Hz.
    pub span: f64,
}

impl Default for FrequencyViewport {
    fn default() -> Self {
        Self {
            center: 0.0,
            span: 1.0,
        }
    }
}

/// Saved canvas viewport settings that should survive a restart.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewportState {
    /// Saved frequency range. Time range is not preserved across restarts.
    pub frequency: Option<FrequencyViewport>,
}

/// The whole application state file.
///
/// `#[serde(default)]` makes missing fields fall back to defaults and ignores
/// unknown fields, so older and newer files degrade gracefully.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    pub version: u32,
    pub hardware: HardwareState,
    /// Canvas viewport settings preserved between launches.
    pub viewport: ViewportState,
    /// Preferences mirrored alongside the hardware settings. Older state files
    /// omit this and fall back to `preferences.json`.
    pub preferences: Option<Preferences>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            version: CURRENT_VERSION,
            hardware: HardwareState::default(),
            viewport: ViewportState::default(),
            preferences: None,
        }
    }
}

impl State {
    /// Repair invalid values loaded from disk, keeping valid siblings.
    fn sanitize(&mut self) {
        self.version = CURRENT_VERSION;
        if let Some(frequency) = &self.viewport.frequency
            && (!frequency.center.is_finite()
                || !frequency.span.is_finite()
                || frequency.span <= 0.0)
        {
            log::warn!(
                "invalid viewport frequency range center={} span={} in state; dropping it",
                frequency.center,
                frequency.span
            );
            self.viewport.frequency = None;
        }
        if let Some(preferences) = &mut self.preferences {
            if preferences.version > crate::preferences::CURRENT_VERSION {
                log::warn!(
                    "preferences in state use unsupported version {} (supported {}); \
                     ignoring the saved preferences",
                    preferences.version,
                    crate::preferences::CURRENT_VERSION
                );
                self.preferences = None;
            } else {
                preferences.version = crate::preferences::CURRENT_VERSION;
                preferences.sanitize();
            }
        }
        for (device_id, device) in &mut self.hardware.devices {
            for (index, stream) in device.rx_streams.iter_mut().enumerate() {
                if let Some(value) = stream.sample_rate
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid sample_rate for device {device_id:?} stream {index} \
                         in state; dropping it"
                    );
                    stream.sample_rate = None;
                }
                if let Some(value) = stream.frequency
                    && !value.is_finite()
                {
                    log::warn!(
                        "invalid frequency for device {device_id:?} stream {index} \
                         in state; dropping it"
                    );
                    stream.frequency = None;
                }
                if let Some(value) = stream.bandwidth
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid bandwidth for device {device_id:?} stream {index} \
                         in state; dropping it"
                    );
                    stream.bandwidth = None;
                }
                if let Some(value) = stream.full_scale
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid full_scale for device {device_id:?} stream {index} \
                         in state; dropping it"
                    );
                    stream.full_scale = None;
                }
                stream.gains.retain(|name, value| {
                    let valid = value.is_finite();
                    if !valid {
                        log::warn!(
                            "invalid gain {name:?} for device {device_id:?} stream {index} \
                             in state; dropping it"
                        );
                    }
                    valid
                });
            }
            for (index, stream) in device.tx_streams.iter_mut().enumerate() {
                if let Some(value) = stream.sample_rate
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid sample_rate for device {device_id:?} TX stream {index} \
                         in state; dropping it"
                    );
                    stream.sample_rate = None;
                }
                if let Some(value) = stream.frequency
                    && !value.is_finite()
                {
                    log::warn!(
                        "invalid frequency for device {device_id:?} TX stream {index} \
                         in state; dropping it"
                    );
                    stream.frequency = None;
                }
                if let Some(value) = stream.bandwidth
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid bandwidth for device {device_id:?} TX stream {index} \
                         in state; dropping it"
                    );
                    stream.bandwidth = None;
                }
                if let Some(value) = stream.full_scale
                    && (!value.is_finite() || value <= 0.0)
                {
                    log::warn!(
                        "invalid full_scale for device {device_id:?} TX stream {index} \
                         in state; dropping it"
                    );
                    stream.full_scale = None;
                }
                stream.gains.retain(|name, value| {
                    let valid = value.is_finite();
                    if !valid {
                        log::warn!(
                            "invalid gain {name:?} for device {device_id:?} TX stream {index} \
                             in state; dropping it"
                        );
                    }
                    valid
                });
            }
        }
    }
}

/// Why [`StateStore::load`] returned the state it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateLoadStatus {
    Loaded,
    Missing,
    Unreadable,
    Malformed,
    UnsupportedVersion { found: u32 },
}

/// State loaded from disk together with the reason for any fallback.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedState {
    pub state: State,
    pub status: StateLoadStatus,
}

/// Loads and atomically saves `state.json`.
///
/// The explicit path makes the store testable without touching the real user
/// config directory.
#[derive(Clone, Debug)]
pub struct StateStore {
    path: PathBuf,
}

impl StateStore {
    /// The system store at `dirs::config_dir()/sdr/state.json`, if a config
    /// directory is available.
    pub fn system() -> Option<Self> {
        dirs::config_dir().map(|dir| Self::at(dir.join(CONFIG_DIR_NAME).join(STATE_FILE_NAME)))
    }

    /// A store at an explicit path. Used for tests and alternate locations.
    pub fn at(path: impl Into<PathBuf>) -> Self {
        StateStore { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load state, falling back to empty defaults on any problem.
    pub fn load(&self) -> LoadedState {
        let defaults = || LoadedState {
            state: State::default(),
            status: StateLoadStatus::Missing,
        };

        let data = match fs::read_to_string(&self.path) {
            Ok(data) => data,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                log::warn!(
                    "state file {} not found; starting with no saved state",
                    self.path.display()
                );
                return defaults();
            }
            Err(error) => {
                log::warn!(
                    "could not read state file {}: {}; starting with no saved state",
                    self.path.display(),
                    error
                );
                return LoadedState {
                    state: State::default(),
                    status: StateLoadStatus::Unreadable,
                };
            }
        };

        let mut state: State = match serde_json::from_str(&data) {
            Ok(state) => state,
            Err(error) => {
                log::warn!(
                    "could not parse state file {}: {}; starting with no saved state",
                    self.path.display(),
                    error
                );
                return LoadedState {
                    state: State::default(),
                    status: StateLoadStatus::Malformed,
                };
            }
        };

        if state.version > CURRENT_VERSION {
            log::warn!(
                "state file {} has unsupported version {} (supported {}); ignoring it \
                 and refusing to overwrite it",
                self.path.display(),
                state.version,
                CURRENT_VERSION
            );
            return LoadedState {
                state: State::default(),
                status: StateLoadStatus::UnsupportedVersion {
                    found: state.version,
                },
            };
        }

        state.sanitize();
        LoadedState {
            state,
            status: StateLoadStatus::Loaded,
        }
    }

    /// Persist state with a temporary file followed by a rename, so a crash
    /// mid-write never leaves a truncated `state.json`.
    pub fn save(&self, state: &State) -> io::Result<()> {
        if let Some(version) = on_disk_version(&self.path)
            && version > CURRENT_VERSION
        {
            log::warn!(
                "refusing to overwrite state file {} written by version {} \
                 (this build writes version {}); leaving it unchanged",
                self.path.display(),
                version,
                CURRENT_VERSION
            );
            return Ok(());
        }

        let mut normalized = state.clone();
        normalized.sanitize();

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
        .unwrap_or_else(|| STATE_FILE_NAME.to_string());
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
    use crate::hardware::IqSampleFormat;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(test_name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sdr-state-{test_name}-{}-{nanos}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_state() -> State {
        let mut devices = BTreeMap::new();
        devices.insert(
            "driver=test,serial=42".to_string(),
            DeviceState {
                active: true,
                info: HardwareDeviceInfo {
                    device_type: "rtlsdr".to_string(),
                    product: Some("Nooelec NESDR SMArt".to_string()),
                    serial: Some("42".to_string()),
                },
                rx_streams: vec![RxStreamState {
                    active: true,
                    sample_rate: Some(2_400_000.0),
                    frequency: Some(100_100_000.0),
                    bandwidth: Some(2_000_000.0),
                    gains: BTreeMap::from([("LNA".to_string(), 21.0)]),
                    sample_format: Some(IqSampleFormat::I16),
                    full_scale: Some(2048.0),
                    dc_block: false,
                }],
                tx_streams: vec![TxStreamState {
                    active: true,
                    sample_rate: Some(2_400_000.0),
                    frequency: Some(100_500_000.0),
                    bandwidth: Some(2_000_000.0),
                    gains: BTreeMap::from([("AMP".to_string(), 12.0)]),
                    sample_format: Some(IqSampleFormat::I16),
                    full_scale: Some(1.0),
                }],
            },
        );
        State {
            version: CURRENT_VERSION,
            hardware: HardwareState { devices },
            viewport: ViewportState {
                frequency: Some(FrequencyViewport {
                    center: 101_500_000.0,
                    span: 1_000_000.0,
                }),
            },
            preferences: Some(Preferences {
                version: crate::preferences::CURRENT_VERSION,
                spectrogram: crate::preferences::SpectrogramPreferences {
                    target_bin_width_hz: 250.0,
                    averaging_count: 4,
                },
                processor_target_bin_width_hz: 1250.0,
                processing_batch_target_ms: 30.0,
                continuous_recording_duration_seconds: 45.0,
                transmit_buffer_size_ms: 150.0,
            }),
        }
    }

    #[test]
    fn missing_file_loads_empty_state() {
        let dir = temp_dir("missing");
        let store = StateStore::at(dir.join(STATE_FILE_NAME));
        let loaded = store.load();
        assert_eq!(loaded.status, StateLoadStatus::Missing);
        assert_eq!(loaded.state, State::default());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn save_and_load_roundtrip_hardware_settings() {
        let dir = temp_dir("roundtrip");
        let path = dir.join(STATE_FILE_NAME);
        let store = StateStore::at(&path);
        let state = sample_state();

        store.save(&state).unwrap();
        let loaded = store.load();
        assert_eq!(loaded.status, StateLoadStatus::Loaded);
        assert_eq!(loaded.state, state);

        let json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(json["version"], CURRENT_VERSION);
        assert_eq!(
            json["hardware"]["devices"]["driver=test,serial=42"]["rx_streams"][0]["sample_format"],
            "i16"
        );
        assert_eq!(
            json["preferences"]["spectrogram"]["target_bin_width_hz"],
            250.0
        );
        assert_eq!(json["preferences"]["processor_target_bin_width_hz"], 1250.0);
        assert_eq!(json["preferences"]["processing_batch_target_ms"], 30.0);
        assert_eq!(
            json["preferences"]["continuous_recording_duration_seconds"],
            45.0
        );
        assert_eq!(json["viewport"]["frequency"]["center"], 101_500_000.0);
        assert_eq!(json["viewport"]["frequency"]["span"], 1_000_000.0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn malformed_and_unsupported_files_fall_back_safely() {
        let dir = temp_dir("fallback");
        let path = dir.join(STATE_FILE_NAME);
        let store = StateStore::at(&path);

        fs::write(&path, b"not json").unwrap();
        let loaded = store.load();
        assert_eq!(loaded.status, StateLoadStatus::Malformed);
        assert_eq!(loaded.state, State::default());

        // A future version is ignored and must not be overwritten.
        let future = br#"{"version":99,"hardware":{"devices":{"future":{"active":false}}}}"#;
        fs::write(&path, future).unwrap();
        let loaded = store.load();
        assert_eq!(
            loaded.status,
            StateLoadStatus::UnsupportedVersion { found: 99 }
        );
        assert_eq!(loaded.state, State::default());
        store.save(&sample_state()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), future);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn load_sanitizes_invalid_values_and_keeps_valid_siblings() {
        let dir = temp_dir("sanitize");
        let path = dir.join(STATE_FILE_NAME);
        let json = r#"{
            "viewport": { "frequency": { "center": 0.0, "span": -1.0 } },
            "hardware": {
                "devices": {
                    "radio": {
                        "rx_streams": [{
                            "sample_rate": -1.0,
                            "frequency": 100000000.0,
                            "bandwidth": 0.0,
                            "full_scale": 0.0,
                            "gains": {"LNA": 10.0}
                        }]
                    }
                }
            }
        }"#;
        fs::write(&path, json).unwrap();
        let loaded = StateStore::at(&path).load();
        assert_eq!(loaded.status, StateLoadStatus::Loaded);
        assert_eq!(loaded.state.viewport.frequency, None);
        let stream = &loaded.state.hardware.devices["radio"].rx_streams[0];
        assert_eq!(stream.sample_rate, None);
        assert_eq!(stream.frequency, Some(100_000_000.0));
        assert_eq!(stream.bandwidth, None);
        assert_eq!(stream.full_scale, None);
        assert_eq!(stream.gains.get("LNA"), Some(&10.0));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parameter_conversion_preserves_settings_and_drops_hardware_ranges() {
        let saved = RxStreamState {
            active: false,
            sample_rate: Some(1_000_000.0),
            frequency: Some(90_000_000.0),
            bandwidth: Some(500_000.0),
            gains: BTreeMap::from([("VGA".to_string(), 12.0)]),
            sample_format: Some(IqSampleFormat::I8),
            full_scale: Some(128.0),
            dc_block: true,
        };
        let params = saved.to_params();
        assert!(!params.active);
        assert_eq!(params.sample_rate, Some(1_000_000.0));
        assert_eq!(params.frequency, Some(90_000_000.0));
        assert_eq!(params.bandwidth, Some(500_000.0));
        assert_eq!(params.gains["VGA"], 12.0);
        assert_eq!(params.sample_format, Some(IqSampleFormat::I8));
        assert_eq!(params.full_scale, Some(128.0));
        assert!(params.dc_block);
        assert_eq!(RxStreamState::from_params(&params), saved);
    }
}
