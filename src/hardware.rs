#[cfg(feature = "hardware")]
use crate::id_factory::IdFactory;
use chrono::{DateTime, Utc};
#[cfg(feature = "hardware")]
use log::{info, warn};
use num_complex::Complex;
#[cfg(feature = "hardware")]
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
#[cfg(feature = "hardware")]
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "hardware")]
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
#[cfg(feature = "hardware")]
use std::sync::{
    Weak,
    mpsc::{Receiver, SyncSender},
};
#[cfg(feature = "hardware")]
use std::thread::spawn;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::stream_chunk::StreamConsolidator;

#[cfg(feature = "hardware")]
const STREAM_MESSAGE_CAPACITY: usize = 1024;
#[cfg(feature = "hardware")]
const CONTROL_MESSAGE_CAPACITY: usize = 64;
#[cfg(feature = "hardware")]
const STREAM_READ_TIMEOUT: f64 = 0.05;
/// Period of one hardware capture chunk in seconds (200 chunks per second).
pub const STREAM_CHUNK_PERIOD: f64 = 0.005;
#[cfg(feature = "hardware")]
const SHUTDOWN_POLLING_PERIOD: f64 = 0.01;

/// Shared slot for the most recent hardware failure.
///
/// Stream worker threads cannot reach `Hardware` directly (and must not block
/// on it), so they publish failures here. `Hardware::update` drains the slot
/// into `last_error`, which frontends report through `hardware_state_json`.
#[cfg(feature = "hardware")]
type ErrorSink = Arc<Mutex<Option<String>>>;

#[cfg(feature = "hardware")]
fn report_error(sink: &ErrorSink, message: impl Into<String>) {
    let message = message.into();
    warn!("{message}");
    match sink.lock() {
        Ok(mut slot) => *slot = Some(message),
        Err(_) => warn!("hardware error slot is poisoned; dropping error"),
    }
}

// IDS //

pub type StreamId = usize;
pub type HardwareDeviceId = String;

/// Direction of one hardware stream channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamDirection {
    Rx,
    Tx,
}

impl StreamDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            StreamDirection::Rx => "rx",
            StreamDirection::Tx => "tx",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "rx" | "receive" | "in" => Some(StreamDirection::Rx),
            "tx" | "transmit" | "out" => Some(StreamDirection::Tx),
            _ => None,
        }
    }
}

#[cfg(feature = "hardware")]
type Canary = Arc<()>;
#[cfg(feature = "hardware")]
type WeakCanary = Weak<()>;

/// Thread-safe FIFO of time-domain transmit packets shared between the
/// coordinator (producer) and one hardware transmit stream worker (consumer).
#[derive(Clone, Default)]
pub struct TxBuffer {
    inner: Arc<TxBufferInner>,
}

#[derive(Default)]
struct TxBufferInner {
    queue: Mutex<VecDeque<Vec<Complex<f32>>>>,
    available: Condvar,
}

impl TxBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a packet of complex baseband samples at the hardware rate.
    pub fn push(&self, samples: Vec<Complex<f32>>) {
        if samples.is_empty() {
            return;
        }
        if let Ok(mut queue) = self.inner.queue.lock() {
            queue.push_back(samples);
            self.inner.available.notify_one();
        }
    }

    /// Remove the oldest packet if one is ready.
    pub fn try_pop(&self) -> Option<Vec<Complex<f32>>> {
        self.inner
            .queue
            .lock()
            .ok()
            .and_then(|mut queue| queue.pop_front())
    }

    /// Wait up to `timeout` for a packet to become available.
    pub fn wait(&self, timeout: Duration) -> bool {
        let Ok(queue) = self.inner.queue.lock() else {
            return false;
        };
        if !queue.is_empty() {
            return true;
        }
        let (queue, _) = self
            .inner
            .available
            .wait_timeout(queue, timeout)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        !queue.is_empty()
    }

    /// Drop every queued packet.
    pub fn clear(&self) {
        if let Ok(mut queue) = self.inner.queue.lock() {
            queue.clear();
        }
    }

    /// Number of queued packets.
    pub fn len(&self) -> usize {
        self.inner.queue.lock().map_or(0, |queue| queue.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// DESCRIPTORS //

#[derive(Clone, Debug)]
pub struct ReceiveStreamDescriptor {
    pub device_id: HardwareDeviceId,
    pub stream_index: usize,
    pub frequency: f64,
    pub sample_rate: f64,
    pub start_time: DateTime<Utc>,
    pub chunk_size: usize,
}

// RESULTS //

#[derive(Debug)]
pub struct HardwareResult {
    pub active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
}

#[derive(Debug)]
pub struct ReceiveStreamChunk {
    pub stream_id: StreamId,
    pub time: DateTime<Utc>,
    pub chunk: RawIqSamples,
}

/// One consolidated chunk delivered by a background source worker.
#[doc(hidden)]
#[derive(Debug)]
pub struct StreamChunkEvent {
    pub stream_id: StreamId,
    pub descriptor: Arc<ReceiveStreamDescriptor>,
    pub chunk: ReceiveStreamChunk,
}

/// Sink a background source uses to deliver consolidated chunks.
#[doc(hidden)]
pub type ChunkSink = Arc<dyn Fn(StreamChunkEvent) + Send + Sync>;

fn emit_chunk_events(
    sink: Option<&ChunkSink>,
    stream_id: StreamId,
    descriptor: Arc<ReceiveStreamDescriptor>,
    emitted: Vec<ReceiveStreamChunk>,
) {
    let Some(sink) = sink else {
        return;
    };
    for chunk in emitted {
        sink(StreamChunkEvent {
            stream_id,
            descriptor: Arc::clone(&descriptor),
            chunk,
        });
    }
}

fn resolved_batch_target_ms(target: &Option<Arc<AtomicU64>>) -> f64 {
    match target {
        Some(target) => f64::from_bits(target.load(Ordering::Relaxed)),
        None => crate::preferences::DEFAULT_PROCESSING_BATCH_TARGET_MS,
    }
}

use serde::{Deserialize, Serialize};

/// Complex IQ sample formats supported by the application and GPU pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IqSampleFormat {
    I8,
    I16,
    F32,
}

impl IqSampleFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            IqSampleFormat::I8 => "i8",
            IqSampleFormat::I16 => "i16",
            IqSampleFormat::F32 => "f32",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "i8" | "cs8" | "complex i8" => Some(IqSampleFormat::I8),
            "i16" | "cs16" | "complex i16" => Some(IqSampleFormat::I16),
            "f32" | "cf32" | "complex f32" => Some(IqSampleFormat::F32),
            _ => None,
        }
    }

    /// Full-scale magnitude used to normalize integer samples when the source
    /// does not report a more specific scale.
    pub fn default_full_scale(self) -> f64 {
        match self {
            IqSampleFormat::I8 => 128.0,
            IqSampleFormat::I16 => 32768.0,
            IqSampleFormat::F32 => 1.0,
        }
    }

    /// RMS noise in dB relative to full-scale amplitude added by the receive
    /// DC blocker's 1 LSB peak-to-peak uniform dither, or `None` for `f32`
    /// (which is not dithered).
    ///
    /// Uniform dither over one LSB has RMS `1 / sqrt(12)` LSB per component.
    /// `full_scale` is the active `i16` normalization divisor; `i8` always
    /// uses its fixed `128` full scale.
    pub fn dc_block_dither_rms_dbfs(self, full_scale: f64) -> Option<f64> {
        let scale = match self {
            IqSampleFormat::I8 => 128.0,
            IqSampleFormat::I16 if full_scale.is_finite() && full_scale > 0.0 => full_scale,
            IqSampleFormat::I16 => 32768.0,
            IqSampleFormat::F32 => return None,
        };
        let rms = (1.0 / 12.0f64.sqrt()) / scale;
        Some(20.0 * rms.log10())
    }

    #[cfg(feature = "hardware")]
    pub fn soapy_format(self) -> soapysdr::Format {
        match self {
            IqSampleFormat::I8 => soapysdr::Format::CS8,
            IqSampleFormat::I16 => soapysdr::Format::CS16,
            IqSampleFormat::F32 => soapysdr::Format::CF32,
        }
    }

    #[cfg(feature = "hardware")]
    pub fn from_soapy_format(format: soapysdr::Format) -> Option<Self> {
        match format {
            soapysdr::Format::CS8 => Some(IqSampleFormat::I8),
            soapysdr::Format::CS16 => Some(IqSampleFormat::I16),
            soapysdr::Format::CF32 => Some(IqSampleFormat::F32),
            _ => None,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub enum RawIqSamples {
    CS8(Box<[Complex<i8>]>),
    CF32(Box<[Complex<f32>]>),
    /// Complex 16-bit integer samples. `full_scale` normalizes each component
    /// to `[-1, 1)`; custom values support 10-bit and 12-bit data stored in
    /// i16.
    CS16 {
        samples: Box<[Complex<i16>]>,
        full_scale: f32,
    },
}

impl RawIqSamples {
    pub fn sample_format(&self) -> IqSampleFormat {
        match self {
            RawIqSamples::CS8(_) => IqSampleFormat::I8,
            RawIqSamples::CF32(_) => IqSampleFormat::F32,
            RawIqSamples::CS16 { .. } => IqSampleFormat::I16,
        }
    }

    /// Normalization full-scale for this sample storage.
    pub fn full_scale(&self) -> f64 {
        match self {
            RawIqSamples::CS8(_) => 128.0,
            RawIqSamples::CF32(_) => 1.0,
            RawIqSamples::CS16 { full_scale, .. } => f64::from(*full_scale),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            RawIqSamples::CS8(samples) => samples.len(),
            RawIqSamples::CF32(samples) => samples.len(),
            RawIqSamples::CS16 { samples, .. } => samples.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn cs16(samples: Box<[Complex<i16>]>, full_scale: f32) -> Self {
        RawIqSamples::CS16 {
            samples,
            full_scale,
        }
    }
}

impl std::fmt::Debug for RawIqSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CS8(arg0) => write!(f, "[Complex<i8>; {}]", arg0.len()),
            Self::CF32(arg0) => write!(f, "[Complex<f32>; {}]", arg0.len()),
            Self::CS16 {
                samples,
                full_scale,
            } => write!(
                f,
                "[Complex<i16>; {}] (full_scale={full_scale})",
                samples.len()
            ),
        }
    }
}

#[cfg(feature = "hardware")]
enum RxStream {
    CS8(soapysdr::RxStream<Complex<i8>>),
    CS16(soapysdr::RxStream<Complex<i16>>),
    CF32(soapysdr::RxStream<Complex<f32>>),
}

#[cfg(feature = "hardware")]
impl RxStream {
    fn activate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            RxStream::CS8(stream) => stream.activate(time_ns),
            RxStream::CS16(stream) => stream.activate(time_ns),
            RxStream::CF32(stream) => stream.activate(time_ns),
        }
    }
    fn deactivate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            RxStream::CS8(stream) => stream.deactivate(time_ns),
            RxStream::CS16(stream) => stream.deactivate(time_ns),
            RxStream::CF32(stream) => stream.deactivate(time_ns),
        }
    }
    fn read(
        &mut self,
        buffer: &mut RawIqSamples,
        buffer_start: usize,
        timeout_us: i64,
    ) -> Result<usize, soapysdr::Error> {
        match (self, buffer) {
            (RxStream::CS8(stream), RawIqSamples::CS8(buffer)) => {
                stream.read(&mut [&mut buffer[buffer_start..]], timeout_us)
            }
            (RxStream::CS16(stream), RawIqSamples::CS16 { samples, .. }) => {
                stream.read(&mut [&mut samples[buffer_start..]], timeout_us)
            }
            (RxStream::CF32(stream), RawIqSamples::CF32(buffer)) => {
                stream.read(&mut [&mut buffer[buffer_start..]], timeout_us)
            }
            _ => panic!("Stream format does not match buffer format"),
        }
    }
    fn create_buffer(&self, size: usize, full_scale: f32) -> RawIqSamples {
        match self {
            RxStream::CS8(_) => RawIqSamples::CS8(vec![Complex::ZERO; size].into_boxed_slice()),
            RxStream::CS16(_) => RawIqSamples::cs16(
                vec![Complex::new(0i16, 0i16); size].into_boxed_slice(),
                full_scale,
            ),
            RxStream::CF32(_) => RawIqSamples::CF32(vec![Complex::ZERO; size].into_boxed_slice()),
        }
    }
}

// PARAMS //

#[derive(Clone, Debug, PartialEq)]
pub struct HardwareParams {
    pub devices: HashMap<HardwareDeviceId, HardwareDeviceParams>,
    pub enumerate: bool,
}

impl Default for HardwareParams {
    fn default() -> Self {
        Self {
            devices: Default::default(),
            enumerate: true,
        }
    }
}

/// Runtime-reported state for a hardware capture device.
///
/// The requested `active` flag is tracked separately on
/// [`HardwareDeviceParams`]. A device is initializing when `active` is true and
/// `state` is [`HardwareDeviceState::Inactive`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareDeviceState {
    #[default]
    Inactive,
    Active,
    Error(String),
}

/// Runtime-reported lifecycle state for one hardware stream.
///
/// The requested parameters live separately on
/// [`HardwareDeviceRxStreamParams`] and [`HardwareDeviceTxStreamParams`]. A
/// stream is initializing when `active` is true and `state` is
/// [`HardwareStreamState::Inactive`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareStreamState {
    #[default]
    Inactive,
    Active,
    Error(String),
}

/// Hardware capabilities and normalized metadata reported by a stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamCapabilities {
    pub sample_rate_min: f64,
    pub sample_rate_max: f64,
    pub frequency_min: f64,
    pub frequency_max: f64,
    pub bandwidth_min: f64,
    pub bandwidth_max: f64,
    /// Native transport format reported by the device.
    pub native_sample_format: Option<IqSampleFormat>,
    /// Native full-scale reported by the device.
    pub native_full_scale: Option<f64>,
    /// Formats the device reports as available.
    pub available_sample_formats: Vec<IqSampleFormat>,
    /// Per-gain adjustment ranges reported by the device.
    pub gains: BTreeMap<String, GainRange>,
}

/// Runtime-reported status for one hardware stream.
///
/// Capabilities are cached across reconfiguration so the UI can continue to
/// render controls from the requested parameters while a change is applied.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HardwareStreamRuntime {
    pub state: HardwareStreamState,
    pub capabilities: Option<StreamCapabilities>,
    /// True while a requested stream restart is being applied.
    pub reconfiguring: bool,
}

/// Inclusive adjustment range for one hardware gain element.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GainRange {
    pub min: f64,
    pub max: f64,
}

/// Descriptive identity of a radio device.
///
/// Identity fields support tiered matching between saved state and enumerated
/// devices (device type, then device type and product, then serial) and
/// minimal unambiguous display names.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareDeviceInfo {
    /// Device type / driver key reported by the source, e.g. `rtlsdr`.
    pub device_type: String,
    /// Product name reported by the source, if available.
    pub product: Option<String>,
    /// Device serial number reported by the source, if available.
    pub serial: Option<String>,
}

impl HardwareDeviceInfo {
    pub fn synthetic() -> Self {
        Self {
            device_type: "synthetic".to_string(),
            product: None,
            serial: None,
        }
    }

    /// Human-readable device type label, e.g. `RTL-SDR`.
    pub fn type_label(&self) -> String {
        device_type_label(&self.device_type)
    }
}

/// A normalized device type key used for matching and grouping devices.
fn normalized_device_type(device_type: &str) -> String {
    device_type
        .chars()
        .filter(|character| !matches!(character, '-' | '_' | ' '))
        .flat_map(char::to_lowercase)
        .collect()
}

fn same_device_type(a: &HardwareDeviceInfo, b: &HardwareDeviceInfo) -> bool {
    normalized_device_type(&a.device_type) == normalized_device_type(&b.device_type)
}

fn same_device_product(a: &HardwareDeviceInfo, b: &HardwareDeviceInfo) -> bool {
    same_device_type(a, b) && a.product == b.product
}

/// Human-readable label for a device type key.
pub fn device_type_label(device_type: &str) -> String {
    let trimmed = device_type.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    match normalized_device_type(trimmed).as_str() {
        "rtlsdr" => "RTL-SDR".to_string(),
        "hackrf" => "HackRF".to_string(),
        "airspy" => "Airspy".to_string(),
        "airspyhf" => "Airspy HF".to_string(),
        "lime" | "limesdr" => "LimeSDR".to_string(),
        "sdrplay" => "SDRplay".to_string(),
        "uhd" | "usrp" => "USRP".to_string(),
        "plutosdr" | "pluto" => "PlutoSDR".to_string(),
        "synthetic" => "Synthetic".to_string(),
        _ => {
            let mut characters = trimmed.chars();
            match characters.next() {
                Some(first) => first.to_uppercase().chain(characters).collect(),
                None => String::new(),
            }
        }
    }
}

#[cfg(any(feature = "hardware", test))]
fn device_info_from_fields(
    driver: Option<&str>,
    manufacturer: Option<&str>,
    product: Option<&str>,
    label: Option<&str>,
    serial: Option<&str>,
) -> HardwareDeviceInfo {
    let non_empty = |value: Option<&str>| {
        value
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    };
    let device_type = non_empty(driver).unwrap_or_default();
    let manufacturer = non_empty(manufacturer);
    let product = non_empty(product).or_else(|| non_empty(label));
    let product = match (manufacturer, product) {
        (Some(manufacturer), Some(product))
            if !product
                .to_ascii_lowercase()
                .starts_with(&manufacturer.to_ascii_lowercase()) =>
        {
            Some(format!("{manufacturer} {product}"))
        }
        (_, Some(product)) => Some(product),
        _ => None,
    };
    HardwareDeviceInfo {
        device_type,
        product,
        serial: non_empty(serial),
    }
}

#[cfg(feature = "hardware")]
impl HardwareDeviceInfo {
    fn from_soapy_args(args: &soapysdr::Args) -> Self {
        device_info_from_fields(
            args.get("driver"),
            args.get("manufacturer"),
            args.get("product"),
            args.get("label"),
            args.get("serial"),
        )
    }
}

/// Minimal unambiguous display name for one device among `live`.
pub fn minimal_device_name(
    id: &str,
    info: &HardwareDeviceInfo,
    live: &[(HardwareDeviceId, HardwareDeviceInfo)],
) -> String {
    let type_label = info.type_label();
    let has_type_label = !type_label.is_empty();
    let type_fallback = if has_type_label {
        type_label
    } else {
        id.to_string()
    };
    let type_count = live
        .iter()
        .filter(|(_, other)| same_device_type(other, info))
        .count();
    if type_count <= 1 {
        return type_fallback;
    }

    let base = info
        .product
        .as_deref()
        .filter(|product| !product.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| type_fallback.clone());
    let product_count = live
        .iter()
        .filter(|(_, other)| same_device_product(other, info))
        .count();
    if product_count == 1 {
        return base;
    }

    if let Some(serial) = info.serial.as_deref().filter(|serial| !serial.is_empty()) {
        let characters: Vec<char> = serial.chars().collect();
        for length in 1..=characters.len() {
            let suffix: String = characters[characters.len() - length..].iter().collect();
            let unique = live.iter().all(|(other_id, other)| {
                other_id == id
                    || !same_device_product(other, info)
                    || other
                        .serial
                        .as_deref()
                        .is_none_or(|other_serial| !other_serial.ends_with(&suffix))
            });
            if unique {
                return format!("{base} ({suffix})");
            }
        }
    }

    if info.product.is_none() && !has_type_label {
        id.to_string()
    } else {
        format!("{base} ({id})")
    }
}

/// Compute minimal unambiguous display names for all live devices.
pub fn minimal_device_names(
    devices: &HashMap<HardwareDeviceId, HardwareDeviceParams>,
) -> HashMap<HardwareDeviceId, String> {
    let live: Vec<_> = devices
        .iter()
        .map(|(id, device)| (id.clone(), device.info.clone()))
        .collect();
    live.iter()
        .map(|(id, info)| (id.clone(), minimal_device_name(id, info, &live)))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceMatchTier {
    Type,
    Product,
    Serial,
}

fn device_identity_matches(
    a: &HardwareDeviceInfo,
    b: &HardwareDeviceInfo,
    tier: DeviceMatchTier,
) -> bool {
    if !same_device_type(a, b) {
        return false;
    }
    match tier {
        DeviceMatchTier::Type => true,
        DeviceMatchTier::Product => a.product == b.product,
        DeviceMatchTier::Serial => a.product == b.product && a.serial == b.serial,
    }
}

fn device_keys_unique(
    devices: &[(HardwareDeviceId, HardwareDeviceInfo)],
    tier: DeviceMatchTier,
) -> bool {
    for (index, (_, a)) in devices.iter().enumerate() {
        for (_, b) in &devices[index + 1..] {
            if device_identity_matches(a, b, tier) {
                return false;
            }
        }
    }
    true
}

/// Match live enumerated devices to saved devices using the lowest tier at
/// which both sets are unambiguous.
///
/// The result maps each matched live device ID to its saved state ID.
pub fn match_saved_device_ids(
    live: &[(HardwareDeviceId, HardwareDeviceInfo)],
    saved: &[(HardwareDeviceId, HardwareDeviceInfo)],
) -> HashMap<HardwareDeviceId, HardwareDeviceId> {
    let mut matches = HashMap::new();
    let tier = [
        DeviceMatchTier::Type,
        DeviceMatchTier::Product,
        DeviceMatchTier::Serial,
    ]
    .into_iter()
    .find(|tier| device_keys_unique(live, *tier) && device_keys_unique(saved, *tier));

    if let Some(tier) = tier {
        for (live_id, live_info) in live {
            if let Some((saved_id, _)) = saved
                .iter()
                .find(|(_, saved_info)| device_identity_matches(live_info, saved_info, tier))
            {
                matches.insert(live_id.clone(), saved_id.clone());
            }
        }
    }

    // Preserve exact-ID associations for legacy or sparse identities.
    let mut used_saved: BTreeSet<HardwareDeviceId> = matches.values().cloned().collect();
    for (live_id, _) in live {
        if matches.contains_key(live_id) {
            continue;
        }
        if saved.iter().any(|(saved_id, _)| saved_id == live_id) && !used_saved.contains(live_id) {
            matches.insert(live_id.clone(), live_id.clone());
            used_saved.insert(live_id.clone());
        }
    }
    matches
}

#[derive(Clone, Debug, PartialEq)]
pub struct HardwareDeviceParams {
    /// Requested active state.
    pub active: bool,
    /// Runtime-reported state.
    pub state: HardwareDeviceState,
    /// Identity reported by the source.
    pub info: HardwareDeviceInfo,
    pub rx_streams: Vec<HardwareDeviceRxStreamParams>,
    pub tx_streams: Vec<HardwareDeviceTxStreamParams>,
}

impl Default for HardwareDeviceParams {
    fn default() -> Self {
        Self {
            active: true,
            state: HardwareDeviceState::Inactive,
            info: HardwareDeviceInfo::default(),
            rx_streams: Default::default(),
            tx_streams: Default::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HardwareDeviceRxStreamParams {
    /// Requested active state.
    pub active: bool,
    /// Requested stream tuning and format settings.
    pub sample_rate: Option<f64>,
    pub frequency: Option<f64>,
    pub bandwidth: Option<f64>,
    /// Requested gain values by element name.
    pub gains: BTreeMap<String, f64>,
    /// Selected stream sample format. `None` before the device reports its
    /// native format; after that it names the active choice.
    pub sample_format: Option<IqSampleFormat>,
    /// Full-scale normalization for the selected integer format. `None`
    /// selects the native full-scale (when the native format is selected) or
    /// the format default.
    pub full_scale: Option<f64>,
    /// Whether captured chunks remove their tracked DC offset on the GPU.
    pub dc_block: bool,
    /// Runtime-reported lifecycle, capabilities, and reconfiguration status.
    pub runtime: HardwareStreamRuntime,
}

impl Default for HardwareDeviceRxStreamParams {
    fn default() -> Self {
        Self {
            active: true,
            sample_rate: None,
            frequency: None,
            bandwidth: None,
            gains: Default::default(),
            sample_format: None,
            full_scale: None,
            dc_block: false,
            runtime: HardwareStreamRuntime::default(),
        }
    }
}

impl HardwareDeviceRxStreamParams {
    /// Cached hardware capabilities reported by the stream, if the device has
    /// been opened.
    pub fn capabilities(&self) -> Option<&StreamCapabilities> {
        self.runtime.capabilities.as_ref()
    }
}

/// Full-scale normalization for a selected stream format.
pub fn effective_full_scale(
    selected: IqSampleFormat,
    full_scale: Option<f64>,
    native_format: Option<IqSampleFormat>,
    native_full_scale: Option<f64>,
) -> f64 {
    if let Some(value) = full_scale
        && value.is_finite()
        && value > 0.0
    {
        return value;
    }
    if native_format == Some(selected)
        && let Some(value) = native_full_scale
        && value.is_finite()
        && value > 0.0
    {
        return value;
    }
    selected.default_full_scale()
}

/// Requested and runtime-reported parameters for one hardware transmit stream.
///
/// Transmit streams mirror receive stream configuration. An active transmit
/// stream owns a dedicated worker thread that writes queued TX packets to the
/// device and deactivates the hardware stream when the buffer is empty.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareDeviceTxStreamParams {
    /// Requested active state.
    pub active: bool,
    /// Requested stream tuning and format settings.
    pub sample_rate: Option<f64>,
    pub frequency: Option<f64>,
    pub bandwidth: Option<f64>,
    /// Requested gain values by element name.
    pub gains: BTreeMap<String, f64>,
    /// Selected stream sample format.
    pub sample_format: Option<IqSampleFormat>,
    /// Full-scale normalization for the selected integer format.
    pub full_scale: Option<f64>,
    /// Runtime-reported lifecycle, capabilities, and reconfiguration status.
    pub runtime: HardwareStreamRuntime,
}

impl Default for HardwareDeviceTxStreamParams {
    fn default() -> Self {
        Self {
            active: false,
            sample_rate: None,
            frequency: None,
            bandwidth: None,
            gains: Default::default(),
            sample_format: None,
            full_scale: None,
            runtime: HardwareStreamRuntime::default(),
        }
    }
}

impl HardwareDeviceTxStreamParams {
    /// Cached hardware capabilities reported by the stream, if the device has
    /// been opened.
    pub fn capabilities(&self) -> Option<&StreamCapabilities> {
        self.runtime.capabilities.as_ref()
    }
}

// HARDWARE //

/// Latest state published by the coordinator for the core's
/// hardware-parameter mirror.
#[derive(Clone, Debug)]
pub struct HardwareStatus {
    /// Revision of the `HardwareParams` snapshot this status reflects.
    pub revision: u64,
    /// Parameters after the source applied and normalized them.
    pub params: HardwareParams,
    /// Streams currently active at the source.
    pub active_streams: Vec<(StreamId, Arc<ReceiveStreamDescriptor>)>,
    /// Most recent source failure, if any.
    pub last_error: Option<String>,
}

impl Default for HardwareStatus {
    fn default() -> Self {
        Self {
            revision: 0,
            params: HardwareParams::default(),
            active_streams: Vec::new(),
            last_error: None,
        }
    }
}

/// A source of IQ chunks that the core can poll every tick.
///
/// `Hardware` is the SoapySDR-backed implementation. `SyntheticSource` is a
/// deterministic replacement for headless tests; both feed the same document
/// recording path, so the core does not depend on a radio being present.
pub trait SignalSource: Send {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult;

    /// Stop capture and release resources. Consumes the source so a failed
    /// or missing device cannot be polled again.
    fn shutdown(self: Box<Self>);

    /// The last error reported by the source, if any. Hardware failures are
    /// reported through this instead of panicking.
    fn last_error(&self) -> Option<String> {
        None
    }

    /// Install the sink that background workers use to deliver chunks.
    #[doc(hidden)]
    fn set_chunk_sink(&mut self, _sink: ChunkSink) {}

    /// Install the processing batch target used for re-chunking.
    #[doc(hidden)]
    fn set_batch_target_ms(&mut self, _target: Arc<AtomicU64>) {}

    /// Push a complex baseband packet to an active transmit stream's buffer.
    /// Returns true when the packet was accepted.
    #[doc(hidden)]
    fn push_tx_packet(
        &mut self,
        _device_id: &HardwareDeviceId,
        _stream_index: usize,
        _samples: Vec<Complex<f32>>,
    ) -> bool {
        false
    }

    /// Discard queued transmit packets for all streams.
    #[doc(hidden)]
    fn clear_tx_buffers(&mut self) {}
}

#[cfg(feature = "hardware")]
pub struct Hardware {
    devices: HashMap<HardwareDeviceId, HardwareDevice>,
    receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    receive_stream_receiver: Receiver<ReceiveStreamOutputMessage>,
    receive_stream_id_factory: Arc<Mutex<IdFactory>>,
    active_receive_streams: BTreeMap<StreamId, (Arc<ReceiveStreamDescriptor>, WeakCanary)>,
    last_error: Option<String>,
    error_sink: ErrorSink,
    chunk_sink: Option<ChunkSink>,
    batch_target_ms: Option<Arc<AtomicU64>>,
}

#[cfg(feature = "hardware")]
impl Hardware {
    pub fn new() -> Self {
        let (receive_stream_sender, receive_stream_receiver) =
            mpsc::sync_channel(STREAM_MESSAGE_CAPACITY);
        Hardware {
            devices: Default::default(),
            receive_stream_sender,
            receive_stream_receiver,
            receive_stream_id_factory: Arc::new(Mutex::new(IdFactory::default())),
            active_receive_streams: BTreeMap::new(),
            last_error: None,
            error_sink: Arc::new(Mutex::new(None)),
            chunk_sink: None,
            batch_target_ms: None,
        }
    }

    pub fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        if params.enumerate {
            self.devices
                .retain(|_, d| matches!(d.active, HardwareState::Active(_)));

            match soapysdr::enumerate("") {
                Ok(enumerated_devices) => {
                    self.last_error = None;
                    if let Ok(mut slot) = self.error_sink.lock() {
                        *slot = None;
                    }
                    for enumerated_args in enumerated_devices {
                        let enumerated_id = format!("{}", enumerated_args);
                        if self.devices.contains_key(&enumerated_id) {
                            continue;
                        }
                        self.devices.insert(
                            enumerated_id.clone(),
                            HardwareDevice::new(
                                enumerated_id,
                                enumerated_args,
                                self.receive_stream_sender.clone(),
                                self.receive_stream_id_factory.clone(),
                                self.error_sink.clone(),
                                self.chunk_sink.clone(),
                                self.batch_target_ms.clone(),
                            ),
                        );
                    }
                }
                Err(error) => {
                    // Headless hosts commonly have no SoapySDR installation;
                    // report it and carry on rather than taking down the app.
                    report_error(
                        &self.error_sink,
                        format!("hardware enumerate failed: {error}"),
                    );
                }
            }
            params.enumerate = false;
        }

        // Remove any devices from params that are not present
        params.devices.retain(|id, _| self.devices.contains_key(id));

        // Insert devices that are present but missing from params
        for (id, _) in self.devices.iter() {
            if let Entry::Vacant(e) = params.devices.entry(id.to_string()) {
                e.insert(Default::default());
            }
        }

        // Close out any streams whose canaries have died before applying
        // readiness updates from newly started workers.
        let mut stopped_streams = Vec::new();
        self.active_receive_streams
            .retain(|_, (descriptor, canary)| {
                let alive = canary.upgrade().is_some();
                if !alive {
                    stopped_streams.push((descriptor.device_id.clone(), descriptor.stream_index));
                }
                alive
            });
        for (device_id, stream_index) in stopped_streams {
            if let Some(device) = self.devices.get_mut(&device_id) {
                device.mark_stream_stopped(stream_index);
            }
        }

        // Track new stream descriptors and mark matching streams ready.
        let messages: Vec<_> = self.receive_stream_receiver.try_iter().collect();
        for msg in messages {
            match msg {
                ReceiveStreamOutputMessage::NewStream {
                    stream_id,
                    descriptor,
                    canary,
                } => {
                    let descriptor = Arc::new(descriptor);
                    if let Some(device) = self.devices.get_mut(&descriptor.device_id) {
                        device.mark_stream_ready(descriptor.stream_index, &descriptor);
                    }
                    self.active_receive_streams
                        .insert(stream_id, (descriptor, canary));
                }
            }
        }

        // Call update on each device
        for (id, device_params) in params.devices.iter_mut() {
            if let Some(device) = self.devices.get_mut(id) {
                device_params.info = device.info.clone();
                device.update(device_params);
            }
        }

        // Publish failures recorded by device and stream threads.
        if let Ok(mut slot) = self.error_sink.lock() {
            if let Some(message) = slot.take() {
                self.last_error = Some(message);
            }
        }

        // Remove canary field when returning the result
        let active_streams: Vec<_> = self
            .active_receive_streams
            .iter()
            .map(|(stream_id, (descriptor, _canary))| (*stream_id, descriptor.clone()))
            .collect();

        HardwareResult { active_streams }
    }

    /// Enqueue a complex baseband packet for an active TX stream worker.
    pub fn push_tx_packet(
        &mut self,
        device_id: &HardwareDeviceId,
        stream_index: usize,
        samples: Vec<Complex<f32>>,
    ) -> bool {
        let Some(device) = self.devices.get_mut(device_id) else {
            return false;
        };
        let HardwareState::Active(active) = &mut device.active else {
            return false;
        };
        let Some(stream) = active.tx_streams.get_mut(stream_index) else {
            return false;
        };
        let Some(worker) = &stream.worker else {
            return false;
        };
        worker.buffer.push(samples);
        true
    }

    /// Discard all queued TX packets; idle TX workers deactivate their
    /// hardware streams until new packets arrive.
    pub fn clear_tx_buffers(&mut self) {
        for device in self.devices.values() {
            if let HardwareState::Active(active) = &device.active {
                for stream in &active.tx_streams {
                    if let Some(worker) = &stream.worker {
                        worker.buffer.clear();
                    }
                }
            }
        }
    }

    pub fn shutdown(mut self) {
        let polling_period = std::time::Duration::from_secs_f64(SHUTDOWN_POLLING_PERIOD);
        for device in self.devices.values_mut() {
            device.request_shutdown();
        }
        let mut params = HardwareParams {
            enumerate: false,
            ..Default::default()
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !self
            .devices
            .values()
            .all(|device| matches!(device.active, HardwareState::Inactive))
        {
            self.update(&mut params);
            if self
                .devices
                .values()
                .all(|device| matches!(device.active, HardwareState::Inactive))
            {
                break;
            }
            if std::time::Instant::now() >= deadline {
                log::warn!("hardware shutdown timed out waiting for stream workers");
                break;
            }
            thread::sleep(polling_period);
        }
    }
}

#[cfg(feature = "hardware")]
impl SignalSource for Hardware {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        Hardware::update(self, params)
    }

    fn shutdown(self: Box<Self>) {
        (*self).shutdown();
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn set_chunk_sink(&mut self, sink: ChunkSink) {
        self.chunk_sink = Some(sink);
    }

    fn set_batch_target_ms(&mut self, target: Arc<AtomicU64>) {
        self.batch_target_ms = Some(target);
    }

    fn push_tx_packet(
        &mut self,
        device_id: &HardwareDeviceId,
        stream_index: usize,
        samples: Vec<Complex<f32>>,
    ) -> bool {
        Hardware::push_tx_packet(self, device_id, stream_index, samples)
    }

    fn clear_tx_buffers(&mut self) {
        Hardware::clear_tx_buffers(self);
    }
}

/// A deterministic, file-free IQ source for headless tests and for running the
/// core without a radio. It presents one 2.4 MSPS receive stream centered at
/// 100 MHz.
///
/// `new` paces raw chunks at `chunk_size / sample_rate` and `realtime` tracks
/// elapsed wall-clock time, so a recording's clip duration matches the
/// requested duration even though no radio is present. Raw samples are
/// consolidated to the processing batch target and delivered through the
/// installed chunk sink by a source worker thread when the runtime attaches.
pub struct SyntheticSource {
    stream_id: StreamId,
    descriptor: Arc<ReceiveStreamDescriptor>,
    started_at: DateTime<Utc>,
    chunk_size: usize,
    active: bool,
    realtime: bool,
    frequency: f64,
    sample_rate: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    chunk_sink: Option<ChunkSink>,
    batch_target_ms: Option<Arc<AtomicU64>>,
    worker: Option<SyntheticWorker>,
    tx_buffer: TxBuffer,
    tx_output: Arc<Mutex<Vec<Complex<f32>>>>,
    tx_active: bool,
    tx_worker: Option<SyntheticTxWorker>,
}

struct SyntheticTxWorker {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for SyntheticTxWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

struct SyntheticWorker {
    stop: Arc<AtomicBool>,
    shared: Arc<Mutex<SyntheticWorkerShared>>,
    join: Option<JoinHandle<()>>,
}

impl Drop for SyntheticWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

struct SyntheticWorkerShared {
    frequency: f64,
    sample_rate: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    active: bool,
    base_chunk_size: usize,
    realtime: bool,
    batch_target_ms: Option<Arc<AtomicU64>>,
    chunk_sink: Option<ChunkSink>,
}

impl SyntheticWorkerShared {
    fn snapshot(&self) -> SyntheticConfig {
        SyntheticConfig {
            frequency: self.frequency,
            sample_rate: self.sample_rate,
            sample_format: self.sample_format,
            full_scale: self.full_scale,
            active: self.active,
            base_chunk_size: self.base_chunk_size,
            realtime: self.realtime,
            batch_target_ms: self.batch_target_ms.clone(),
            chunk_sink: self.chunk_sink.clone(),
        }
    }
}

struct SyntheticConfig {
    frequency: f64,
    sample_rate: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    active: bool,
    base_chunk_size: usize,
    realtime: bool,
    batch_target_ms: Option<Arc<AtomicU64>>,
    chunk_sink: Option<ChunkSink>,
}

impl SyntheticConfig {
    fn target_ms(&self) -> f64 {
        resolved_batch_target_ms(&self.batch_target_ms)
    }

    fn raw_chunk_size(&self) -> usize {
        if self.realtime {
            (self.sample_rate * SyntheticSource::REALTIME_CHUNK_PERIOD)
                .round()
                .max(1.0) as usize
        } else {
            self.base_chunk_size.max(1)
        }
    }

    fn descriptor(&self, started_at: DateTime<Utc>) -> Arc<ReceiveStreamDescriptor> {
        Arc::new(ReceiveStreamDescriptor {
            device_id: SyntheticSource::DEVICE_ID.to_string(),
            stream_index: 0,
            frequency: self.frequency,
            sample_rate: self.sample_rate,
            start_time: started_at,
            chunk_size: self.raw_chunk_size(),
        })
    }
}

fn make_synthetic_chunk(
    sample_index: &mut usize,
    config: &SyntheticConfig,
    stream_id: StreamId,
    time: DateTime<Utc>,
) -> ReceiveStreamChunk {
    let chunk_size = config.raw_chunk_size();
    let tone = |i: usize| {
        let phase = (*sample_index + i) as f32 * 0.01;
        (0.5 * phase.sin(), 0.5 * phase.cos())
    };
    let chunk = match config.sample_format {
        IqSampleFormat::I8 => {
            let samples: Box<[Complex<i8>]> = (0..chunk_size)
                .map(|i| {
                    let (re, im) = tone(i);
                    Complex::new(
                        (re * 128.0).round().clamp(-128.0, 127.0) as i8,
                        (im * 128.0).round().clamp(-128.0, 127.0) as i8,
                    )
                })
                .collect();
            RawIqSamples::CS8(samples)
        }
        IqSampleFormat::I16 => {
            let scale = config.full_scale;
            let samples: Box<[Complex<i16>]> = (0..chunk_size)
                .map(|i| {
                    let (re, im) = tone(i);
                    Complex::new(
                        (f64::from(re) * scale).round().clamp(-32768.0, 32767.0) as i16,
                        (f64::from(im) * scale).round().clamp(-32768.0, 32767.0) as i16,
                    )
                })
                .collect();
            RawIqSamples::cs16(samples, scale as f32)
        }
        IqSampleFormat::F32 => {
            let samples: Box<[Complex<f32>]> = (0..chunk_size)
                .map(|i| {
                    let (re, im) = tone(i);
                    Complex::new(re, im)
                })
                .collect();
            RawIqSamples::CF32(samples)
        }
    };
    *sample_index += chunk_size;
    ReceiveStreamChunk {
        stream_id,
        time,
        chunk,
    }
}

fn synthetic_worker_loop(
    shared: Arc<Mutex<SyntheticWorkerShared>>,
    stop: Arc<AtomicBool>,
    stream_id: StreamId,
    started_at: DateTime<Utc>,
) {
    let mut sample_index = 0usize;
    let mut last_update = Utc::now();
    let mut pending_seconds = 0.0f64;
    let mut consolidator: Option<StreamConsolidator> = None;
    let mut next_poll = Instant::now();

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let now = Instant::now();
        if now < next_poll {
            std::thread::sleep(next_poll - now);
            continue;
        }
        let config = match shared.lock() {
            Ok(shared) => shared.snapshot(),
            Err(_) => break,
        };
        if !config.active {
            last_update = Utc::now();
            pending_seconds = 0.0;
            consolidator = None;
            next_poll = Instant::now() + Duration::from_millis(5);
            continue;
        }
        let target_ms = config.target_ms();
        let descriptor = config.descriptor(started_at);
        let consolidator = consolidator
            .get_or_insert_with(|| StreamConsolidator::new(Arc::clone(&descriptor), target_ms));
        consolidator.update_descriptor(Arc::clone(&descriptor), target_ms);
        let raw_chunks = if config.realtime {
            let now = Utc::now();
            let elapsed = now
                .signed_duration_since(last_update)
                .as_seconds_f64()
                .max(0.0);
            last_update = now;
            pending_seconds += elapsed;
            let chunk_size = config.raw_chunk_size();
            let period = chunk_size as f64 / config.sample_rate.max(1.0);
            let mut count = (pending_seconds / period).floor() as usize;
            if sample_index == 0 && count == 0 {
                count = 1;
            }
            count = count.min(SyntheticSource::MAX_REALTIME_BURST);
            pending_seconds = (pending_seconds - count as f64 * period).max(0.0);
            (0..count)
                .map(|_| make_synthetic_chunk(&mut sample_index, &config, stream_id, now))
                .collect()
        } else {
            let elapsed_ns =
                (sample_index as f64 * 1e9 / config.sample_rate.max(1.0)).round() as i64;
            let time = started_at + chrono::Duration::nanoseconds(elapsed_ns);
            vec![make_synthetic_chunk(
                &mut sample_index,
                &config,
                stream_id,
                time,
            )]
        };
        if !raw_chunks.is_empty() {
            let mut emitted = Vec::new();
            for raw_chunk in raw_chunks {
                consolidator.push(raw_chunk, &mut emitted);
            }
            emit_chunk_events(
                config.chunk_sink.as_ref(),
                stream_id,
                consolidator.descriptor(),
                emitted,
            );
        }
        let raw_period =
            Duration::from_secs_f64(config.raw_chunk_size() as f64 / config.sample_rate.max(1.0));
        next_poll = Instant::now()
            + raw_period
                .min(Duration::from_millis(5))
                .max(Duration::from_micros(50));
    }
}

/// Capabilities reported by the synthetic source and sink streams.
fn synthetic_stream_capabilities() -> StreamCapabilities {
    StreamCapabilities {
        // Wide ranges so agents and tests can retune without a radio.
        sample_rate_min: 1.0,
        sample_rate_max: 100_000_000.0,
        frequency_min: 0.0,
        frequency_max: 6_000_000_000.0,
        bandwidth_min: 1.0,
        bandwidth_max: 100_000_000.0,
        native_sample_format: Some(IqSampleFormat::F32),
        native_full_scale: Some(1.0),
        available_sample_formats: vec![
            IqSampleFormat::I8,
            IqSampleFormat::I16,
            IqSampleFormat::F32,
        ],
        gains: BTreeMap::from([
            (
                "AMP".to_string(),
                GainRange {
                    min: 0.0,
                    max: 40.0,
                },
            ),
            (
                "LNA".to_string(),
                GainRange {
                    min: 0.0,
                    max: 40.0,
                },
            ),
            (
                "VGA".to_string(),
                GainRange {
                    min: 0.0,
                    max: 40.0,
                },
            ),
        ]),
    }
}

impl SyntheticSource {
    pub const DEVICE_ID: &'static str = "synthetic-0";
    pub const SAMPLE_RATE: f64 = 2_400_000.0;
    pub const FREQUENCY: f64 = 100_000_000.0;
    /// Chunk period used by `realtime`, matching the hardware chunk period.
    const REALTIME_CHUNK_PERIOD: f64 = 0.005;
    /// Cap catch-up bursts after a long pause.
    const MAX_REALTIME_BURST: usize = 200;

    pub fn new(chunk_size: usize) -> Self {
        Self::with_chunk_size(chunk_size, false)
    }

    /// A source whose chunks track wall-clock time. Used by the recording
    /// duration tests and by `sdr-cli --source synthetic` when a `record-for`
    /// command is present.
    pub fn realtime() -> Self {
        let chunk_size = (Self::SAMPLE_RATE * Self::REALTIME_CHUNK_PERIOD).round() as usize;
        Self::with_chunk_size(chunk_size, true)
    }

    fn with_chunk_size(chunk_size: usize, realtime: bool) -> Self {
        let chunk_size = chunk_size.max(1);
        let started_at = Utc::now();
        let descriptor = Arc::new(ReceiveStreamDescriptor {
            device_id: Self::DEVICE_ID.to_string(),
            stream_index: 0,
            frequency: Self::FREQUENCY,
            sample_rate: Self::SAMPLE_RATE,
            start_time: started_at,
            chunk_size,
        });
        SyntheticSource {
            stream_id: 1,
            descriptor,
            started_at,
            chunk_size,
            active: true,
            realtime,
            frequency: Self::FREQUENCY,
            sample_rate: Self::SAMPLE_RATE,
            sample_format: IqSampleFormat::F32,
            full_scale: 1.0,
            chunk_sink: None,
            batch_target_ms: None,
            worker: None,
            tx_buffer: TxBuffer::new(),
            tx_output: Arc::new(Mutex::new(Vec::new())),
            tx_active: false,
            tx_worker: None,
        }
    }

    fn ensure_tx_worker(&mut self) {
        if self.tx_worker.is_some() {
            return;
        }
        let buffer = self.tx_buffer.clone();
        let output = Arc::clone(&self.tx_output);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let join = thread::Builder::new()
            .name("sdr-synthetic-tx".to_string())
            .spawn(move || {
                while !worker_stop.load(Ordering::Relaxed) {
                    if let Some(packet) = buffer.try_pop() {
                        if let Ok(mut output) = output.lock() {
                            output.extend(packet);
                        }
                        continue;
                    }
                    buffer.wait(Duration::from_millis(10));
                }
            })
            .ok();
        self.tx_worker = Some(SyntheticTxWorker { stop, join });
    }

    /// Shared log of complex samples consumed by the synthetic TX worker.
    /// Useful for headless tests that need to observe transmitted packets.
    #[doc(hidden)]
    pub fn tx_output_handle(&self) -> Arc<Mutex<Vec<Complex<f32>>>> {
        Arc::clone(&self.tx_output)
    }

    fn ensure_params(&self, params: &mut HardwareParams) {
        params.enumerate = false;
        let device = params
            .devices
            .entry(Self::DEVICE_ID.to_string())
            .or_default();
        device.info = HardwareDeviceInfo::synthetic();
        if device.rx_streams.is_empty() {
            let mut stream = HardwareDeviceRxStreamParams {
                sample_rate: Some(self.sample_rate),
                frequency: Some(self.frequency),
                bandwidth: Some(self.sample_rate),
                sample_format: Some(IqSampleFormat::F32),
                full_scale: Some(1.0),
                gains: BTreeMap::from([
                    ("AMP".to_string(), 0.0),
                    ("LNA".to_string(), 16.0),
                    ("VGA".to_string(), 20.0),
                ]),
                ..Default::default()
            };
            stream.active = true;
            device.rx_streams.push(stream);
        }
        if device.tx_streams.is_empty() {
            device.tx_streams.push(HardwareDeviceTxStreamParams {
                sample_rate: Some(self.sample_rate),
                frequency: Some(self.frequency),
                bandwidth: Some(self.sample_rate),
                sample_format: Some(IqSampleFormat::F32),
                full_scale: Some(1.0),
                gains: BTreeMap::from([
                    ("AMP".to_string(), 0.0),
                    ("LNA".to_string(), 16.0),
                    ("VGA".to_string(), 20.0),
                ]),
                ..Default::default()
            });
        }
    }

    fn active_info() -> StreamCapabilities {
        synthetic_stream_capabilities()
    }

    /// Reflect configuration changes made through `HardwareParams` back into
    /// the emitted stream, as the SoapySDR source does for real hardware.
    fn sync_from_params(&mut self, params: &mut HardwareParams) {
        let Some(device) = params.devices.get(Self::DEVICE_ID) else {
            self.active = false;
            return;
        };
        let Some(stream) = device.rx_streams.first() else {
            self.active = false;
            return;
        };
        let device_active = device.active;
        let stream_active = stream.active;
        let requested_frequency = stream.frequency;
        let requested_sample_rate = stream.sample_rate;
        let requested_format = stream.sample_format;
        let requested_full_scale = stream.full_scale;
        let tx_request = device.tx_streams.first().map(|tx| {
            (
                tx.frequency,
                tx.sample_rate,
                tx.bandwidth,
                tx.sample_format,
                tx.full_scale,
                tx.active,
                tx.gains.clone(),
            )
        });
        let native_format = Some(IqSampleFormat::F32);
        let native_full_scale = Some(1.0);
        let available = Self::active_info().available_sample_formats;
        if let Some(frequency) = requested_frequency {
            self.frequency = frequency;
        }
        if let Some(sample_rate) = requested_sample_rate {
            self.sample_rate = sample_rate.max(1.0);
        }
        let selected = requested_format
            .filter(|format| available.contains(format))
            .or(native_format)
            .unwrap_or(IqSampleFormat::F32);
        self.sample_format = selected;
        self.full_scale = effective_full_scale(
            selected,
            requested_full_scale,
            native_format,
            native_full_scale,
        );
        self.active = device_active && stream_active;
        if self.realtime {
            self.chunk_size = (self.sample_rate * Self::REALTIME_CHUNK_PERIOD)
                .round()
                .max(1.0) as usize;
        }
        self.descriptor = Arc::new(ReceiveStreamDescriptor {
            device_id: Self::DEVICE_ID.to_string(),
            stream_index: 0,
            frequency: self.frequency,
            sample_rate: self.sample_rate,
            start_time: self.started_at,
            chunk_size: self.chunk_size,
        });
        self.sync_worker_config();
        let active = self.active;
        let selected_format = self.sample_format;
        let full_scale = self.full_scale;
        let capabilities = Self::active_info();
        let tx_computed = tx_request.map(
            |(frequency, sample_rate, bandwidth, format, full_scale, tx_active, mut gains)| {
                let selected_format = format
                    .filter(|format| capabilities.available_sample_formats.contains(format))
                    .or(native_format)
                    .unwrap_or(IqSampleFormat::F32);
                gains.retain(|name, _| capabilities.gains.contains_key(name));
                (
                    frequency.unwrap_or(self.frequency),
                    sample_rate.unwrap_or(self.sample_rate).max(1.0),
                    bandwidth.unwrap_or(self.sample_rate),
                    selected_format,
                    effective_full_scale(
                        selected_format,
                        full_scale,
                        native_format,
                        native_full_scale,
                    ),
                    tx_active,
                    gains,
                )
            },
        );
        let tx_is_active = device_active && tx_computed.as_ref().is_some_and(|computed| computed.5);
        if let Some(device) = params.devices.get_mut(Self::DEVICE_ID) {
            device.state = if device_active {
                HardwareDeviceState::Active
            } else {
                HardwareDeviceState::Inactive
            };
            if let Some(stream) = device.rx_streams.first_mut() {
                stream.sample_format = Some(selected_format);
                stream.full_scale = Some(full_scale);
                stream.runtime.capabilities = Some(capabilities.clone());
                stream.runtime.state = if active {
                    HardwareStreamState::Active
                } else {
                    HardwareStreamState::Inactive
                };
                stream.runtime.reconfiguring = false;
            }
            if let Some(tx) = device.tx_streams.first_mut()
                && let Some((
                    frequency,
                    sample_rate,
                    bandwidth,
                    selected_format,
                    full_scale,
                    tx_active,
                    gains,
                )) = tx_computed
            {
                tx.frequency = Some(frequency);
                tx.sample_rate = Some(sample_rate);
                tx.bandwidth = Some(bandwidth);
                tx.sample_format = Some(selected_format);
                tx.full_scale = Some(full_scale);
                tx.gains = gains;
                tx.runtime.capabilities = Some(capabilities);
                tx.runtime.state = if device_active && tx_active {
                    HardwareStreamState::Active
                } else {
                    HardwareStreamState::Inactive
                };
                tx.runtime.reconfiguring = false;
            }
        }
        self.tx_active = tx_is_active;
        if self.tx_active {
            self.ensure_tx_worker();
        }
    }

    fn sync_worker_config(&self) {
        let Some(worker) = &self.worker else {
            return;
        };
        if let Ok(mut shared) = worker.shared.lock() {
            shared.frequency = self.frequency;
            shared.sample_rate = self.sample_rate;
            shared.sample_format = self.sample_format;
            shared.full_scale = self.full_scale;
            shared.active = self.active;
            shared.base_chunk_size = self.chunk_size;
            shared.realtime = self.realtime;
            shared.batch_target_ms = self.batch_target_ms.clone();
            shared.chunk_sink = self.chunk_sink.clone();
        }
    }

    fn ensure_worker(&mut self) {
        if self.worker.is_some() || self.chunk_sink.is_none() {
            return;
        }
        let shared = Arc::new(Mutex::new(SyntheticWorkerShared {
            frequency: self.frequency,
            sample_rate: self.sample_rate,
            sample_format: self.sample_format,
            full_scale: self.full_scale,
            active: self.active,
            base_chunk_size: self.chunk_size,
            realtime: self.realtime,
            batch_target_ms: self.batch_target_ms.clone(),
            chunk_sink: self.chunk_sink.clone(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_shared = Arc::clone(&shared);
        let stream_id = self.stream_id;
        let started_at = self.started_at;
        let join = thread::Builder::new()
            .name("sdr-synthetic".to_string())
            .spawn(move || {
                synthetic_worker_loop(worker_shared, worker_stop, stream_id, started_at);
            })
            .ok();
        self.worker = Some(SyntheticWorker { stop, shared, join });
    }
}

impl SignalSource for SyntheticSource {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        self.ensure_params(params);
        self.sync_from_params(params);

        if self.active {
            HardwareResult {
                active_streams: vec![(self.stream_id, self.descriptor.clone())],
            }
        } else {
            HardwareResult {
                active_streams: vec![],
            }
        }
    }

    fn shutdown(self: Box<Self>) {}

    fn set_chunk_sink(&mut self, sink: ChunkSink) {
        self.chunk_sink = Some(sink);
        self.ensure_worker();
        self.sync_worker_config();
    }

    fn set_batch_target_ms(&mut self, target: Arc<AtomicU64>) {
        self.batch_target_ms = Some(target);
        self.sync_worker_config();
    }

    fn push_tx_packet(
        &mut self,
        device_id: &HardwareDeviceId,
        stream_index: usize,
        samples: Vec<Complex<f32>>,
    ) -> bool {
        if device_id != Self::DEVICE_ID || stream_index != 0 || !self.tx_active {
            return false;
        }
        self.tx_buffer.push(samples);
        true
    }

    fn clear_tx_buffers(&mut self) {
        self.tx_buffer.clear();
    }
}

/// Deterministic, hardware-free transmit sink.
///
/// Presents one transmit stream with the same parameter normalization and
/// sample-format conversion as a real radio, accepts packets pushed by the
/// coordinator while the stream is active, and records them in arrival order.
/// Tests use it to verify synthesized transmit output without hardware.
pub struct SyntheticSink {
    sample_rate: f64,
    frequency: f64,
    bandwidth: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    tx_active: bool,
    tx_buffer: TxBuffer,
    tx_packets: Arc<Mutex<Vec<Vec<Complex<f32>>>>>,
    tx_worker: Option<SyntheticTxWorker>,
}

impl SyntheticSink {
    pub const DEVICE_ID: &'static str = "synthetic-sink-0";
    pub const SAMPLE_RATE: f64 = 2_400_000.0;
    pub const FREQUENCY: f64 = 100_000_000.0;

    pub fn new() -> Self {
        Self::with_sample_rate(Self::SAMPLE_RATE)
    }

    pub fn with_sample_rate(sample_rate: f64) -> Self {
        let sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            Self::SAMPLE_RATE
        };
        SyntheticSink {
            sample_rate,
            frequency: Self::FREQUENCY,
            bandwidth: sample_rate,
            sample_format: IqSampleFormat::F32,
            full_scale: 1.0,
            tx_active: false,
            tx_buffer: TxBuffer::new(),
            tx_packets: Arc::new(Mutex::new(Vec::new())),
            tx_worker: None,
        }
    }

    fn ensure_params(&self, params: &mut HardwareParams) {
        params.enumerate = false;
        let device = params
            .devices
            .entry(Self::DEVICE_ID.to_string())
            .or_default();
        device.info = HardwareDeviceInfo::synthetic();
        if device.tx_streams.is_empty() {
            device.tx_streams.push(HardwareDeviceTxStreamParams {
                sample_rate: Some(self.sample_rate),
                frequency: Some(self.frequency),
                bandwidth: Some(self.bandwidth),
                sample_format: Some(self.sample_format),
                full_scale: Some(self.full_scale),
                gains: BTreeMap::from([("AMP".to_string(), 0.0), ("VGA".to_string(), 0.0)]),
                ..Default::default()
            });
        }
    }

    fn ensure_tx_worker(&mut self) {
        if self.tx_worker.is_some() {
            return;
        }
        let buffer = self.tx_buffer.clone();
        let output = Arc::clone(&self.tx_packets);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let join = thread::Builder::new()
            .name("sdr-synthetic-sink".to_string())
            .spawn(move || {
                while !worker_stop.load(Ordering::Relaxed) {
                    if let Some(packet) = buffer.try_pop() {
                        if let Ok(mut log) = output.lock() {
                            log.push(packet);
                        }
                        continue;
                    }
                    buffer.wait(Duration::from_millis(10));
                }
            })
            .ok();
        self.tx_worker = Some(SyntheticTxWorker { stop, join });
    }

    fn sync_from_params(&mut self, params: &mut HardwareParams) {
        let Some(device) = params.devices.get(Self::DEVICE_ID) else {
            self.tx_active = false;
            return;
        };
        let device_active = device.active;
        let Some(stream) = device.tx_streams.first() else {
            self.tx_active = false;
            return;
        };
        let requested_frequency = stream.frequency;
        let requested_sample_rate = stream.sample_rate;
        let requested_bandwidth = stream.bandwidth;
        let requested_format = stream.sample_format;
        let requested_full_scale = stream.full_scale;
        let requested_active = stream.active;
        let mut requested_gains = stream.gains.clone();

        let capabilities = synthetic_stream_capabilities();
        let native_format = Some(IqSampleFormat::F32);
        let native_full_scale = Some(1.0);
        if let Some(frequency) = requested_frequency {
            self.frequency = frequency;
        }
        if let Some(sample_rate) = requested_sample_rate {
            self.sample_rate = sample_rate.max(1.0);
        }
        if let Some(bandwidth) = requested_bandwidth {
            self.bandwidth = bandwidth.max(1.0);
        }
        let selected = requested_format
            .filter(|format| capabilities.available_sample_formats.contains(format))
            .or(native_format)
            .unwrap_or(IqSampleFormat::F32);
        self.sample_format = selected;
        self.full_scale = effective_full_scale(
            selected,
            requested_full_scale,
            native_format,
            native_full_scale,
        );
        requested_gains.retain(|name, _| capabilities.gains.contains_key(name));
        self.tx_active = device_active && requested_active;

        if let Some(device) = params.devices.get_mut(Self::DEVICE_ID) {
            device.state = if device_active {
                HardwareDeviceState::Active
            } else {
                HardwareDeviceState::Inactive
            };
            if let Some(tx) = device.tx_streams.first_mut() {
                tx.frequency = Some(self.frequency);
                tx.sample_rate = Some(self.sample_rate);
                tx.bandwidth = Some(self.bandwidth);
                tx.sample_format = Some(self.sample_format);
                tx.full_scale = Some(self.full_scale);
                tx.gains = requested_gains;
                tx.runtime.capabilities = Some(capabilities);
                tx.runtime.state = if self.tx_active {
                    HardwareStreamState::Active
                } else {
                    HardwareStreamState::Inactive
                };
                tx.runtime.reconfiguring = false;
            }
        }
        if self.tx_active {
            self.ensure_tx_worker();
        }
    }

    /// Shared log of accepted transmit packets (normalized complex samples).
    #[doc(hidden)]
    pub fn tx_packets_handle(&self) -> Arc<Mutex<Vec<Vec<Complex<f32>>>>> {
        Arc::clone(&self.tx_packets)
    }

    /// Snapshot of accepted transmit packets in arrival order.
    pub fn tx_packets(&self) -> Vec<Vec<Complex<f32>>> {
        self.tx_packets
            .lock()
            .map(|packets| packets.clone())
            .unwrap_or_default()
    }

    /// Flattened snapshot of all accepted transmit samples.
    pub fn tx_output(&self) -> Vec<Complex<f32>> {
        self.tx_packets().into_iter().flatten().collect()
    }

    /// Discard recorded transmit packets.
    pub fn clear_tx_output(&self) {
        if let Ok(mut packets) = self.tx_packets.lock() {
            packets.clear();
        }
    }
}

impl Default for SyntheticSink {
    fn default() -> Self {
        Self::new()
    }
}

fn quantize_tx_packet(
    samples: &[Complex<f32>],
    format: IqSampleFormat,
    full_scale: f64,
) -> Vec<Complex<f32>> {
    let quantize = |value: f32, scale: f64, low: f64, high: f64| -> f32 {
        ((f64::from(value) * scale).round().clamp(low, high) / scale) as f32
    };
    match format {
        IqSampleFormat::I8 => samples
            .iter()
            .map(|sample| {
                Complex::new(
                    quantize(sample.re, 128.0, -128.0, 127.0),
                    quantize(sample.im, 128.0, -128.0, 127.0),
                )
            })
            .collect(),
        IqSampleFormat::I16 => {
            let scale = if full_scale.is_finite() && full_scale > 0.0 {
                full_scale
            } else {
                32768.0
            };
            samples
                .iter()
                .map(|sample| {
                    Complex::new(
                        quantize(sample.re, scale, -32768.0, 32767.0),
                        quantize(sample.im, scale, -32768.0, 32767.0),
                    )
                })
                .collect()
        }
        IqSampleFormat::F32 => samples.to_vec(),
    }
}

impl SignalSource for SyntheticSink {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        self.ensure_params(params);
        self.sync_from_params(params);
        HardwareResult {
            active_streams: Vec::new(),
        }
    }

    fn shutdown(self: Box<Self>) {}

    fn push_tx_packet(
        &mut self,
        device_id: &HardwareDeviceId,
        stream_index: usize,
        samples: Vec<Complex<f32>>,
    ) -> bool {
        if device_id != Self::DEVICE_ID || stream_index != 0 || !self.tx_active {
            return false;
        }
        let packet = quantize_tx_packet(&samples, self.sample_format, self.full_scale);
        self.tx_buffer.push(packet);
        true
    }

    fn clear_tx_buffers(&mut self) {
        self.tx_buffer.clear();
    }
}

#[cfg(feature = "hardware")]
struct HardwareDevice {
    device_id: HardwareDeviceId,
    args: String,
    info: HardwareDeviceInfo,
    active: HardwareState<ActiveHardwareDevice>,
    receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    receive_stream_id_factory: Arc<Mutex<IdFactory>>,
    error_sink: ErrorSink,
    chunk_sink: Option<ChunkSink>,
    batch_target_ms: Option<Arc<AtomicU64>>,
    initialized: bool,
}

#[cfg(feature = "hardware")]
enum HardwareState<T> {
    Inactive,
    Active(T),
    ShuttingDown(T),
}

#[cfg(feature = "hardware")]
impl<T> HardwareState<T> {
    fn shutdown(&mut self) {
        let Self::Active(val) = mem::replace(self, HardwareState::Inactive) else {
            panic!("Must be in Active state to shut down");
        };
        *self = Self::ShuttingDown(val);
    }
    fn deactivate(&mut self) -> T {
        let Self::ShuttingDown(val) = mem::replace(self, HardwareState::Inactive) else {
            panic!("Must be in ShuttingDown state to deactivate");
        };
        val
    }
}

#[cfg(feature = "hardware")]
struct ActiveHardwareDevice {
    rx_streams: Vec<HardwareDeviceRxStream>,
    tx_streams: Vec<HardwareDeviceTxStream>,
}

#[cfg(feature = "hardware")]
impl HardwareDevice {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device_id: HardwareDeviceId,
        args: soapysdr::Args,
        receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        receive_stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
        chunk_sink: Option<ChunkSink>,
        batch_target_ms: Option<Arc<AtomicU64>>,
    ) -> Self {
        let info = HardwareDeviceInfo::from_soapy_args(&args);
        HardwareDevice {
            device_id,
            args: format!("{args}"),
            info,
            active: HardwareState::Inactive,
            receive_stream_sender,
            receive_stream_id_factory,
            error_sink,
            chunk_sink,
            batch_target_ms,
            initialized: false,
        }
    }

    /// Open the device and construct its streams.
    ///
    /// Any failure is returned to the caller, which reports it through the
    /// error sink and leaves the device inactive instead of panicking.
    fn open(&self) -> Result<ActiveHardwareDevice, String> {
        let device = soapysdr::Device::new(self.args.as_str())
            .map_err(|error| format!("could not open device: {error}"))?;
        let num_rx = device
            .num_channels(soapysdr::Direction::Rx)
            .map_err(|error| format!("could not query RX channels: {error}"))?;
        let num_tx = device
            .num_channels(soapysdr::Direction::Tx)
            .map_err(|error| format!("could not query TX channels: {error}"))?;

        let mut rx_streams = Vec::with_capacity(num_rx);
        for i in 0..num_rx {
            rx_streams.push(
                HardwareDeviceRxStream::new(
                    self.device_id.clone(),
                    device.clone(),
                    i,
                    self.receive_stream_sender.clone(),
                    self.receive_stream_id_factory.clone(),
                    self.error_sink.clone(),
                    self.chunk_sink.clone(),
                    self.batch_target_ms.clone(),
                )
                .map_err(|error| format!("RX channel {i} setup failed: {error}"))?,
            );
        }

        let mut tx_streams = Vec::with_capacity(num_tx);
        for i in 0..num_tx {
            tx_streams.push(
                HardwareDeviceTxStream::new(
                    self.device_id.clone(),
                    device.clone(),
                    i,
                    self.error_sink.clone(),
                )
                .map_err(|error| format!("TX channel {i} setup failed: {error}"))?,
            );
        }

        Ok(ActiveHardwareDevice {
            rx_streams,
            tx_streams,
        })
    }

    fn request_shutdown(&mut self) {
        if matches!(self.active, HardwareState::Active(_)) {
            self.initialized = false;
            self.active.shutdown();
        }
    }

    fn update(&mut self, params: &mut HardwareDeviceParams) {
        match &self.active {
            // Handle state transitions
            HardwareState::Inactive => {
                if params.active {
                    if matches!(params.state, HardwareDeviceState::Error(_)) {
                        // Stay in the error state until the request is lowered
                        // and raised again.
                    } else {
                        // Create a new device
                        match self.open() {
                            Ok(active) => {
                                self.active = HardwareState::Active(active);
                                params.state = HardwareDeviceState::Inactive;
                            }
                            Err(error) => {
                                let message = format!(
                                    "hardware device {} activation failed: {error}",
                                    self.device_id
                                );
                                report_error(&self.error_sink, message.clone());
                                params.state = HardwareDeviceState::Error(message);
                            }
                        }
                    }
                } else {
                    params.state = HardwareDeviceState::Inactive;
                }
            }
            HardwareState::Active(_) => {
                if !params.active {
                    self.initialized = false;
                    self.active.shutdown();
                }
            }
            HardwareState::ShuttingDown(active) => {
                if active
                    .rx_streams
                    .iter()
                    .all(|channel| matches!(channel.active, HardwareState::Inactive))
                {
                    self.active.deactivate();
                }
            }
        };

        // Update params
        let shutting_down = matches!(self.active, HardwareState::ShuttingDown(_));
        match &mut self.active {
            HardwareState::Inactive => {
                // Make sure params reflects no channels
                params.rx_streams.clear();
                params.tx_streams.clear();
                if !params.active {
                    params.state = HardwareDeviceState::Inactive;
                }
            }
            HardwareState::Active(active) | HardwareState::ShuttingDown(active) => {
                // Remove extra streams from params
                params.rx_streams.truncate(active.rx_streams.len());
                params.tx_streams.truncate(active.tx_streams.len());

                // Add missing streams to params
                for _ in params.rx_streams.len()..active.rx_streams.len() {
                    params.rx_streams.push(Default::default());
                }
                for _ in params.tx_streams.len()..active.tx_streams.len() {
                    params.tx_streams.push(Default::default());
                }

                if shutting_down {
                    // It is not valid for active = true
                    // while we are shutting down
                    params.active = false;
                }

                // Call update on all streams in params
                for (stream, stream_params) in active
                    .rx_streams
                    .iter_mut()
                    .zip(params.rx_streams.iter_mut())
                {
                    if shutting_down {
                        stream_params.active = false;
                    }
                    stream.update(stream_params);
                }

                for (stream, stream_params) in active
                    .tx_streams
                    .iter_mut()
                    .zip(params.tx_streams.iter_mut())
                {
                    if shutting_down {
                        stream_params.active = false;
                    }
                    stream.update(stream_params);
                }
            }
        }

        if !params.active {
            self.initialized = false;
            params.state = HardwareDeviceState::Inactive;
        } else {
            match &self.active {
                HardwareState::Active(_) => {
                    if !self.initialized {
                        let rx_error = params
                            .rx_streams
                            .iter()
                            .filter(|stream| stream.active)
                            .find_map(|stream| match &stream.runtime.state {
                                HardwareStreamState::Error(message) => Some(message.clone()),
                                _ => None,
                            });
                        let tx_error = params
                            .tx_streams
                            .iter()
                            .filter(|stream| stream.active)
                            .find_map(|stream| match &stream.runtime.state {
                                HardwareStreamState::Error(message) => Some(message.clone()),
                                _ => None,
                            });
                        let rx_ready =
                            params
                                .rx_streams
                                .iter()
                                .filter(|stream| stream.active)
                                .all(|stream| {
                                    matches!(stream.runtime.state, HardwareStreamState::Active)
                                });
                        let tx_ready =
                            params
                                .tx_streams
                                .iter()
                                .filter(|stream| stream.active)
                                .all(|stream| {
                                    matches!(stream.runtime.state, HardwareStreamState::Active)
                                });
                        if let Some(message) = rx_error.or(tx_error) {
                            params.state = HardwareDeviceState::Error(message);
                        } else if rx_ready && tx_ready {
                            self.initialized = true;
                            params.state = HardwareDeviceState::Active;
                        } else {
                            params.state = HardwareDeviceState::Inactive;
                        }
                    } else {
                        params.state = HardwareDeviceState::Active;
                    }
                }
                HardwareState::ShuttingDown(_) => {
                    params.state = HardwareDeviceState::Inactive;
                }
                HardwareState::Inactive => {
                    if !matches!(params.state, HardwareDeviceState::Error(_)) {
                        params.state = HardwareDeviceState::Inactive;
                    }
                }
            }
        }
    }

    fn mark_stream_ready(&mut self, stream_index: usize, descriptor: &ReceiveStreamDescriptor) {
        if let HardwareState::Active(active) = &mut self.active
            && let Some(stream) = active.rx_streams.get_mut(stream_index)
        {
            stream.mark_stream_ready(descriptor);
        }
    }

    fn mark_stream_stopped(&mut self, stream_index: usize) {
        if let HardwareState::Active(active) = &mut self.active
            && let Some(stream) = active.rx_streams.get_mut(stream_index)
        {
            stream.reported_ready = false;
        }
    }
}

#[cfg(feature = "hardware")]
struct ActiveHardwareDeviceRxStream {
    join_handle: JoinHandle<()>,
    control_sender: SyncSender<HardwareDeviceRxStreamControlMessage>,
}

#[cfg(feature = "hardware")]
enum HardwareDeviceRxStreamControlMessage {
    SetSampleRate(f64),
    SetFrequency(f64),
    SetBandwidth(f64),
    SetSampleFormat {
        format: IqSampleFormat,
        full_scale: f64,
    },
    SetGain(String, f64),
    Shutdown,
}

#[derive(Clone, Debug)]
#[cfg(feature = "hardware")]
struct HardwareGain {
    value: f64,
    range: soapysdr::Range,
}

#[cfg(feature = "hardware")]
struct HardwareDeviceRxStream {
    device_id: HardwareDeviceId,
    stream_index: usize,
    active: HardwareState<ActiveHardwareDeviceRxStream>,
    device: soapysdr::Device,
    sample_rate_range: Vec<soapysdr::Range>,
    frequency_range: Vec<soapysdr::Range>,
    bandwidth_range: Vec<soapysdr::Range>,
    gains: HashMap<String, HardwareGain>,
    sample_rate_min: f64,
    sample_rate_max: f64,
    frequency_min: f64,
    frequency_max: f64,
    bandwidth_min: f64,
    bandwidth_max: f64,
    sample_rate: f64,
    frequency: f64,
    bandwidth: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    native_sample_format: Option<IqSampleFormat>,
    native_full_scale: Option<f64>,
    available_sample_formats: Vec<IqSampleFormat>,
    stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    stream_id_factory: Arc<Mutex<IdFactory>>,
    error_sink: ErrorSink,
    chunk_sink: Option<ChunkSink>,
    batch_target_ms: Option<Arc<AtomicU64>>,
    reported_ready: bool,
    awaiting_restart: bool,
}

#[cfg(feature = "hardware")]
impl HardwareDeviceRxStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device_id: HardwareDeviceId,
        device: soapysdr::Device,
        stream_index: usize,
        stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
        chunk_sink: Option<ChunkSink>,
        batch_target_ms: Option<Arc<AtomicU64>>,
    ) -> Result<Self, String> {
        let sample_rate_range = device
            .get_sample_rate_range(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("sample rate range unavailable: {error}"))?;
        let frequency_range = device
            .frequency_range(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("frequency range unavailable: {error}"))?;
        let bandwidth_range = device
            .bandwidth_range(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("bandwidth range unavailable: {error}"))?;

        let (sample_rate_min, sample_rate_max) =
            compute_range_min_max(&sample_rate_range).ok_or("no sample rate ranges reported")?;
        let (frequency_min, frequency_max) =
            compute_range_min_max(&frequency_range).ok_or("no frequency ranges reported")?;
        let (bandwidth_min, bandwidth_max) =
            compute_range_min_max(&bandwidth_range).ok_or("no bandwidth ranges reported")?;

        // List available gain elements
        let gain_elements = device
            .list_gains(soapysdr::Direction::Rx, stream_index)
            .unwrap_or_default();

        // Get gain ranges for each element
        let mut gains = HashMap::new();
        for gain_name in gain_elements {
            let range = device
                .gain_element_range(soapysdr::Direction::Rx, stream_index, gain_name.as_str())
                .map_err(|error| format!("gain {gain_name:?} range unavailable: {error}"))?;
            let value = device
                .gain_element(soapysdr::Direction::Rx, stream_index, gain_name.as_str())
                .map_err(|error| format!("gain {gain_name:?} value unavailable: {error}"))?;
            gains.insert(gain_name, HardwareGain { value, range });
        }

        // Set sample_rate and bandwidth to max values
        device
            .set_sample_rate(soapysdr::Direction::Rx, stream_index, sample_rate_max)
            .ok();
        device
            .set_bandwidth(soapysdr::Direction::Rx, stream_index, bandwidth_max)
            .ok();

        // Read current values (which should now be the max values we just set)
        let sample_rate = device
            .sample_rate(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("sample rate readback failed: {error}"))?;
        let frequency = device
            .frequency(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("frequency readback failed: {error}"))?;
        let bandwidth = device
            .bandwidth(soapysdr::Direction::Rx, stream_index)
            .map_err(|error| format!("bandwidth readback failed: {error}"))?;

        let (native_sample_format, native_full_scale) = match device
            .native_stream_format(soapysdr::Direction::Rx, stream_index)
        {
            Ok((format, full_scale)) => {
                let mapped = IqSampleFormat::from_soapy_format(format);
                let full_scale = (full_scale.is_finite() && full_scale > 0.0).then_some(full_scale);
                (mapped, full_scale)
            }
            Err(error) => {
                warn!(
                    "RX stream {stream_index} on device {device_id:?}: \
                         native stream format unavailable: {error}"
                );
                (None, None)
            }
        };
        let mut available_sample_formats: Vec<IqSampleFormat> = device
            .stream_formats(soapysdr::Direction::Rx, stream_index)
            .unwrap_or_default()
            .into_iter()
            .filter_map(IqSampleFormat::from_soapy_format)
            .collect();
        available_sample_formats.sort_by_key(|format| match format {
            IqSampleFormat::I8 => 0,
            IqSampleFormat::I16 => 1,
            IqSampleFormat::F32 => 2,
        });
        available_sample_formats.dedup();
        if available_sample_formats.is_empty() {
            if let Some(native) = native_sample_format {
                available_sample_formats.push(native);
            } else {
                available_sample_formats =
                    vec![IqSampleFormat::I8, IqSampleFormat::I16, IqSampleFormat::F32];
            }
        }
        let sample_format = native_sample_format
            .filter(|format| available_sample_formats.contains(format))
            .unwrap_or_else(|| available_sample_formats[0]);
        let full_scale =
            effective_full_scale(sample_format, None, native_sample_format, native_full_scale);

        Ok(Self {
            device_id,
            stream_index,
            active: HardwareState::Inactive,
            device,
            sample_rate_range,
            frequency_range,
            bandwidth_range,
            sample_rate_min,
            sample_rate_max,
            frequency_min,
            frequency_max,
            bandwidth_min,
            bandwidth_max,
            sample_rate,
            frequency,
            bandwidth,
            sample_format,
            full_scale,
            native_sample_format,
            native_full_scale,
            available_sample_formats,
            gains,
            stream_sender,
            stream_id_factory,
            error_sink,
            chunk_sink,
            batch_target_ms,
            reported_ready: false,
            awaiting_restart: false,
        })
    }

    fn update(&mut self, params: &mut HardwareDeviceRxStreamParams) {
        let was_active = matches!(params.runtime.state, HardwareStreamState::Active);
        // Resolve and snap the requested settings before starting or
        // reconfiguring the worker so a newly activated stream opens once with
        // its final configuration.
        let selected = params
            .sample_format
            .filter(|format| {
                self.available_sample_formats.is_empty()
                    || self.available_sample_formats.contains(format)
            })
            .or(self.native_sample_format)
            .or_else(|| self.available_sample_formats.first().copied())
            .unwrap_or(IqSampleFormat::F32);
        if selected != self.sample_format && params.full_scale == Some(self.full_scale) {
            params.full_scale = Some(effective_full_scale(
                selected,
                None,
                self.native_sample_format,
                self.native_full_scale,
            ));
        }
        let effective_scale = effective_full_scale(
            selected,
            params.full_scale,
            self.native_sample_format,
            self.native_full_scale,
        );
        params.sample_format = Some(selected);
        params.full_scale = Some(effective_scale);
        let format_changed = selected != self.sample_format || effective_scale != self.full_scale;

        let desired_sample_rate = match params.sample_rate {
            Some(value) => snap_to_ranges(&self.sample_rate_range, value),
            None => self.sample_rate,
        };
        let desired_frequency = match params.frequency {
            Some(value) => snap_to_ranges(&self.frequency_range, value),
            None => self.frequency,
        };
        let desired_bandwidth = match params.bandwidth {
            Some(value) => snap_to_ranges(&self.bandwidth_range, value),
            None => self.bandwidth,
        };
        params.sample_rate = Some(desired_sample_rate);
        params.frequency = Some(desired_frequency);
        params.bandwidth = Some(desired_bandwidth);
        let sample_rate_changed = desired_sample_rate != self.sample_rate;
        let frequency_changed = desired_frequency != self.frequency;
        let bandwidth_changed = desired_bandwidth != self.bandwidth;

        // Retain only known gain elements, snap requested values, and update
        // the worker-visible values before any transition.
        params.gains.retain(|k, _| self.gains.contains_key(k));
        let mut gain_changes = Vec::new();
        for (gain_name, hw_gain) in &mut self.gains {
            let requested = params
                .gains
                .get(gain_name)
                .copied()
                .unwrap_or(hw_gain.value);
            let snapped = snap_to_range(&hw_gain.range, requested);
            params.gains.insert(gain_name.clone(), snapped);
            if snapped != hw_gain.value {
                hw_gain.value = snapped;
                gain_changes.push((gain_name.clone(), snapped));
            }
        }

        self.sample_rate = desired_sample_rate;
        self.frequency = desired_frequency;
        self.bandwidth = desired_bandwidth;
        self.sample_format = selected;
        self.full_scale = effective_scale;
        params.runtime.capabilities = Some(self.active_info());

        let mut worker_error = None;
        match &mut self.active {
            // Handle state transitions
            HardwareState::Inactive => {
                if params.active && !matches!(params.runtime.state, HardwareStreamState::Error(_)) {
                    // Start new thread with the final normalized settings.
                    let device_id = self.device_id.clone();
                    let stream_index = self.stream_index;
                    let device = self.device.clone();
                    let (control_sender, control_receiver) =
                        mpsc::sync_channel(CONTROL_MESSAGE_CAPACITY);
                    let sample_rate = self.sample_rate;
                    let frequency = self.frequency;
                    let bandwidth = self.bandwidth;
                    let sample_format = self.sample_format;
                    let full_scale = self.full_scale;
                    let gains = self.gains.clone();
                    let stream_sender = self.stream_sender.clone();
                    let stream_id_factory = self.stream_id_factory.clone();
                    let error_sink = self.error_sink.clone();
                    let chunk_sink = self.chunk_sink.clone();
                    let batch_target_ms = self.batch_target_ms.clone();
                    let join_handle = spawn(move || {
                        Self::process(
                            device_id,
                            stream_index,
                            device,
                            control_receiver,
                            sample_rate,
                            frequency,
                            bandwidth,
                            sample_format,
                            full_scale,
                            gains,
                            stream_sender,
                            stream_id_factory,
                            error_sink,
                            chunk_sink,
                            batch_target_ms,
                        );
                    });

                    self.reported_ready = false;
                    self.awaiting_restart = false;
                    self.active = HardwareState::Active(ActiveHardwareDeviceRxStream {
                        join_handle,
                        control_sender,
                    });
                }
            }
            HardwareState::Active(active) => {
                if !params.active {
                    if let Err(error) = active
                        .control_sender
                        .send(HardwareDeviceRxStreamControlMessage::Shutdown)
                    {
                        report_error(
                            &self.error_sink,
                            format!(
                                "RX stream {} control channel closed during shutdown: {error}",
                                self.stream_index
                            ),
                        );
                    }
                    self.reported_ready = false;
                    self.awaiting_restart = false;
                    self.active.shutdown();
                } else if active.join_handle.is_finished() {
                    self.active.shutdown();
                    let active = self.active.deactivate();
                    match active.join_handle.join() {
                        Err(e) => {
                            let message =
                                format!("RX stream {} worker panicked: {e:?}", self.stream_index);
                            report_error(&self.error_sink, message.clone());
                            worker_error = Some(message);
                        }
                        Ok(()) => {
                            let message = format!(
                                "RX stream {} worker terminated unexpectedly",
                                self.stream_index
                            );
                            worker_error = Some(message);
                        }
                    }
                    self.reported_ready = false;
                    self.awaiting_restart = false;
                } else {
                    // Apply changes to the running worker. Frequency, bandwidth,
                    // and gain are live-retune controls; sample rate and format
                    // require restarting the stream and wait for a new stream
                    // descriptor before clearing the reconfiguring indicator.
                    let mut restart_requested = false;
                    if sample_rate_changed {
                        if let Err(error) = active.control_sender.send(
                            HardwareDeviceRxStreamControlMessage::SetSampleRate(self.sample_rate),
                        ) {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "RX stream {} control channel closed: {error}",
                                    self.stream_index
                                ),
                            );
                        }
                        restart_requested = true;
                    }
                    if frequency_changed {
                        if let Err(error) = active.control_sender.send(
                            HardwareDeviceRxStreamControlMessage::SetFrequency(self.frequency),
                        ) {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "RX stream {} control channel closed: {error}",
                                    self.stream_index
                                ),
                            );
                        }
                    }
                    if bandwidth_changed {
                        if let Err(error) = active.control_sender.send(
                            HardwareDeviceRxStreamControlMessage::SetBandwidth(self.bandwidth),
                        ) {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "RX stream {} control channel closed: {error}",
                                    self.stream_index
                                ),
                            );
                        }
                    }
                    if format_changed {
                        if let Err(error) = active.control_sender.send(
                            HardwareDeviceRxStreamControlMessage::SetSampleFormat {
                                format: self.sample_format,
                                full_scale: self.full_scale,
                            },
                        ) {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "RX stream {} control channel closed: {error}",
                                    self.stream_index
                                ),
                            );
                        }
                        restart_requested = true;
                    }
                    for (gain_name, gain_value) in gain_changes {
                        if let Err(error) = active.control_sender.send(
                            HardwareDeviceRxStreamControlMessage::SetGain(gain_name, gain_value),
                        ) {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "RX stream {} control channel closed: {error}",
                                    self.stream_index
                                ),
                            );
                        }
                    }
                    if restart_requested {
                        self.reported_ready = false;
                        self.awaiting_restart = true;
                    }
                }
            }
            HardwareState::ShuttingDown(active) => {
                params.active = false;
                if active.join_handle.is_finished() {
                    let active = self.active.deactivate();
                    if let Err(e) = active.join_handle.join() {
                        report_error(
                            &self.error_sink,
                            format!(
                                "RX stream {} worker panicked while shutting down: {e:?}",
                                self.stream_index
                            ),
                        );
                    }
                    self.reported_ready = false;
                    self.awaiting_restart = false;
                }
            }
        };

        if !params.active {
            params.runtime.state = HardwareStreamState::Inactive;
            params.runtime.reconfiguring = false;
        } else if let Some(message) = worker_error {
            params.runtime.state = HardwareStreamState::Error(message);
            params.runtime.reconfiguring = false;
        } else if matches!(params.runtime.state, HardwareStreamState::Error(_)) {
            // Preserve an error until the request is lowered and raised again.
            params.runtime.reconfiguring = false;
        } else if matches!(self.active, HardwareState::Active(_)) {
            if self.reported_ready {
                params.runtime.state = HardwareStreamState::Active;
                params.runtime.reconfiguring = false;
            } else if was_active {
                params.runtime.state = HardwareStreamState::Active;
                params.runtime.reconfiguring = self.awaiting_restart;
            } else {
                params.runtime.state = HardwareStreamState::Inactive;
                params.runtime.reconfiguring = false;
            }
        } else {
            params.runtime.state = HardwareStreamState::Inactive;
            params.runtime.reconfiguring = false;
        }
    }

    fn active_info(&self) -> StreamCapabilities {
        StreamCapabilities {
            sample_rate_min: self.sample_rate_min,
            sample_rate_max: self.sample_rate_max,
            frequency_min: self.frequency_min,
            frequency_max: self.frequency_max,
            bandwidth_min: self.bandwidth_min,
            bandwidth_max: self.bandwidth_max,
            native_sample_format: self.native_sample_format,
            native_full_scale: self.native_full_scale,
            available_sample_formats: self.available_sample_formats.clone(),
            gains: self
                .gains
                .iter()
                .map(|(name, gain)| {
                    (
                        name.clone(),
                        GainRange {
                            min: gain.range.minimum,
                            max: gain.range.maximum,
                        },
                    )
                })
                .collect(),
        }
    }

    fn mark_stream_ready(&mut self, descriptor: &ReceiveStreamDescriptor) {
        if matches!(self.active, HardwareState::Active(_))
            && descriptor.frequency == self.frequency
            && descriptor.sample_rate == self.sample_rate
        {
            self.reported_ready = true;
            self.awaiting_restart = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process(
        device_id: HardwareDeviceId,
        stream_index: usize,
        device: soapysdr::Device,
        control_receiver: Receiver<HardwareDeviceRxStreamControlMessage>,
        mut sample_rate: f64,
        mut frequency: f64,
        mut bandwidth: f64,
        mut sample_format: IqSampleFormat,
        mut full_scale: f64,
        gains: HashMap<String, HardwareGain>,
        stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
        chunk_sink: Option<ChunkSink>,
        batch_target_ms: Option<Arc<AtomicU64>>,
    ) {
        let report = |message: String| report_error(&error_sink, message);
        let describe = |action: &str| {
            format!("RX stream {stream_index} on device {device_id:?} {action} failed")
        };

        info!("Started thread for RX stream {stream_index:?} on device {device_id:?}");
        // Apply initial parameters
        if let Err(error) =
            device.set_frequency(soapysdr::Direction::Rx, stream_index, frequency, ())
        {
            report(format!("{}: {error}", describe("set frequency")));
            return;
        }

        for (gain_name, gain) in &gains {
            if let Err(error) = device.set_gain_element(
                soapysdr::Direction::Rx,
                stream_index,
                gain_name.as_str(),
                gain.value,
            ) {
                report(format!("{} ({gain_name}): {error}", describe("set gain")));
                return;
            }
        }
        if let Err(error) = device.set_bandwidth(soapysdr::Direction::Rx, stream_index, bandwidth) {
            report(format!("{}: {error}", describe("set bandwidth")));
            return;
        }

        'outer: loop {
            // Apply current parameters
            if let Err(error) =
                device.set_sample_rate(soapysdr::Direction::Rx, stream_index, sample_rate)
            {
                report(format!("{}: {error}", describe("set sample rate")));
                break 'outer;
            }

            info!(
                "Opening stream (format={}, full_scale={full_scale}, requested={})",
                sample_format.as_str(),
                sample_format.soapy_format()
            );
            let mut stream = match sample_format {
                IqSampleFormat::I8 => match device.rx_stream::<Complex<i8>>(&[stream_index]) {
                    Ok(stream) => RxStream::CS8(stream),
                    Err(error) => {
                        report(format!("{}: {error}", describe("open CS8 stream")));
                        break 'outer;
                    }
                },
                IqSampleFormat::I16 => match device.rx_stream::<Complex<i16>>(&[stream_index]) {
                    Ok(stream) => RxStream::CS16(stream),
                    Err(error) => {
                        report(format!("{}: {error}", describe("open CS16 stream")));
                        break 'outer;
                    }
                },
                IqSampleFormat::F32 => match device.rx_stream::<Complex<f32>>(&[stream_index]) {
                    Ok(stream) => RxStream::CF32(stream),
                    Err(error) => {
                        report(format!("{}: {error}", describe("open CF32 stream")));
                        break 'outer;
                    }
                },
            };
            if let Err(error) = stream.activate(None) {
                report(format!("{}: {error}", describe("activate stream")));
                break 'outer;
            }

            'middle: loop {
                let start_time = Utc::now();

                let stream_id = { stream_id_factory.lock().unwrap().create() };
                // This "canary" object is kept here as long as the stream is running.
                // A clone is sent with every message.
                // If the strong count drops to zero,
                // it indicates that this stream_id is done
                // and no more messages will be coming.
                let canary = Arc::new(());
                let chunk_size = (STREAM_CHUNK_PERIOD * sample_rate).round() as usize;
                let descriptor = Arc::new(ReceiveStreamDescriptor {
                    device_id: device_id.clone(),
                    stream_index,
                    frequency,
                    sample_rate,
                    start_time,
                    chunk_size,
                });
                let mut consolidator = StreamConsolidator::new(
                    Arc::clone(&descriptor),
                    resolved_batch_target_ms(&batch_target_ms),
                );

                if stream_sender
                    .send(ReceiveStreamOutputMessage::NewStream {
                        stream_id,
                        descriptor: descriptor.as_ref().clone(),
                        canary: Canary::downgrade(&canary),
                    })
                    .is_err()
                {
                    // The consumer is gone (shutdown); stop quietly.
                    break 'outer;
                }

                let buffer_size = (sample_rate * STREAM_CHUNK_PERIOD).round() as usize;
                info!(
                    "Hardware channel parameters: sample_rate={sample_rate:?}, frequency={frequency:?}, bandwidth={bandwidth:?}, sample_format={}, full_scale={full_scale}, buffer_size={buffer_size:?}",
                    sample_format.as_str()
                );
                let mut buffer = stream.create_buffer(buffer_size, full_scale as f32);
                let mut buffer_ix = 0;

                // Inner loop for data reading. Let the newly opened stream
                // begin reading before handling queued teardown/restart
                // requests; some drivers (notably RTL-SDR) stall in stream
                // deactivation when the stream was never read.
                let mut await_first_read = true;
                'inner: loop {
                    if !await_first_read {
                        // Check for parameter changes
                        let mut restart_stream = false;
                        let mut new_params = false; // Params change that doesn't require stream reboot
                        while let Ok(msg) = control_receiver.try_recv() {
                            match msg {
                                HardwareDeviceRxStreamControlMessage::SetSampleRate(x) => {
                                    sample_rate = x;
                                    restart_stream = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetFrequency(x) => {
                                    frequency = x;
                                    if let Err(error) = device.set_frequency(
                                        soapysdr::Direction::Rx,
                                        stream_index,
                                        frequency,
                                        (),
                                    ) {
                                        report(format!("{}: {error}", describe("set frequency")));
                                        break 'outer;
                                    }
                                    new_params = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetBandwidth(x) => {
                                    bandwidth = x;
                                    if let Err(error) = device.set_bandwidth(
                                        soapysdr::Direction::Rx,
                                        stream_index,
                                        bandwidth,
                                    ) {
                                        report(format!("{}: {error}", describe("set bandwidth")));
                                        break 'outer;
                                    }
                                    new_params = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetSampleFormat {
                                    format,
                                    full_scale: new_full_scale,
                                } => {
                                    sample_format = format;
                                    full_scale = new_full_scale;
                                    restart_stream = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetGain(
                                    gain_name,
                                    gain_value,
                                ) => {
                                    if let Err(error) = device.set_gain_element(
                                        soapysdr::Direction::Rx,
                                        stream_index,
                                        gain_name.as_str(),
                                        gain_value,
                                    ) {
                                        report(format!(
                                            "{} ({gain_name}): {error}",
                                            describe("set gain")
                                        ));
                                        break 'outer;
                                    }
                                    new_params = true;
                                }
                                HardwareDeviceRxStreamControlMessage::Shutdown => {
                                    break 'outer;
                                }
                            }
                        }
                        if restart_stream {
                            break 'middle;
                        } else if new_params {
                            break 'inner;
                        }
                    }
                    await_first_read = false;

                    let stream_read =
                        stream.read(&mut buffer, buffer_ix, (STREAM_READ_TIMEOUT * 1e6) as i64);
                    let time = Utc::now();

                    match stream_read {
                        Ok(len) => {
                            buffer_ix += len;
                            if buffer_ix >= buffer_size {
                                let chunk = mem::replace(
                                    &mut buffer,
                                    stream.create_buffer(buffer_size, full_scale as f32),
                                );
                                let raw_chunk = ReceiveStreamChunk {
                                    stream_id,
                                    time,
                                    chunk,
                                };
                                consolidator.update_descriptor(
                                    Arc::clone(&descriptor),
                                    resolved_batch_target_ms(&batch_target_ms),
                                );
                                let mut emitted = Vec::new();
                                consolidator.push(raw_chunk, &mut emitted);
                                emit_chunk_events(
                                    chunk_sink.as_ref(),
                                    stream_id,
                                    consolidator.descriptor(),
                                    emitted,
                                );
                                buffer_ix = 0;
                            }
                        }
                        Err(e) => {
                            if e.code == soapysdr::ErrorCode::Timeout {
                                continue;
                            }
                            warn!("Error reading from stream: {e:?}");
                            break 'middle; // Reboot the stream
                        }
                    }
                } // 'inner
            } // 'middle
            info!("Closing stream");
            stream.deactivate(None).ok();
        } // 'outer

        info!("Stopping thread for RX stream {stream_index:?} on device {device_id:?}");
    }
}

#[cfg(feature = "hardware")]
enum TxStream {
    CS8(soapysdr::TxStream<Complex<i8>>),
    CS16(soapysdr::TxStream<Complex<i16>>),
    CF32(soapysdr::TxStream<Complex<f32>>),
}

#[cfg(feature = "hardware")]
impl TxStream {
    fn open(
        device: &soapysdr::Device,
        stream_index: usize,
        format: IqSampleFormat,
    ) -> Result<Self, soapysdr::Error> {
        match format {
            IqSampleFormat::I8 => device
                .tx_stream::<Complex<i8>>(&[stream_index])
                .map(TxStream::CS8),
            IqSampleFormat::I16 => device
                .tx_stream::<Complex<i16>>(&[stream_index])
                .map(TxStream::CS16),
            IqSampleFormat::F32 => device
                .tx_stream::<Complex<f32>>(&[stream_index])
                .map(TxStream::CF32),
        }
    }

    fn activate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            TxStream::CS8(stream) => stream.activate(time_ns),
            TxStream::CS16(stream) => stream.activate(time_ns),
            TxStream::CF32(stream) => stream.activate(time_ns),
        }
    }

    fn deactivate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            TxStream::CS8(stream) => stream.deactivate(time_ns),
            TxStream::CS16(stream) => stream.deactivate(time_ns),
            TxStream::CF32(stream) => stream.deactivate(time_ns),
        }
    }

    fn write_packet(
        &mut self,
        samples: &[Complex<f32>],
        format: IqSampleFormat,
        full_scale: f64,
    ) -> Result<(), soapysdr::Error> {
        match (self, format) {
            (TxStream::CS8(stream), IqSampleFormat::I8) => {
                let data: Vec<Complex<i8>> = samples
                    .iter()
                    .map(|sample| {
                        Complex::new(
                            (f64::from(sample.re) * 128.0).round().clamp(-128.0, 127.0) as i8,
                            (f64::from(sample.im) * 128.0).round().clamp(-128.0, 127.0) as i8,
                        )
                    })
                    .collect();
                stream.write_all(&[&data], None, false, 100_000)
            }
            (TxStream::CS16(stream), IqSampleFormat::I16) => {
                let data: Vec<Complex<i16>> = samples
                    .iter()
                    .map(|sample| {
                        Complex::new(
                            (f64::from(sample.re) * full_scale)
                                .round()
                                .clamp(-32768.0, 32767.0) as i16,
                            (f64::from(sample.im) * full_scale)
                                .round()
                                .clamp(-32768.0, 32767.0) as i16,
                        )
                    })
                    .collect();
                stream.write_all(&[&data], None, false, 100_000)
            }
            (TxStream::CF32(stream), IqSampleFormat::F32) => {
                stream.write_all(&[samples], None, false, 100_000)
            }
            _ => panic!("TX stream format does not match configured format"),
        }
    }
}

#[cfg(feature = "hardware")]
enum HardwareDeviceTxStreamControlMessage {
    Restart {
        sample_format: IqSampleFormat,
        full_scale: f64,
        sample_rate: f64,
    },
    Shutdown,
}

#[cfg(feature = "hardware")]
struct TxWorker {
    buffer: TxBuffer,
    stop: Arc<AtomicBool>,
    control_sender: SyncSender<HardwareDeviceTxStreamControlMessage>,
    join_handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "hardware")]
impl TxWorker {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        device_id: HardwareDeviceId,
        stream_index: usize,
        device: soapysdr::Device,
        sample_format: IqSampleFormat,
        full_scale: f64,
        sample_rate: f64,
        error_sink: ErrorSink,
    ) -> Self {
        let buffer = TxBuffer::new();
        let stop = Arc::new(AtomicBool::new(false));
        let (control_sender, control_receiver) = mpsc::sync_channel(4);
        let worker_buffer = buffer.clone();
        let worker_stop = Arc::clone(&stop);
        let join_handle = spawn(move || {
            tx_worker_loop(
                device_id,
                stream_index,
                device,
                control_receiver,
                worker_buffer,
                worker_stop,
                sample_format,
                full_scale,
                sample_rate,
                error_sink,
            );
        });
        Self {
            buffer,
            stop,
            control_sender,
            join_handle: Some(join_handle),
        }
    }

    fn send_restart(&self, sample_format: IqSampleFormat, full_scale: f64, sample_rate: f64) {
        let _ = self
            .control_sender
            .try_send(HardwareDeviceTxStreamControlMessage::Restart {
                sample_format,
                full_scale,
                sample_rate,
            });
    }

    fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self
            .control_sender
            .try_send(HardwareDeviceTxStreamControlMessage::Shutdown);
        if let Some(join_handle) = self.join_handle.take() {
            let _ = join_handle.join();
        }
    }
}

#[cfg(feature = "hardware")]
impl Drop for TxWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self
            .control_sender
            .try_send(HardwareDeviceTxStreamControlMessage::Shutdown);
        if let Some(join_handle) = self.join_handle.take() {
            let _ = join_handle.join();
        }
    }
}

#[cfg(feature = "hardware")]
#[allow(clippy::too_many_arguments)]
fn tx_worker_loop(
    device_id: HardwareDeviceId,
    stream_index: usize,
    device: soapysdr::Device,
    control_receiver: Receiver<HardwareDeviceTxStreamControlMessage>,
    buffer: TxBuffer,
    stop: Arc<AtomicBool>,
    mut sample_format: IqSampleFormat,
    mut full_scale: f64,
    mut sample_rate: f64,
    error_sink: ErrorSink,
) {
    let report = |message: String| report_error(&error_sink, message);
    let describe =
        |action: &str| format!("TX stream {stream_index} on device {device_id:?} {action} failed");
    let mut stream: Option<TxStream> = None;
    let mut active = false;
    // Hardware write calls buffer samples in the driver, so an empty software
    // queue does not mean the hardware has finished transmitting. Hold the
    // stream active until the samples already written have had time to play at
    // the configured rate; otherwise the relay chatters and queued audio is
    // discarded on deactivation.
    let mut playing_until: Option<Instant> = None;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let mut restart = false;
        while let Ok(message) = control_receiver.try_recv() {
            match message {
                HardwareDeviceTxStreamControlMessage::Shutdown => {
                    if active && let Some(stream) = stream.as_mut() {
                        stream.deactivate(None).ok();
                    }
                    return;
                }
                HardwareDeviceTxStreamControlMessage::Restart {
                    sample_format: format,
                    full_scale: scale,
                    sample_rate: rate,
                } => {
                    sample_format = format;
                    full_scale = scale;
                    sample_rate = rate;
                    restart = true;
                }
            }
        }
        if restart {
            if active && let Some(stream) = stream.as_mut() {
                stream.deactivate(None).ok();
            }
            active = false;
            stream = None;
            playing_until = None;
        }
        match buffer.try_pop() {
            Some(packet) => {
                if stream.is_none() {
                    match TxStream::open(&device, stream_index, sample_format) {
                        Ok(opened) => {
                            info!(
                                "Opened TX stream {stream_index} on device {device_id:?} (format={})",
                                sample_format.as_str()
                            );
                            stream = Some(opened)
                        }
                        Err(error) => {
                            report(format!("{}: {error}", describe("open stream")));
                            thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                    }
                }
                if !active {
                    let Some(opened) = stream.as_mut() else {
                        continue;
                    };
                    match opened.activate(None) {
                        Ok(()) => {
                            info!("Activated TX stream {stream_index} on device {device_id:?}");
                            active = true
                        }
                        Err(error) => {
                            report(format!("{}: {error}", describe("activate stream")));
                            active = false;
                            stream = None;
                            continue;
                        }
                    }
                }
                if let Some(opened) = stream.as_mut() {
                    let duration = if sample_rate.is_finite() && sample_rate > 0.0 {
                        Duration::from_secs_f64(packet.len() as f64 / sample_rate)
                    } else {
                        Duration::ZERO
                    };
                    let now = Instant::now();
                    let start = playing_until.map_or(now, |until| until.max(now));
                    playing_until = Some(start + duration);
                    match opened.write_packet(&packet, sample_format, full_scale) {
                        Ok(()) => {}
                        Err(error) => {
                            report(format!("{}: {error}", describe("write stream")));
                            active = false;
                            stream = None;
                            playing_until = None;
                        }
                    }
                }
            }
            None => {
                if active {
                    let now = Instant::now();
                    if let Some(until) = playing_until
                        && now < until
                    {
                        // Keep the stream keyed while buffered audio finishes;
                        // wake early if another packet arrives.
                        let remaining = until - now;
                        buffer.wait(remaining.min(Duration::from_millis(10)));
                        continue;
                    }
                    if let Some(opened) = stream.as_mut() {
                        opened.deactivate(None).ok();
                    }
                    info!("Deactivated idle TX stream {stream_index} on device {device_id:?}");
                    active = false;
                    playing_until = None;
                }
                buffer.wait(Duration::from_millis(10));
            }
        }
    }
    if active && let Some(stream) = stream.as_mut() {
        stream.deactivate(None).ok();
    }
}

#[cfg(feature = "hardware")]
struct HardwareDeviceTxStream {
    device_id: HardwareDeviceId,
    stream_index: usize,
    device: soapysdr::Device,
    sample_rate_range: Vec<soapysdr::Range>,
    frequency_range: Vec<soapysdr::Range>,
    bandwidth_range: Vec<soapysdr::Range>,
    gains: HashMap<String, HardwareGain>,
    sample_rate_min: f64,
    sample_rate_max: f64,
    frequency_min: f64,
    frequency_max: f64,
    bandwidth_min: f64,
    bandwidth_max: f64,
    sample_rate: f64,
    frequency: f64,
    bandwidth: f64,
    sample_format: IqSampleFormat,
    full_scale: f64,
    native_sample_format: Option<IqSampleFormat>,
    native_full_scale: Option<f64>,
    available_sample_formats: Vec<IqSampleFormat>,
    active: bool,
    worker: Option<TxWorker>,
    error_sink: ErrorSink,
}

#[cfg(feature = "hardware")]
impl HardwareDeviceTxStream {
    fn new(
        device_id: HardwareDeviceId,
        device: soapysdr::Device,
        stream_index: usize,
        error_sink: ErrorSink,
    ) -> Result<Self, String> {
        let sample_rate_range = device
            .get_sample_rate_range(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("sample rate range unavailable: {error}"))?;
        let frequency_range = device
            .frequency_range(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("frequency range unavailable: {error}"))?;
        let bandwidth_range = device
            .bandwidth_range(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("bandwidth range unavailable: {error}"))?;

        let (sample_rate_min, sample_rate_max) =
            compute_range_min_max(&sample_rate_range).ok_or("no sample rate ranges reported")?;
        let (frequency_min, frequency_max) =
            compute_range_min_max(&frequency_range).ok_or("no frequency ranges reported")?;
        let (bandwidth_min, bandwidth_max) =
            compute_range_min_max(&bandwidth_range).ok_or("no bandwidth ranges reported")?;

        let gain_elements = device
            .list_gains(soapysdr::Direction::Tx, stream_index)
            .unwrap_or_default();
        let mut gains = HashMap::new();
        for gain_name in gain_elements {
            let range = device
                .gain_element_range(soapysdr::Direction::Tx, stream_index, gain_name.as_str())
                .map_err(|error| format!("gain {gain_name:?} range unavailable: {error}"))?;
            let value = device
                .gain_element(soapysdr::Direction::Tx, stream_index, gain_name.as_str())
                .map_err(|error| format!("gain {gain_name:?} value unavailable: {error}"))?;
            gains.insert(gain_name, HardwareGain { value, range });
        }

        device
            .set_sample_rate(soapysdr::Direction::Tx, stream_index, sample_rate_max)
            .ok();
        device
            .set_bandwidth(soapysdr::Direction::Tx, stream_index, bandwidth_max)
            .ok();

        let sample_rate = device
            .sample_rate(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("sample rate readback failed: {error}"))?;
        let frequency = device
            .frequency(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("frequency readback failed: {error}"))?;
        let bandwidth = device
            .bandwidth(soapysdr::Direction::Tx, stream_index)
            .map_err(|error| format!("bandwidth readback failed: {error}"))?;

        let (native_sample_format, native_full_scale) = match device
            .native_stream_format(soapysdr::Direction::Tx, stream_index)
        {
            Ok((format, full_scale)) => {
                let mapped = IqSampleFormat::from_soapy_format(format);
                let full_scale = (full_scale.is_finite() && full_scale > 0.0).then_some(full_scale);
                (mapped, full_scale)
            }
            Err(error) => {
                warn!(
                    "TX stream {stream_index} on device {device_id:?}: \
                         native stream format unavailable: {error}"
                );
                (None, None)
            }
        };
        let mut available_sample_formats: Vec<IqSampleFormat> = device
            .stream_formats(soapysdr::Direction::Tx, stream_index)
            .unwrap_or_default()
            .into_iter()
            .filter_map(IqSampleFormat::from_soapy_format)
            .collect();
        available_sample_formats.sort_by_key(|format| match format {
            IqSampleFormat::I8 => 0,
            IqSampleFormat::I16 => 1,
            IqSampleFormat::F32 => 2,
        });
        available_sample_formats.dedup();
        if available_sample_formats.is_empty() {
            if let Some(native) = native_sample_format {
                available_sample_formats.push(native);
            } else {
                available_sample_formats =
                    vec![IqSampleFormat::I8, IqSampleFormat::I16, IqSampleFormat::F32];
            }
        }
        let sample_format = native_sample_format
            .filter(|format| available_sample_formats.contains(format))
            .unwrap_or_else(|| available_sample_formats[0]);
        let full_scale =
            effective_full_scale(sample_format, None, native_sample_format, native_full_scale);

        Ok(Self {
            device_id,
            stream_index,
            device,
            sample_rate_range,
            frequency_range,
            bandwidth_range,
            gains,
            sample_rate_min,
            sample_rate_max,
            frequency_min,
            frequency_max,
            bandwidth_min,
            bandwidth_max,
            sample_rate,
            frequency,
            bandwidth,
            sample_format,
            full_scale,
            native_sample_format,
            native_full_scale,
            available_sample_formats,
            active: false,
            worker: None,
            error_sink,
        })
    }

    fn active_info(&self) -> StreamCapabilities {
        StreamCapabilities {
            sample_rate_min: self.sample_rate_min,
            sample_rate_max: self.sample_rate_max,
            frequency_min: self.frequency_min,
            frequency_max: self.frequency_max,
            bandwidth_min: self.bandwidth_min,
            bandwidth_max: self.bandwidth_max,
            native_sample_format: self.native_sample_format,
            native_full_scale: self.native_full_scale,
            available_sample_formats: self.available_sample_formats.clone(),
            gains: self
                .gains
                .iter()
                .map(|(name, gain)| {
                    (
                        name.clone(),
                        GainRange {
                            min: gain.range.minimum,
                            max: gain.range.maximum,
                        },
                    )
                })
                .collect(),
        }
    }

    fn apply_to_device(
        &self,
        sample_rate: bool,
        frequency: bool,
        bandwidth: bool,
        gains: &[(String, f64)],
    ) -> Result<(), String> {
        let describe = |action: &str| {
            format!(
                "TX stream {} on device {:?} {action} failed",
                self.stream_index, self.device_id
            )
        };
        if sample_rate {
            self.device
                .set_sample_rate(soapysdr::Direction::Tx, self.stream_index, self.sample_rate)
                .map_err(|error| format!("{}: {error}", describe("set sample rate")))?;
        }
        if frequency {
            self.device
                .set_frequency(
                    soapysdr::Direction::Tx,
                    self.stream_index,
                    self.frequency,
                    (),
                )
                .map_err(|error| format!("{}: {error}", describe("set frequency")))?;
        }
        if bandwidth {
            self.device
                .set_bandwidth(soapysdr::Direction::Tx, self.stream_index, self.bandwidth)
                .map_err(|error| format!("{}: {error}", describe("set bandwidth")))?;
        }
        for (gain_name, gain_value) in gains {
            self.device
                .set_gain_element(
                    soapysdr::Direction::Tx,
                    self.stream_index,
                    gain_name.as_str(),
                    *gain_value,
                )
                .map_err(|error| format!("{} ({gain_name}): {error}", describe("set gain")))?;
        }
        Ok(())
    }

    fn update(&mut self, params: &mut HardwareDeviceTxStreamParams) {
        let selected = params
            .sample_format
            .filter(|format| {
                self.available_sample_formats.is_empty()
                    || self.available_sample_formats.contains(format)
            })
            .or(self.native_sample_format)
            .or_else(|| self.available_sample_formats.first().copied())
            .unwrap_or(IqSampleFormat::F32);
        if selected != self.sample_format && params.full_scale == Some(self.full_scale) {
            params.full_scale = Some(effective_full_scale(
                selected,
                None,
                self.native_sample_format,
                self.native_full_scale,
            ));
        }
        let effective_scale = effective_full_scale(
            selected,
            params.full_scale,
            self.native_sample_format,
            self.native_full_scale,
        );
        params.sample_format = Some(selected);
        params.full_scale = Some(effective_scale);

        let desired_sample_rate = match params.sample_rate {
            Some(value) => snap_to_ranges(&self.sample_rate_range, value),
            None => self.sample_rate,
        };
        let desired_frequency = match params.frequency {
            Some(value) => snap_to_ranges(&self.frequency_range, value),
            None => self.frequency,
        };
        let desired_bandwidth = match params.bandwidth {
            Some(value) => snap_to_ranges(&self.bandwidth_range, value),
            None => self.bandwidth,
        };
        params.sample_rate = Some(desired_sample_rate);
        params.frequency = Some(desired_frequency);
        params.bandwidth = Some(desired_bandwidth);
        let sample_rate_changed = desired_sample_rate != self.sample_rate;
        let frequency_changed = desired_frequency != self.frequency;
        let bandwidth_changed = desired_bandwidth != self.bandwidth;

        params.gains.retain(|k, _| self.gains.contains_key(k));
        let mut gain_changes = Vec::new();
        for (gain_name, hw_gain) in &mut self.gains {
            let requested = params
                .gains
                .get(gain_name)
                .copied()
                .unwrap_or(hw_gain.value);
            let snapped = snap_to_range(&hw_gain.range, requested);
            params.gains.insert(gain_name.clone(), snapped);
            if snapped != hw_gain.value {
                hw_gain.value = snapped;
                gain_changes.push((gain_name.clone(), snapped));
            }
        }

        let format_changed = selected != self.sample_format || effective_scale != self.full_scale;
        self.sample_rate = desired_sample_rate;
        self.frequency = desired_frequency;
        self.bandwidth = desired_bandwidth;
        self.sample_format = selected;
        self.full_scale = effective_scale;
        params.runtime.capabilities = Some(self.active_info());

        let mut apply_error = None;
        if !params.active {
            if let Some(worker) = self.worker.take() {
                worker.stop();
            }
            self.active = false;
        } else if !matches!(params.runtime.state, HardwareStreamState::Error(_)) {
            let result = if !self.active {
                let all_gains: Vec<_> = self
                    .gains
                    .iter()
                    .map(|(name, gain)| (name.clone(), gain.value))
                    .collect();
                self.apply_to_device(true, true, true, &all_gains)
            } else if sample_rate_changed
                || frequency_changed
                || bandwidth_changed
                || format_changed
                || !gain_changes.is_empty()
            {
                self.apply_to_device(
                    sample_rate_changed,
                    frequency_changed,
                    bandwidth_changed,
                    &gain_changes,
                )
            } else {
                Ok(())
            };
            match result {
                Ok(()) => {
                    let was_active = self.active;
                    self.active = true;
                    if was_active {
                        if (sample_rate_changed || format_changed)
                            && let Some(worker) = &self.worker
                        {
                            worker.send_restart(
                                self.sample_format,
                                self.full_scale,
                                self.sample_rate,
                            );
                        }
                    } else {
                        self.worker = Some(TxWorker::spawn(
                            self.device_id.clone(),
                            self.stream_index,
                            self.device.clone(),
                            self.sample_format,
                            self.full_scale,
                            self.sample_rate,
                            self.error_sink.clone(),
                        ));
                    }
                }
                Err(message) => {
                    report_error(&self.error_sink, message.clone());
                    if let Some(worker) = self.worker.take() {
                        worker.stop();
                    }
                    self.active = false;
                    apply_error = Some(message);
                }
            }
        } else {
            // Preserve an error until the request is lowered and raised again.
            if let Some(worker) = self.worker.take() {
                worker.stop();
            }
            self.active = false;
        }

        if !params.active {
            params.runtime.state = HardwareStreamState::Inactive;
            params.runtime.reconfiguring = false;
        } else if let Some(message) = apply_error {
            params.runtime.state = HardwareStreamState::Error(message);
            params.runtime.reconfiguring = false;
        } else if matches!(params.runtime.state, HardwareStreamState::Error(_)) {
            // Preserve an error until the request is lowered and raised again.
            params.runtime.reconfiguring = false;
        } else if self.active {
            params.runtime.state = HardwareStreamState::Active;
            params.runtime.reconfiguring = false;
        } else {
            params.runtime.state = HardwareStreamState::Inactive;
            params.runtime.reconfiguring = false;
        }
    }
}

#[cfg(feature = "hardware")]
enum ReceiveStreamOutputMessage {
    NewStream {
        stream_id: StreamId,
        descriptor: ReceiveStreamDescriptor,
        canary: WeakCanary,
    },
}

// HELPER FUNCTIONS //

#[cfg(feature = "hardware")]
fn compute_range_min_max(ranges: &[soapysdr::Range]) -> Option<(f64, f64)> {
    if ranges.is_empty() {
        return None;
    }
    let min = ranges
        .iter()
        .map(|r| r.minimum)
        .fold(f64::INFINITY, f64::min);
    let max = ranges
        .iter()
        .map(|r| r.maximum)
        .fold(f64::NEG_INFINITY, f64::max);
    Some((min, max))
}

#[cfg(feature = "hardware")]
fn snap_to_range(range: &soapysdr::Range, mut value: f64) -> f64 {
    // Snap to the nearest discrete step if stepsize is non-zero
    if range.step > 0.0 {
        let steps_from_min = (value - range.minimum) / range.step;
        let rounded_steps = steps_from_min.round();
        value = range.minimum + (rounded_steps * range.step);
    }

    // Clamp to the desired range
    value.clamp(range.minimum, range.maximum)
}

#[cfg(feature = "hardware")]
fn snap_to_ranges(ranges: &[soapysdr::Range], value: f64) -> f64 {
    if ranges.is_empty() {
        return value;
    }

    // Find the closest range by checking distance to both min and max

    let (closest_range, _) = ranges
        .iter()
        .map(|range| {
            let dist_to_min = (value - range.minimum).abs();
            let dist_to_max = (value - range.maximum).abs();
            let dist_to_range = if value < range.minimum {
                dist_to_min
            } else if value > range.maximum {
                dist_to_max
            } else {
                0.0 // value is within range
            };
            (range, dist_to_range)
        })
        .min_by(|(_, dist_a), (_, dist_b)| dist_a.total_cmp(dist_b))
        .unwrap();

    snap_to_range(closest_range, value)
}

#[cfg(test)]
mod identity_tests {
    use super::*;

    fn info(device_type: &str, product: Option<&str>, serial: Option<&str>) -> HardwareDeviceInfo {
        HardwareDeviceInfo {
            device_type: device_type.to_string(),
            product: product.map(ToOwned::to_owned),
            serial: serial.map(ToOwned::to_owned),
        }
    }

    #[test]
    fn names_use_the_minimal_unambiguous_identity() {
        let one = vec![(
            "a".to_string(),
            info("rtlsdr", Some("Nooelec NESDR SMArt"), Some("23")),
        )];
        assert_eq!(minimal_device_name("a", &one[0].1, &one), "RTL-SDR");

        let different_products = vec![
            (
                "a".to_string(),
                info("rtlsdr", Some("Nooelec NESDR SMArt"), Some("23")),
            ),
            (
                "b".to_string(),
                info("rtlsdr", Some("Realtek RTL2838UHIDIR"), Some("24")),
            ),
        ];
        assert_eq!(
            minimal_device_name("a", &different_products[0].1, &different_products),
            "Nooelec NESDR SMArt"
        );
        assert_eq!(
            minimal_device_name("b", &different_products[1].1, &different_products),
            "Realtek RTL2838UHIDIR"
        );

        let same_product = vec![
            (
                "a".to_string(),
                info("rtlsdr", Some("RTL2838UHIDIR"), Some("00000023")),
            ),
            (
                "b".to_string(),
                info("rtlsdr", Some("RTL2838UHIDIR"), Some("00000024")),
            ),
        ];
        assert_eq!(
            minimal_device_name("a", &same_product[0].1, &same_product),
            "RTL2838UHIDIR (3)"
        );
        assert_eq!(
            minimal_device_name("b", &same_product[1].1, &same_product),
            "RTL2838UHIDIR (4)"
        );

        let shared_tail = vec![
            (
                "a".to_string(),
                info("rtlsdr", Some("RTL2838UHIDIR"), Some("000123")),
            ),
            (
                "b".to_string(),
                info("rtlsdr", Some("RTL2838UHIDIR"), Some("000223")),
            ),
        ];
        assert_eq!(
            minimal_device_name("a", &shared_tail[0].1, &shared_tail),
            "RTL2838UHIDIR (123)"
        );
        assert_eq!(
            minimal_device_name("b", &shared_tail[1].1, &shared_tail),
            "RTL2838UHIDIR (223)"
        );
    }

    #[test]
    fn matching_uses_the_lowest_unambiguous_tier() {
        let live = vec![(
            "new-id".to_string(),
            info("rtlsdr", Some("Other Product"), Some("999")),
        )];
        let saved = vec![(
            "old-id".to_string(),
            info("rtlsdr", Some("Nooelec NESDR SMArt"), Some("23")),
        )];
        let matches = match_saved_device_ids(&live, &saved);
        assert_eq!(matches.get("new-id"), Some(&"old-id".to_string()));

        let live = vec![
            (
                "live-a".to_string(),
                info("rtlsdr", Some("Product A"), Some("90")),
            ),
            (
                "live-b".to_string(),
                info("rtlsdr", Some("Product B"), Some("91")),
            ),
        ];
        let saved = vec![
            (
                "saved-a".to_string(),
                info("rtlsdr", Some("Product A"), Some("1")),
            ),
            (
                "saved-b".to_string(),
                info("rtlsdr", Some("Product B"), Some("2")),
            ),
        ];
        let matches = match_saved_device_ids(&live, &saved);
        assert_eq!(matches.get("live-a"), Some(&"saved-a".to_string()));
        assert_eq!(matches.get("live-b"), Some(&"saved-b".to_string()));

        let live = vec![
            (
                "live-1".to_string(),
                info("rtlsdr", Some("Product A"), Some("1")),
            ),
            (
                "live-2".to_string(),
                info("rtlsdr", Some("Product A"), Some("2")),
            ),
        ];
        let saved = vec![
            (
                "saved-2".to_string(),
                info("rtlsdr", Some("Product A"), Some("2")),
            ),
            (
                "saved-1".to_string(),
                info("rtlsdr", Some("Product A"), Some("1")),
            ),
        ];
        let matches = match_saved_device_ids(&live, &saved);
        assert_eq!(matches.get("live-1"), Some(&"saved-1".to_string()));
        assert_eq!(matches.get("live-2"), Some(&"saved-2".to_string()));
    }

    #[test]
    fn tx_buffer_preserves_packet_order_and_clears() {
        let buffer = TxBuffer::new();
        assert!(buffer.is_empty());
        buffer.push(vec![Complex::new(1.0, 2.0)]);
        buffer.push(vec![Complex::new(3.0, 4.0)]);
        assert_eq!(buffer.len(), 2);
        assert_eq!(buffer.try_pop(), Some(vec![Complex::new(1.0, 2.0)]));
        assert_eq!(buffer.try_pop(), Some(vec![Complex::new(3.0, 4.0)]));
        assert_eq!(buffer.try_pop(), None);
        buffer.push(vec![Complex::new(5.0, 6.0)]);
        buffer.clear();
        assert!(buffer.is_empty());
    }

    #[test]
    fn product_name_combines_manufacturer_and_product_once() {
        let combined = device_info_from_fields(
            Some("rtlsdr"),
            Some("Nooelec"),
            Some("NESDR SMArt"),
            None,
            Some("23"),
        );
        assert_eq!(combined.product.as_deref(), Some("Nooelec NESDR SMArt"));
        let already_qualified = device_info_from_fields(
            Some("rtlsdr"),
            Some("Nooelec"),
            Some("Nooelec NESDR SMArt"),
            None,
            Some("23"),
        );
        assert_eq!(
            already_qualified.product.as_deref(),
            Some("Nooelec NESDR SMArt")
        );
    }
}

#[cfg(all(test, feature = "hardware"))]
mod tests {
    use super::*;

    /// A SoapySDR argument string that cannot resolve to a real driver, so the
    /// device-open path fails without requiring radio hardware.
    const MISSING_DEVICE_ARGS: &str = "driver=sdr-headless-ticket-0044-missing";

    fn hardware_with_missing_device() -> (Hardware, HardwareDeviceId) {
        let mut hardware = Hardware::new();
        let device_id = MISSING_DEVICE_ARGS.to_string();
        hardware.devices.insert(
            device_id.clone(),
            HardwareDevice::new(
                device_id.clone(),
                MISSING_DEVICE_ARGS.into(),
                hardware.receive_stream_sender.clone(),
                hardware.receive_stream_id_factory.clone(),
                hardware.error_sink.clone(),
                hardware.chunk_sink.clone(),
                hardware.batch_target_ms.clone(),
            ),
        );
        (hardware, device_id)
    }

    #[test]
    fn missing_device_activation_reports_an_error_instead_of_panicking() {
        let (mut hardware, device_id) = hardware_with_missing_device();
        let mut params = HardwareParams {
            enumerate: false,
            devices: HashMap::from([(device_id.clone(), HardwareDeviceParams::default())]),
        };
        assert!(params.devices[&device_id].active);

        let result = hardware.update(&mut params);

        assert!(result.active_streams.is_empty());
        let error = hardware
            .last_error()
            .expect("a failed activation must be reported through last_error");
        assert!(
            error.contains("activation failed"),
            "unexpected hardware error: {error}"
        );
        assert!(params.devices[&device_id].active);
        assert!(matches!(
            params.devices[&device_id].state,
            HardwareDeviceState::Error(_)
        ));
        assert!(params.devices[&device_id].rx_streams.is_empty());

        // A second tick must not panic or spawn a retry storm; the device stays
        // inactive and the recorded error remains visible.
        hardware.update(&mut params);
        assert!(
            hardware.last_error().is_some(),
            "the failure should remain visible"
        );
        hardware.shutdown();
    }

    #[test]
    fn synthetic_sink_records_quantized_packets_while_active() {
        let mut sink = SyntheticSink::with_sample_rate(100_000.0);
        let mut params = HardwareParams::default();
        sink.update(&mut params);
        let device = params.devices.get_mut(SyntheticSink::DEVICE_ID).unwrap();
        let tx = &mut device.tx_streams[0];
        assert!(!tx.active);
        assert_eq!(tx.sample_rate, Some(100_000.0));
        let inactive_packet = vec![Complex::new(0.5f32, 0.0)];
        assert!(!sink.push_tx_packet(
            &SyntheticSink::DEVICE_ID.to_string(),
            0,
            inactive_packet.clone()
        ));

        let tx = &mut params
            .devices
            .get_mut(SyntheticSink::DEVICE_ID)
            .unwrap()
            .tx_streams[0];
        tx.active = true;
        tx.sample_format = Some(IqSampleFormat::I8);
        tx.full_scale = Some(128.0);
        sink.update(&mut params);
        let tx = &params.devices[SyntheticSink::DEVICE_ID].tx_streams[0];
        assert_eq!(tx.runtime.state, HardwareStreamState::Active);
        assert_eq!(tx.sample_format, Some(IqSampleFormat::I8));

        let first = vec![Complex::new(0.4f32, -0.2), Complex::new(1.5, -1.5)];
        let second = vec![Complex::new(0.0f32, 0.25)];
        assert!(sink.push_tx_packet(&SyntheticSink::DEVICE_ID.to_string(), 0, first.clone()));
        assert!(sink.push_tx_packet(&SyntheticSink::DEVICE_ID.to_string(), 0, second.clone()));
        let handle = sink.tx_packets_handle();
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while handle.lock().unwrap().len() < 2 && std::time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        let packets = sink.tx_packets();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].len(), first.len());
        assert_eq!(packets[1].len(), second.len());
        let quantized = |value: f32| (value * 128.0).round().clamp(-128.0, 127.0) / 128.0;
        assert_eq!(packets[0][0], Complex::new(quantized(0.4), quantized(-0.2)));
        assert_eq!(packets[0][1], Complex::new(quantized(1.5), quantized(-1.5)));
        assert_eq!(packets[1][0], Complex::new(quantized(0.0), quantized(0.25)));

        let tx = &mut params
            .devices
            .get_mut(SyntheticSink::DEVICE_ID)
            .unwrap()
            .tx_streams[0];
        tx.active = false;
        sink.update(&mut params);
        assert!(!sink.push_tx_packet(
            &SyntheticSink::DEVICE_ID.to_string(),
            0,
            vec![Complex::new(0.1, 0.1)]
        ));
        sink.clear_tx_output();
        assert!(sink.tx_packets().is_empty());
    }
}
