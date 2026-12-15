use crate::id_factory::IdFactory;
use chrono::{DateTime, Utc};
use log::{info, warn};
use num_complex::Complex;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{JoinHandle, spawn};
use std::{mem, thread};

const STREAM_MESSAGE_CAPACITY: usize = 1024;
const CONTROL_MESSAGE_CAPACITY: usize = 64;
const STREAM_READ_TIMEOUT: f64 = 1.;
const STREAM_CHUNK_PERIOD: f64 = 0.005; // 200 per second
const SHUTDOWN_POLLING_PERIOD: f64 = 0.01;

/// Shared slot for the most recent hardware failure.
///
/// Stream worker threads cannot reach `Hardware` directly (and must not block
/// on it), so they publish failures here. `Hardware::update` drains the slot
/// into `last_error`, which frontends report through `hardware_state_json`.
type ErrorSink = Arc<Mutex<Option<String>>>;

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

type Canary = Arc<()>;
type WeakCanary = Weak<()>;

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
    pub chunks: Vec<ReceiveStreamChunk>,
}

#[derive(Debug)]
pub struct ReceiveStreamChunk {
    pub stream_id: StreamId,
    pub time: DateTime<Utc>,
    pub chunk: RawIqSamples,
}

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub enum RawIqSamples {
    CS8(Box<[Complex<i8>]>),
    CF32(Box<[Complex<f32>]>),
}

impl RawIqSamples {
    pub fn to_cf32(&self) {}
}

impl std::fmt::Debug for RawIqSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CS8(arg0) => write!(f, "[Complex<i8>; {}]", arg0.len()),
            Self::CF32(arg0) => write!(f, "[Complex<f32>; {}]", arg0.len()),
        }
    }
}

enum RxStream {
    CS8(soapysdr::RxStream<Complex<i8>>),
    CF32(soapysdr::RxStream<Complex<f32>>),
}

impl RxStream {
    fn activate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            RxStream::CS8(stream) => stream.activate(time_ns),
            RxStream::CF32(stream) => stream.activate(time_ns),
        }
    }
    fn deactivate(&mut self, time_ns: Option<i64>) -> Result<(), soapysdr::Error> {
        match self {
            RxStream::CS8(stream) => stream.deactivate(time_ns),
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
            (RxStream::CF32(stream), RawIqSamples::CF32(buffer)) => {
                stream.read(&mut [&mut buffer[buffer_start..]], timeout_us)
            }
            _ => panic!("Stream format does not match buffer format"),
        }
    }
    fn create_buffer(&self, size: usize) -> RawIqSamples {
        match self {
            RxStream::CS8(_) => RawIqSamples::CS8(vec![Complex::ZERO; size].into_boxed_slice()),
            RxStream::CF32(_) => RawIqSamples::CF32(vec![Complex::ZERO; size].into_boxed_slice()),
        }
    }
}

#[derive(Debug)]
pub struct RawStreamChunk {
    pub time: DateTime<Utc>,
    pub iq_data: RawIqSamples,
}

// PARAMS //

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
pub struct HardwareDeviceParams {
    pub active: bool,
    pub rx_streams: Vec<HardwareDeviceRxStreamParams>,
    pub tx_streams: Vec<HardwareDeviceTxStreamParams>,
}

impl Default for HardwareDeviceParams {
    fn default() -> Self {
        Self {
            active: true,
            rx_streams: Default::default(),
            tx_streams: Default::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareDeviceRxStreamParams {
    pub active: bool,
    pub sample_rate: Option<f64>,
    pub frequency: Option<f64>,
    pub bandwidth: Option<f64>,
    pub gains: HashMap<String, GainParams>,
    pub sample_rate_min: f64,
    pub sample_rate_max: f64,
    pub frequency_min: f64,
    pub frequency_max: f64,
    pub bandwidth_min: f64,
    pub bandwidth_max: f64,
}

impl Default for HardwareDeviceRxStreamParams {
    fn default() -> Self {
        Self {
            active: true,
            sample_rate: None,
            frequency: None,
            bandwidth: None,
            gains: Default::default(),
            sample_rate_min: 0.,
            sample_rate_max: 0.,
            frequency_min: 0.,
            frequency_max: 0.,
            bandwidth_min: 0.,
            bandwidth_max: 0.,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GainParams {
    pub value: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, Default)]
pub struct HardwareDeviceTxStreamParams {
    pub active: bool,
    pub sample_rate: f64,
    pub frequency: f64,
    pub bandwidth: f64,
}

// HARDWARE //

/// A source of IQ chunks that the core can poll every tick.
///
/// `Hardware` is the SoapySDR-backed implementation. `SyntheticSource` is a
/// deterministic replacement for headless tests; both feed the same document
/// recording path, so the core does not depend on a radio being present.
pub trait SignalSource {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult;

    /// Stop capture and release resources. Consumes the source so a failed
    /// or missing device cannot be polled again.
    fn shutdown(self: Box<Self>);

    /// The last error reported by the source, if any. Hardware failures are
    /// reported through this instead of panicking.
    fn last_error(&self) -> Option<String> {
        None
    }
}

pub struct Hardware {
    devices: HashMap<HardwareDeviceId, HardwareDevice>,
    receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    receive_stream_receiver: Receiver<ReceiveStreamOutputMessage>,
    receive_stream_id_factory: Arc<Mutex<IdFactory>>,
    active_receive_streams: BTreeMap<StreamId, (Arc<ReceiveStreamDescriptor>, WeakCanary)>,
    last_error: Option<String>,
    error_sink: ErrorSink,
}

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
                        if self.devices.iter().any(|(id, _)| id == &enumerated_id) {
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
        params.devices.retain(|id, _| self.devices.contains_key(id));

        // Call update on each device
        for (id, device_params) in params.devices.iter_mut() {
            if let Some(device) = self.devices.get_mut(id) {
                device.update(device_params);
            }
        }

        // Publish failures recorded by device and stream threads.
        if let Ok(mut slot) = self.error_sink.lock() {
            if let Some(message) = slot.take() {
                self.last_error = Some(message);
            }
        }

        // Close out any streams whose canaries have died
        self.active_receive_streams
            .retain(|_, (_, canary)| canary.upgrade().is_some());

        // Collect chunks & insert new canaries
        let mut chunks = vec![];
        for msg in self.receive_stream_receiver.try_iter() {
            match msg {
                ReceiveStreamOutputMessage::NewStream {
                    stream_id,
                    descriptor,
                    canary,
                } => {
                    self.active_receive_streams
                        .insert(stream_id, (Arc::new(descriptor), canary));
                }
                ReceiveStreamOutputMessage::Chunk { chunk, _canary } => {
                    chunks.push(chunk);
                }
            }
        }

        // Remove canary field when returning the result
        let active_streams: Vec<_> = self
            .active_receive_streams
            .iter()
            .map(|(stream_id, (descriptor, _canary))| (*stream_id, descriptor.clone()))
            .collect();

        HardwareResult {
            active_streams,
            chunks,
        }
    }

    pub fn shutdown(mut self) {
        let polling_period = std::time::Duration::from_secs_f64(SHUTDOWN_POLLING_PERIOD);
        let mut params = HardwareParams {
            enumerate: false,
            ..Default::default()
        };
        self.update(&mut params);
        for device in &mut params.devices.values_mut() {
            device.active = false;
        }
        self.update(&mut params);
        while !self
            .devices
            .values()
            .all(|device| matches!(device.active, HardwareState::Inactive))
        {
            thread::sleep(polling_period);
            self.update(&mut params);
        }
    }
}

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
}

/// A deterministic, file-free IQ source for headless tests and for running the
/// core without a radio. It presents one 2.4 MSPS receive stream centered at
/// 100 MHz.
///
/// `new` emits exactly one chunk per `update` call, which keeps unit tests
/// fast and deterministic. `realtime` instead emits chunks in proportion to
/// elapsed wall-clock time, so a recording's clip duration matches the
/// requested duration even though no radio is present.
pub struct SyntheticSource {
    stream_id: StreamId,
    descriptor: Arc<ReceiveStreamDescriptor>,
    started_at: DateTime<Utc>,
    sample_index: usize,
    chunk_size: usize,
    active: bool,
    realtime: bool,
    last_update: DateTime<Utc>,
    pending_seconds: f64,
    frequency: f64,
    sample_rate: f64,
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
    /// duration tests and by `sdr-headless --source synthetic --record-seconds`.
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
            sample_index: 0,
            chunk_size,
            active: true,
            realtime,
            last_update: started_at,
            pending_seconds: 0.0,
            frequency: Self::FREQUENCY,
            sample_rate: Self::SAMPLE_RATE,
        }
    }

    fn ensure_params(&self, params: &mut HardwareParams) {
        params.enumerate = false;
        let device = params
            .devices
            .entry(Self::DEVICE_ID.to_string())
            .or_default();
        if device.rx_streams.is_empty() {
            let mut stream = HardwareDeviceRxStreamParams {
                sample_rate: Some(self.sample_rate),
                frequency: Some(self.frequency),
                bandwidth: Some(self.sample_rate),
                ..Default::default()
            };
            // Wide ranges so agents and tests can retune without a radio.
            stream.sample_rate_min = 1.0;
            stream.sample_rate_max = 100_000_000.0;
            stream.frequency_min = 0.0;
            stream.frequency_max = 6_000_000_000.0;
            stream.bandwidth_min = 1.0;
            stream.bandwidth_max = 100_000_000.0;
            for (name, value) in [("AMP", 0.0), ("LNA", 16.0), ("VGA", 20.0)] {
                stream.gains.insert(
                    name.to_string(),
                    GainParams {
                        value,
                        min: 0.0,
                        max: 40.0,
                    },
                );
            }
            device.rx_streams.push(stream);
        }
    }

    /// Reflect configuration changes made through `HardwareParams` back into
    /// the emitted stream, as the SoapySDR source does for real hardware.
    fn sync_from_params(&mut self, params: &HardwareParams) {
        let Some(device) = params.devices.get(Self::DEVICE_ID) else {
            self.active = false;
            return;
        };
        let Some(stream) = device.rx_streams.first() else {
            self.active = false;
            return;
        };
        if let Some(frequency) = stream.frequency {
            self.frequency = frequency;
        }
        if let Some(sample_rate) = stream.sample_rate {
            self.sample_rate = sample_rate.max(1.0);
        }
        self.active = device.active && stream.active;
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
    }

    fn make_chunk(&mut self, time: DateTime<Utc>) -> ReceiveStreamChunk {
        // Deterministic unit-amplitude complex tone plus a slow ramp, so tests
        // can reproduce the same samples on every run.
        let data: Box<[Complex<f32>]> = (0..self.chunk_size)
            .map(|i| {
                let phase = (self.sample_index + i) as f32 * 0.01;
                Complex::new(0.5 * phase.sin(), 0.5 * phase.cos())
            })
            .collect();
        self.sample_index += self.chunk_size;
        ReceiveStreamChunk {
            stream_id: self.stream_id,
            time,
            chunk: RawIqSamples::CF32(data),
        }
    }

    fn chunk(&mut self) -> ReceiveStreamChunk {
        let elapsed_ns = (self.sample_index as f64 * 1e9 / self.sample_rate).round() as i64;
        let time = self.started_at + chrono::Duration::nanoseconds(elapsed_ns);
        self.make_chunk(time)
    }

    /// Emit enough chunks to cover the wall-clock time since the last update.
    fn realtime_chunks(&mut self) -> Vec<ReceiveStreamChunk> {
        let now = Utc::now();
        let elapsed = now
            .signed_duration_since(self.last_update)
            .as_seconds_f64()
            .max(0.0);
        self.last_update = now;

        self.pending_seconds += elapsed;
        let period = self.chunk_size as f64 / self.sample_rate;
        let mut count = (self.pending_seconds / period).floor() as usize;
        if self.sample_index == 0 && count == 0 {
            // Deliver the first chunk promptly so a short capture is not empty.
            count = 1;
        }
        count = count.min(Self::MAX_REALTIME_BURST);
        self.pending_seconds = (self.pending_seconds - count as f64 * period).max(0.0);
        (0..count).map(|_| self.make_chunk(now)).collect()
    }
}

impl SignalSource for SyntheticSource {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        self.ensure_params(params);
        self.sync_from_params(params);

        if self.active {
            let chunks = if self.realtime {
                self.realtime_chunks()
            } else {
                vec![self.chunk()]
            };
            HardwareResult {
                active_streams: vec![(self.stream_id, self.descriptor.clone())],
                chunks,
            }
        } else {
            // Reset the realtime clock so reactivation does not replay the
            // time spent inactive as a burst.
            self.last_update = Utc::now();
            self.pending_seconds = 0.0;
            HardwareResult {
                active_streams: vec![],
                chunks: vec![],
            }
        }
    }

    fn shutdown(self: Box<Self>) {}
}

struct HardwareDevice {
    device_id: HardwareDeviceId,
    args: soapysdr::Args,
    active: HardwareState<ActiveHardwareDevice>,
    receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    receive_stream_id_factory: Arc<Mutex<IdFactory>>,
    error_sink: ErrorSink,
}

enum HardwareState<T> {
    Inactive,
    Active(T),
    ShuttingDown(T),
}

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

struct ActiveHardwareDevice {
    rx_streams: Vec<HardwareDeviceRxStream>,
    tx_streams: Vec<HardwareDeviceTxStream>,
}

impl HardwareDevice {
    fn new(
        device_id: HardwareDeviceId,
        args: soapysdr::Args,
        receive_stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        receive_stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
    ) -> Self {
        HardwareDevice {
            device_id,
            args,
            active: HardwareState::Inactive,
            receive_stream_sender,
            receive_stream_id_factory,
            error_sink,
        }
    }

    /// Open the device and construct its streams.
    ///
    /// Any failure is returned to the caller, which reports it through the
    /// error sink and leaves the device inactive instead of panicking.
    fn open(&self) -> Result<ActiveHardwareDevice, String> {
        let device = soapysdr::Device::new(format!("{}", self.args).as_str())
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
                )
                .map_err(|error| format!("RX channel {i} setup failed: {error}"))?,
            );
        }

        let tx_streams = (0..num_tx)
            .map(|i| HardwareDeviceTxStream::new(i, device.clone()))
            .collect();

        Ok(ActiveHardwareDevice {
            rx_streams,
            tx_streams,
        })
    }

    fn update(&mut self, params: &mut HardwareDeviceParams) {
        match &self.active {
            // Handle state transitions
            HardwareState::Inactive => {
                if params.active {
                    // Create a new device
                    match self.open() {
                        Ok(active) => self.active = HardwareState::Active(active),
                        Err(error) => {
                            report_error(
                                &self.error_sink,
                                format!(
                                    "hardware device {} activation failed: {error}",
                                    self.device_id
                                ),
                            );
                            // Do not retry every tick; this also keeps the
                            // error visible instead of spamming a new failure.
                            params.active = false;
                        }
                    }
                }
            }
            HardwareState::Active(_) => {
                if !params.active {
                    self.active.shutdown();
                }
            }
            HardwareState::ShuttingDown(active) => {
                if active
                    .rx_streams
                    .iter()
                    .all(|channel| matches!(channel.active, HardwareState::Inactive))
                // && active
                //    .tx_channels
                //    .iter()
                //    .all(|channel| matches!(channel.active, HardwareState::Inactive))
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
    }
}

struct ActiveHardwareDeviceRxStream {
    join_handle: JoinHandle<()>,
    control_sender: SyncSender<HardwareDeviceRxStreamControlMessage>,
}

enum HardwareDeviceRxStreamControlMessage {
    SetSampleRate(f64),
    SetFrequency(f64),
    SetBandwidth(f64),
    SetGain(String, f64),
    Shutdown,
}

#[derive(Clone, Debug)]
struct HardwareGain {
    value: f64,
    range: soapysdr::Range,
}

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
    stream_sender: SyncSender<ReceiveStreamOutputMessage>,
    stream_id_factory: Arc<Mutex<IdFactory>>,
    error_sink: ErrorSink,
}

impl HardwareDeviceRxStream {
    fn new(
        device_id: HardwareDeviceId,
        device: soapysdr::Device,
        stream_index: usize,
        stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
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
            gains,
            stream_sender,
            stream_id_factory,
            error_sink,
        })
    }

    fn update(&mut self, params: &mut HardwareDeviceRxStreamParams) {
        match &self.active {
            // Handle state transitions
            HardwareState::Inactive => {
                if params.active {
                    // Start new thread
                    let device_id = self.device_id.clone();
                    let stream_index = self.stream_index;
                    let device = self.device.clone();
                    let (control_sender, control_receiver) =
                        mpsc::sync_channel(CONTROL_MESSAGE_CAPACITY);
                    let sample_rate = self.sample_rate;
                    let frequency = self.frequency;
                    let bandwidth = self.bandwidth;
                    let gains = self.gains.clone();
                    let stream_sender = self.stream_sender.clone();
                    let stream_id_factory = self.stream_id_factory.clone();
                    let error_sink = self.error_sink.clone();
                    let join_handle = spawn(move || {
                        Self::process(
                            device_id,
                            stream_index,
                            device,
                            control_receiver,
                            sample_rate,
                            frequency,
                            bandwidth,
                            gains,
                            stream_sender,
                            stream_id_factory,
                            error_sink,
                        );
                    });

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
                    self.active.shutdown();
                } else if active.join_handle.is_finished() {
                    self.active.shutdown();
                    let active = self.active.deactivate();
                    match active.join_handle.join() {
                        Err(e) => {
                            report_error(
                                &self.error_sink,
                                format!("RX stream {} worker panicked: {e:?}", self.stream_index),
                            );
                        }
                        Ok(()) => {
                            eprintln!("Radio RX thread terminated unexpectedly");
                        }
                    }
                }
            }
            HardwareState::ShuttingDown(active) => {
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
                }
            }
        };

        // Update params:

        // Always write min/max values to params
        params.sample_rate_min = self.sample_rate_min;
        params.sample_rate_max = self.sample_rate_max;
        params.frequency_min = self.frequency_min;
        params.frequency_max = self.frequency_max;
        params.bandwidth_min = self.bandwidth_min;
        params.bandwidth_max = self.bandwidth_max;

        // If params has None values, assign from hardware struct
        if params.sample_rate.is_none() {
            params.sample_rate = Some(self.sample_rate);
        }
        if params.frequency.is_none() {
            params.frequency = Some(self.frequency);
        }
        if params.bandwidth.is_none() {
            params.bandwidth = Some(self.bandwidth);
        }

        if matches!(self.active, HardwareState::ShuttingDown(_)) {
            // It is not valid for active = true
            // while we are shutting down
            params.active = false;
        }

        // Snap any values in parameters to the nearest valid option
        // Only run snap_to_ranges if the given parameter has changed
        if self.sample_rate != params.sample_rate.unwrap() {
            params.sample_rate = Some(snap_to_ranges(
                &self.sample_rate_range,
                params.sample_rate.unwrap(),
            ));
        }

        if self.frequency != params.frequency.unwrap() {
            params.frequency = Some(snap_to_ranges(
                &self.frequency_range,
                params.frequency.unwrap(),
            ));
        }

        if self.bandwidth != params.bandwidth.unwrap() {
            params.bandwidth = Some(snap_to_ranges(
                &self.bandwidth_range,
                params.bandwidth.unwrap(),
            ));
        }

        // If parameters have changed, send message
        if params.sample_rate.unwrap() != self.sample_rate {
            self.sample_rate = params.sample_rate.unwrap();
            if let HardwareState::Active(active) = &self.active {
                if let Err(error) =
                    active
                        .control_sender
                        .send(HardwareDeviceRxStreamControlMessage::SetSampleRate(
                            self.sample_rate,
                        ))
                {
                    report_error(
                        &self.error_sink,
                        format!(
                            "RX stream {} control channel closed: {error}",
                            self.stream_index
                        ),
                    );
                }
            }
        }
        if params.frequency.unwrap() != self.frequency {
            self.frequency = params.frequency.unwrap();
            if let HardwareState::Active(active) = &self.active {
                if let Err(error) =
                    active
                        .control_sender
                        .send(HardwareDeviceRxStreamControlMessage::SetFrequency(
                            self.frequency,
                        ))
                {
                    report_error(
                        &self.error_sink,
                        format!(
                            "RX stream {} control channel closed: {error}",
                            self.stream_index
                        ),
                    );
                }
            }
        }
        if params.bandwidth.unwrap() != self.bandwidth {
            self.bandwidth = params.bandwidth.unwrap();
            if let HardwareState::Active(active) = &self.active {
                if let Err(error) =
                    active
                        .control_sender
                        .send(HardwareDeviceRxStreamControlMessage::SetBandwidth(
                            self.bandwidth,
                        ))
                {
                    report_error(
                        &self.error_sink,
                        format!(
                            "RX stream {} control channel closed: {error}",
                            self.stream_index
                        ),
                    );
                }
            }
        }

        // Retain only gain elements in params that are present in the hardware
        params.gains.retain(|k, _| self.gains.contains_key(k));
        // Update gains in params & populate any missing ones
        for (gain_name, hw_gain) in &mut self.gains {
            match params.gains.entry(gain_name.to_string()) {
                Entry::Occupied(mut e) => {
                    let params = e.get_mut();
                    // Always set min & max
                    params.min = hw_gain.range.minimum;
                    params.max = hw_gain.range.maximum;
                    // If value has changed, snap it
                    if params.value != hw_gain.value {
                        let snapped_value = snap_to_range(&hw_gain.range, params.value);
                        params.value = snapped_value;

                        // After snapping, if value has changed, send message to the hardware
                        if params.value != hw_gain.value {
                            hw_gain.value = params.value;
                            if let HardwareState::Active(active) = &self.active {
                                if let Err(error) = active.control_sender.send(
                                    HardwareDeviceRxStreamControlMessage::SetGain(
                                        gain_name.to_string(),
                                        hw_gain.value,
                                    ),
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
                        }
                    }
                }
                Entry::Vacant(e) => {
                    e.insert(GainParams {
                        value: hw_gain.value,
                        min: hw_gain.range.minimum,
                        max: hw_gain.range.maximum,
                    });
                }
            }
        }
    }

    fn process(
        device_id: HardwareDeviceId,
        stream_index: usize,
        device: soapysdr::Device,
        control_receiver: Receiver<HardwareDeviceRxStreamControlMessage>,
        mut sample_rate: f64,
        mut frequency: f64,
        mut bandwidth: f64,
        gains: HashMap<String, HardwareGain>,
        stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        stream_id_factory: Arc<Mutex<IdFactory>>,
        error_sink: ErrorSink,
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

            info!("Opening stream");
            let (format, full_scale) =
                match device.native_stream_format(soapysdr::Direction::Rx, stream_index) {
                    Ok(format) => format,
                    Err(error) => {
                        report(format!(
                            "{}: {error}",
                            describe("query native stream format")
                        ));
                        break 'outer;
                    }
                };

            let mut stream = match (format, full_scale) {
                (soapysdr::Format::CS8, 128.) => {
                    match device.rx_stream::<Complex<i8>>(&[stream_index]) {
                        Ok(stream) => RxStream::CS8(stream),
                        Err(error) => {
                            report(format!("{}: {error}", describe("open CS8 stream")));
                            break 'outer;
                        }
                    }
                }
                (soapysdr::Format::CF32, 1.) => {
                    match device.rx_stream::<Complex<f32>>(&[stream_index]) {
                        Ok(stream) => RxStream::CF32(stream),
                        Err(error) => {
                            report(format!("{}: {error}", describe("open CF32 stream")));
                            break 'outer;
                        }
                    }
                }
                _ => {
                    report(describe(&format!(
                        "open stream (unhandled format {format:?}, full-scale={full_scale})"
                    )));
                    break 'outer;
                }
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
                let descriptor = ReceiveStreamDescriptor {
                    device_id: device_id.clone(),
                    stream_index,
                    frequency,
                    sample_rate,
                    start_time,
                    chunk_size,
                };

                if stream_sender
                    .send(ReceiveStreamOutputMessage::NewStream {
                        stream_id,
                        descriptor,
                        canary: Canary::downgrade(&canary),
                    })
                    .is_err()
                {
                    // The consumer is gone (shutdown); stop quietly.
                    break 'outer;
                }

                let buffer_size = (sample_rate * STREAM_CHUNK_PERIOD).round() as usize;
                info!(
                    "Hardware channel parameters: sample_rate={sample_rate:?}, frequency={frequency:?}, bandwidth={bandwidth:?}, buffer_size={buffer_size:?}"
                );
                let mut buffer = stream.create_buffer(buffer_size);
                let mut buffer_ix = 0;

                // Inner loop for data reading
                'inner: loop {
                    {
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

                    let stream_read =
                        stream.read(&mut buffer, buffer_ix, (STREAM_READ_TIMEOUT * 1e6) as i64);
                    let time = Utc::now();

                    match stream_read {
                        Ok(len) => {
                            buffer_ix += len;
                            if buffer_ix >= buffer_size {
                                // TODO: peak monitoring & offset correction
                                let chunk =
                                    mem::replace(&mut buffer, stream.create_buffer(buffer_size));
                                if stream_sender
                                    .send(ReceiveStreamOutputMessage::Chunk {
                                        chunk: ReceiveStreamChunk {
                                            stream_id,
                                            time,
                                            chunk,
                                        },
                                        _canary: canary.clone(),
                                    })
                                    .is_err()
                                {
                                    // The consumer is gone (shutdown); stop quietly.
                                    break 'outer;
                                }
                                buffer_ix = 0;
                            }
                        }
                        Err(e) => {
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

struct HardwareDeviceTxStream {
    _stream_index: usize,
    _device: soapysdr::Device,
}

impl HardwareDeviceTxStream {
    fn new(stream_index: usize, device: soapysdr::Device) -> Self {
        Self {
            _stream_index: stream_index,
            _device: device,
        }
    }
    fn update(&mut self, _params: &mut HardwareDeviceTxStreamParams) {}
}

enum ReceiveStreamOutputMessage {
    NewStream {
        stream_id: StreamId,
        descriptor: ReceiveStreamDescriptor,
        canary: WeakCanary,
    },
    Chunk {
        chunk: ReceiveStreamChunk,
        _canary: Canary, // Needed so that messages in the queue will keep the canary alive
    },
}

// HELPER FUNCTIONS //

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

        assert!(result.chunks.is_empty());
        assert!(result.active_streams.is_empty());
        let error = hardware
            .last_error()
            .expect("a failed activation must be reported through last_error");
        assert!(
            error.contains("activation failed"),
            "unexpected hardware error: {error}"
        );
        assert!(
            !params.devices[&device_id].active,
            "a failed device must not stay active and retry every tick"
        );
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
}
