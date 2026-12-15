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
        }
    }

    pub fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        if params.enumerate {
            self.devices
                .retain(|_, d| matches!(d.active, HardwareState::Active(_)));

            match soapysdr::enumerate("") {
                Ok(enumerated_devices) => {
                    self.last_error = None;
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
                            ),
                        );
                    }
                }
                Err(error) => {
                    // Headless hosts commonly have no SoapySDR installation;
                    // report it and carry on rather than taking down the app.
                    warn!("Could not enumerate SoapySDR devices: {error}");
                    self.last_error = Some(format!("hardware enumerate failed: {error}"));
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
            let device = self.devices.get_mut(id).unwrap();
            device.update(device_params);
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
/// 100 MHz and emits exactly one chunk per `update` call while active.
pub struct SyntheticSource {
    stream_id: StreamId,
    descriptor: Arc<ReceiveStreamDescriptor>,
    started_at: DateTime<Utc>,
    sample_index: usize,
    chunk_size: usize,
    active: bool,
}

impl SyntheticSource {
    pub const DEVICE_ID: &'static str = "synthetic-0";
    pub const SAMPLE_RATE: f64 = 2_400_000.0;
    pub const FREQUENCY: f64 = 100_000_000.0;

    pub fn new(chunk_size: usize) -> Self {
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
                sample_rate: Some(Self::SAMPLE_RATE),
                frequency: Some(Self::FREQUENCY),
                bandwidth: Some(Self::SAMPLE_RATE),
                ..Default::default()
            };
            stream.sample_rate_min = Self::SAMPLE_RATE;
            stream.sample_rate_max = Self::SAMPLE_RATE;
            stream.frequency_min = Self::FREQUENCY;
            stream.frequency_max = Self::FREQUENCY;
            stream.bandwidth_min = Self::SAMPLE_RATE;
            stream.bandwidth_max = Self::SAMPLE_RATE;
            device.rx_streams.push(stream);
        }
    }

    fn chunk(&mut self) -> ReceiveStreamChunk {
        // Deterministic unit-amplitude complex tone plus a slow ramp, so tests
        // can reproduce the same samples on every run.
        let data: Box<[Complex<f32>]> = (0..self.chunk_size)
            .map(|i| {
                let phase = (self.sample_index + i) as f32 * 0.01;
                Complex::new(0.5 * phase.sin(), 0.5 * phase.cos())
            })
            .collect();
        let elapsed_ns = (self.sample_index as f64 * 1e9 / Self::SAMPLE_RATE).round() as i64;
        let time = self.started_at + chrono::Duration::nanoseconds(elapsed_ns);
        self.sample_index += self.chunk_size;
        ReceiveStreamChunk {
            stream_id: self.stream_id,
            time,
            chunk: RawIqSamples::CF32(data),
        }
    }
}

impl SignalSource for SyntheticSource {
    fn update(&mut self, params: &mut HardwareParams) -> HardwareResult {
        self.ensure_params(params);
        self.active = params.devices.get(Self::DEVICE_ID).map_or(false, |device| {
            device.active
                && device
                    .rx_streams
                    .first()
                    .is_some_and(|stream| stream.active)
        });

        if self.active {
            HardwareResult {
                active_streams: vec![(self.stream_id, self.descriptor.clone())],
                chunks: vec![self.chunk()],
            }
        } else {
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
    ) -> Self {
        HardwareDevice {
            device_id,
            args,
            active: HardwareState::Inactive,
            receive_stream_sender,
            receive_stream_id_factory,
        }
    }

    fn update(&mut self, params: &mut HardwareDeviceParams) {
        match &self.active {
            // Handle state transitions
            HardwareState::Inactive => {
                if params.active {
                    // Create a new device
                    let device = soapysdr::Device::new(format!("{}", self.args).as_str()).unwrap();
                    let num_rx = device.num_channels(soapysdr::Direction::Rx).unwrap();
                    let num_tx = device.num_channels(soapysdr::Direction::Tx).unwrap();

                    let rx_streams = (0..num_rx)
                        .map(|i| {
                            HardwareDeviceRxStream::new(
                                self.device_id.clone(),
                                device.clone(),
                                i,
                                self.receive_stream_sender.clone(),
                                self.receive_stream_id_factory.clone(),
                            )
                        })
                        .collect();

                    let tx_streams = (0..num_tx)
                        .map(|i| HardwareDeviceTxStream::new(i, device.clone()))
                        .collect();

                    self.active = HardwareState::Active(ActiveHardwareDevice {
                        rx_streams,
                        tx_streams,
                    });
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
}

impl HardwareDeviceRxStream {
    fn new(
        device_id: HardwareDeviceId,
        device: soapysdr::Device,
        stream_index: usize,
        stream_sender: SyncSender<ReceiveStreamOutputMessage>,
        stream_id_factory: Arc<Mutex<IdFactory>>,
    ) -> Self {
        let sample_rate_range = device
            .get_sample_rate_range(soapysdr::Direction::Rx, stream_index)
            .unwrap();
        let frequency_range = device
            .frequency_range(soapysdr::Direction::Rx, stream_index)
            .unwrap();
        let bandwidth_range = device
            .bandwidth_range(soapysdr::Direction::Rx, stream_index)
            .unwrap();

        let (sample_rate_min, sample_rate_max) = compute_range_min_max(&sample_rate_range).unwrap();
        let (frequency_min, frequency_max) = compute_range_min_max(&frequency_range).unwrap();
        let (bandwidth_min, bandwidth_max) = compute_range_min_max(&bandwidth_range).unwrap();

        // List available gain elements
        let gain_elements = device
            .list_gains(soapysdr::Direction::Rx, stream_index)
            .unwrap_or_default();

        // Get gain ranges for each element
        let gains: HashMap<_, _> = gain_elements
            .into_iter()
            .map(|gain_name| {
                let range = device
                    .gain_element_range(soapysdr::Direction::Rx, stream_index, gain_name.as_str())
                    .unwrap();
                let gain = device
                    .gain_element(soapysdr::Direction::Rx, stream_index, gain_name.as_str())
                    .unwrap();
                (gain_name, HardwareGain { value: gain, range })
            })
            .collect();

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
            .unwrap();
        let frequency = device
            .frequency(soapysdr::Direction::Rx, stream_index)
            .unwrap();
        let bandwidth = device
            .bandwidth(soapysdr::Direction::Rx, stream_index)
            .unwrap();

        Self {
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
        }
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
                    active
                        .control_sender
                        .send(HardwareDeviceRxStreamControlMessage::Shutdown)
                        .unwrap();
                    self.active.shutdown();
                } else if active.join_handle.is_finished() {
                    self.active.shutdown();
                    let active = self.active.deactivate();
                    match active.join_handle.join() {
                        Err(e) => {
                            eprintln!("Radio RX thread panicked: {e:?}");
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
                    active.join_handle.join().unwrap_or_else(|e| {
                        eprintln!("Radio RX thread panicked while shutting down: {e:?}");
                    });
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
                active
                    .control_sender
                    .send(HardwareDeviceRxStreamControlMessage::SetSampleRate(
                        self.sample_rate,
                    ))
                    .unwrap();
            }
        }
        if params.frequency.unwrap() != self.frequency {
            self.frequency = params.frequency.unwrap();
            if let HardwareState::Active(active) = &self.active {
                active
                    .control_sender
                    .send(HardwareDeviceRxStreamControlMessage::SetFrequency(
                        self.frequency,
                    ))
                    .unwrap();
            }
        }
        if params.bandwidth.unwrap() != self.bandwidth {
            self.bandwidth = params.bandwidth.unwrap();
            if let HardwareState::Active(active) = &self.active {
                active
                    .control_sender
                    .send(HardwareDeviceRxStreamControlMessage::SetBandwidth(
                        self.bandwidth,
                    ))
                    .unwrap();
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
                                active
                                    .control_sender
                                    .send(HardwareDeviceRxStreamControlMessage::SetGain(
                                        gain_name.to_string(),
                                        hw_gain.value,
                                    ))
                                    .unwrap();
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
    ) {
        info!("Started thread for RX stream {stream_index:?} on device {device_id:?}");
        // Apply initial parameters
        device
            .set_frequency(soapysdr::Direction::Rx, stream_index, frequency, ())
            .unwrap();

        for (gain_name, gain) in &gains {
            device
                .set_gain_element(
                    soapysdr::Direction::Rx,
                    stream_index,
                    gain_name.as_str(),
                    gain.value,
                )
                .unwrap();
        }
        device
            .set_bandwidth(soapysdr::Direction::Rx, stream_index, bandwidth)
            .unwrap();

        'outer: loop {
            // Apply current parameters
            device
                .set_sample_rate(soapysdr::Direction::Rx, stream_index, sample_rate)
                .unwrap();

            info!("Opening stream");
            let (format, full_scale) = device
                .native_stream_format(soapysdr::Direction::Rx, stream_index)
                .unwrap();

            let mut stream = match (format, full_scale) {
                (soapysdr::Format::CS8, 128.) => {
                    RxStream::CS8(device.rx_stream::<Complex<i8>>(&[stream_index]).unwrap())
                }
                (soapysdr::Format::CF32, 1.) => {
                    RxStream::CF32(device.rx_stream::<Complex<f32>>(&[stream_index]).unwrap())
                }
                _ => panic!("Unhandled stream format: {format:?}, full-scale={full_scale}"),
            };
            stream.activate(None).unwrap();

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

                stream_sender
                    .send(ReceiveStreamOutputMessage::NewStream {
                        stream_id,
                        descriptor,
                        canary: Canary::downgrade(&canary),
                    })
                    .unwrap();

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
                                    device
                                        .set_frequency(
                                            soapysdr::Direction::Rx,
                                            stream_index,
                                            frequency,
                                            (),
                                        )
                                        .unwrap();
                                    new_params = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetBandwidth(x) => {
                                    bandwidth = x;
                                    device
                                        .set_bandwidth(
                                            soapysdr::Direction::Rx,
                                            stream_index,
                                            bandwidth,
                                        )
                                        .unwrap();
                                    new_params = true;
                                }
                                HardwareDeviceRxStreamControlMessage::SetGain(
                                    gain_name,
                                    gain_value,
                                ) => {
                                    device
                                        .set_gain_element(
                                            soapysdr::Direction::Rx,
                                            stream_index,
                                            gain_name.as_str(),
                                            gain_value,
                                        )
                                        .unwrap();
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
                                stream_sender
                                    .send(ReceiveStreamOutputMessage::Chunk {
                                        chunk: ReceiveStreamChunk {
                                            stream_id,
                                            time,
                                            chunk,
                                        },
                                        _canary: canary.clone(),
                                    })
                                    .unwrap();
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
        .min_by(|(_, dist_a), (_, dist_b)| dist_a.partial_cmp(dist_b).unwrap())
        .unwrap();

    snap_to_range(closest_range, value)
}
