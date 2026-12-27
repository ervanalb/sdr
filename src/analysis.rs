//! Frontend handle to the background signal-processing runtime.
//!
//! The core owns an [`Analysis`] holding the GPU device/queue, the shared
//! centralized state handle, and the runtime command handle. The coordinator,
//! processor engine, and spectrogram engine threads are spawned by
//! [`Analysis::new`] and coordinate through runtime commands and
//! [`SharedState`] condition variables; the coordinator owns the attached
//! `SignalSource` and its device lifecycle. Frontends never submit document snapshots: they mutate the
//! shared document directly under short locks and notify the engines.

use crate::{
    core_state::SharedState,
    document::{ClipId, ProcessorId, RecordingId},
    hardware::{HardwareParams, HardwareStatus, SignalSource},
    processor::ProcessorHistory,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::Duration,
};
use wgpu::{Device, Queue};

use crate::processing::{RuntimeCommand, RuntimeThread, spawn_runtime};

/// Why the analysis runtime is no longer accepting work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalysisError {
    Unavailable { message: String },
    WorkerPanicked { message: String },
    WorkerDisconnected,
}

impl std::fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnalysisError::Unavailable { message } => {
                write!(f, "analysis unavailable: {message}")
            }
            AnalysisError::WorkerPanicked { message } => {
                write!(f, "analysis worker panicked: {message}")
            }
            AnalysisError::WorkerDisconnected => {
                write!(f, "analysis worker stopped unexpectedly")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

fn empty_hardware_status() -> HardwareStatus {
    HardwareStatus {
        revision: 0,
        params: HardwareParams::default(),
        active_streams: Vec::new(),
        last_error: None,
    }
}

pub struct Analysis {
    device: Device,
    queue: Queue,
    shared: Arc<SharedState>,
    runtime: RuntimeThread,
    source_attached: bool,
    hardware_status: Arc<Mutex<HardwareStatus>>,
    runtime_error: Arc<Mutex<Option<AnalysisError>>>,
    batch_target_ms: Arc<AtomicU64>,
    capture_demand: bool,
    capture_demand_flag: Arc<AtomicBool>,
    shutdown: bool,
}

impl Analysis {
    pub fn new(device: Device, queue: Queue) -> Analysis {
        let shared = SharedState::new(device.limits().max_storage_buffer_binding_size);
        let hardware_status = Arc::new(Mutex::new(empty_hardware_status()));
        let runtime_error = Arc::new(Mutex::new(None));
        let runtime = match spawn_runtime(
            device.clone(),
            queue.clone(),
            Arc::clone(&shared),
            Arc::clone(&runtime_error),
        ) {
            Ok(runtime) => runtime,
            Err(error) => {
                if let Ok(mut slot) = runtime_error.lock() {
                    *slot = Some(error.clone());
                }
                RuntimeThread::disconnected(Arc::clone(&shared))
            }
        };
        Analysis {
            device,
            queue,
            shared,
            runtime,
            source_attached: false,
            hardware_status,
            runtime_error,
            batch_target_ms: Arc::new(AtomicU64::new(
                crate::batch::processing_batch_target_ms().to_bits(),
            )),
            capture_demand: false,
            capture_demand_flag: Arc::new(AtomicBool::new(false)),
            shutdown: false,
        }
    }

    pub fn shared(&self) -> Arc<SharedState> {
        Arc::clone(&self.shared)
    }

    /// Hand the signal source to the coordinator thread.
    pub(crate) fn attach_source(
        &mut self,
        source: Box<dyn SignalSource>,
        params: HardwareParams,
        revision: u64,
    ) -> Result<(), AnalysisError> {
        if self.source_attached {
            return Ok(());
        }
        let (reply_sender, reply_receiver) = mpsc::channel();
        self.runtime
            .command_sender
            .send(RuntimeCommand::AttachSource {
                source,
                params,
                revision,
                demand: self.capture_demand,
                demand_flag: Arc::clone(&self.capture_demand_flag),
                batch_target_ms: Arc::clone(&self.batch_target_ms),
                status: Arc::clone(&self.hardware_status),
                reply: reply_sender,
            })
            .map_err(|_| self.runtime_failure())?;
        match reply_receiver.recv_timeout(Duration::from_secs(2)) {
            Ok(result) => result?,
            Err(_) => return Err(self.runtime_failure()),
        }
        self.source_attached = true;
        Ok(())
    }

    pub(crate) fn has_source(&self) -> bool {
        self.source_attached
    }

    pub(crate) fn set_hardware_params(&mut self, revision: u64, params: HardwareParams) {
        if self.source_attached {
            let _ = self
                .runtime
                .command_sender
                .send(RuntimeCommand::SetParams { revision, params });
        }
    }

    pub(crate) fn hardware_status(&self) -> HardwareStatus {
        self.hardware_status
            .lock()
            .map(|status| status.clone())
            .unwrap_or_else(|_| empty_hardware_status())
    }

    pub(crate) fn set_batch_target_ms(&self, target_ms: f64) {
        let target_ms = crate::preferences::normalize_processing_batch_target_ms(target_ms);
        self.batch_target_ms
            .store(target_ms.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn set_capture_demand(&mut self, demand: bool) {
        if self.capture_demand == demand {
            return;
        }
        self.capture_demand = demand;
        self.capture_demand_flag.store(demand, Ordering::Relaxed);
        if self.source_attached {
            let _ = self
                .runtime
                .command_sender
                .send(RuntimeCommand::SetDemand(demand));
        }
    }

    /// Enable the coordinator-owned receive meter.
    pub(crate) fn enable_receive_meter(&mut self) {
        self.shared.lock().meter_enabled = true;
        self.set_capture_demand(true);
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        self.shared.notify_ui();
    }

    fn barrier_source(&self) {
        if !self.source_attached {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        if self
            .runtime
            .command_sender
            .send(RuntimeCommand::Barrier(sender))
            .is_ok()
        {
            let _ = receiver.recv_timeout(Duration::from_secs(2));
        }
    }

    /// Stop a recording after all capture chunks sent before this call have
    /// reached the coordinator. Returns the recording's clip IDs.
    pub(crate) fn stop_recording(
        &mut self,
        recording_id: RecordingId,
    ) -> Result<Vec<ClipId>, AnalysisError> {
        let resume_demand = self.capture_demand;
        if resume_demand {
            // Pause capture delivery before the barrier so no chunk can be
            // sent after the recording is removed. The demand is restored
            // immediately after the synchronized stop.
            self.capture_demand = false;
            self.capture_demand_flag.store(false, Ordering::Relaxed);
            if self.source_attached {
                let _ = self
                    .runtime
                    .command_sender
                    .send(RuntimeCommand::SetDemand(false));
            }
        }
        self.barrier_source();
        let result = (|| {
            let (sender, receiver) = mpsc::channel();
            self.runtime
                .command_sender
                .send(RuntimeCommand::StopRecording {
                    recording_id,
                    reply: sender,
                })
                .map_err(|_| self.runtime_failure())?;
            receiver.recv().map_err(|_| self.runtime_failure())
        })();
        if resume_demand {
            self.capture_demand = true;
            self.capture_demand_flag.store(true, Ordering::Relaxed);
            if self.source_attached {
                let _ = self
                    .runtime
                    .command_sender
                    .send(RuntimeCommand::SetDemand(true));
            }
            let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        }
        result
    }

    /// Wake the coordinator after shared state changes.
    pub(crate) fn wake_coordinator(&self) {
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
    }

    /// Notify engines and frontends after a document mutation.
    pub(crate) fn notify_document_changed(&self) {
        self.shared.notify_processors();
        self.shared.notify_spectrogram();
        self.shared.notify_ui();
    }

    pub(crate) fn reset(&mut self) {
        let (sender, receiver) = mpsc::channel();
        if self
            .runtime
            .command_sender
            .send(RuntimeCommand::Reset { reply: sender })
            .is_ok()
        {
            let _ = receiver.recv();
        }
        self.shared.notify_all();
    }

    pub fn processed_through(
        &self,
        processor_id: Option<ProcessorId>,
        ends: &BTreeMap<ClipId, isize>,
    ) -> bool {
        let state = self.shared.lock();
        let processors: Vec<ProcessorId> = match processor_id {
            Some(processor_id) => match state.document.processors.get(&processor_id) {
                Some(entry) if entry.enabled => vec![processor_id],
                Some(_) => return false,
                None => return ends.is_empty(),
            },
            None => state
                .document
                .processors
                .iter()
                .filter(|(_, entry)| entry.enabled)
                .map(|(id, _)| *id)
                .collect(),
        };
        for (clip_id, target_end) in ends {
            let Some(clip) = state.document.clips.get(clip_id) else {
                continue;
            };
            for pid in &processors {
                let Some(entry) = state.document.processors.get(pid) else {
                    continue;
                };
                if !entry.processes_clip(*clip_id, &clip.descriptor) {
                    continue;
                }
                let Some(work) = state.processor_work.get(clip_id) else {
                    return false;
                };
                let Some(attachment) = work.attachments.get(pid) else {
                    return false;
                };
                if attachment.processing_version != entry.processing_version
                    || attachment.replay_pending
                {
                    return false;
                }
                if !work.finished && work.processed_end_chunk < *target_end {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn shutdown_runtime(&mut self) {
        if self.shutdown {
            return;
        }
        self.shutdown = true;
        self.runtime.shutdown();
        self.source_attached = false;
    }

    pub fn shutdown_worker(&mut self) {
        self.shutdown_runtime();
    }

    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        self.device.limits().max_storage_buffer_binding_size
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    pub(crate) fn runtime_failure(&self) -> AnalysisError {
        if let Some(error) = self.runtime_error() {
            return error;
        }
        if let Some(message) = self.runtime.panic_message() {
            return AnalysisError::WorkerPanicked { message };
        }
        AnalysisError::WorkerDisconnected
    }

    pub(crate) fn runtime_error(&self) -> Option<AnalysisError> {
        self.runtime_error.lock().ok().and_then(|slot| slot.clone())
    }

    pub fn history_handle(
        &self,
        processor_id: ProcessorId,
    ) -> Option<(usize, Arc<Mutex<Box<dyn ProcessorHistory>>>)> {
        self.shared.lock().history_handle(processor_id)
    }

    pub fn history_handles(
        &self,
    ) -> BTreeMap<ProcessorId, (usize, Arc<Mutex<Box<dyn ProcessorHistory>>>)> {
        self.shared.lock().history_handles()
    }

    pub fn enabled_processor_ids(&self) -> BTreeSet<ProcessorId> {
        self.shared
            .lock()
            .document
            .processors
            .iter()
            .filter(|(_, entry)| entry.enabled)
            .map(|(id, _)| *id)
            .collect()
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        self.shutdown_runtime();
    }
}
