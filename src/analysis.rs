//! Frontend handle to the background signal-processing runtime.
//!
//! The core owns an [`Analysis`] holding the GPU device/queue, the shared
//! centralized state handle, and the capture-thread handle. The coordinator,
//! processor engine, and spectrogram engine threads are spawned by
//! [`Analysis::new`] and coordinate solely through [`SharedState`] condition
//! variables. Frontends never submit document snapshots: they mutate the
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
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};
use wgpu::{Device, Queue};

use crate::processing::{CaptureHandle, RuntimeCommand, RuntimeThread, spawn_runtime};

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
    capture: Option<CaptureHandle>,
    hardware_status: Arc<Mutex<HardwareStatus>>,
    runtime_error: Arc<Mutex<Option<AnalysisError>>>,
    batch_target_ms: Arc<AtomicU64>,
    capture_demand: bool,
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
            capture: None,
            hardware_status,
            runtime_error,
            batch_target_ms: Arc::new(AtomicU64::new(
                crate::batch::processing_batch_target_ms().to_bits(),
            )),
            capture_demand: false,
            shutdown: false,
        }
    }

    pub fn shared(&self) -> Arc<SharedState> {
        Arc::clone(&self.shared)
    }

    /// Hand the signal source to the background capture thread.
    pub(crate) fn attach_source(
        &mut self,
        source: Box<dyn SignalSource>,
        params: HardwareParams,
        revision: u64,
    ) -> Result<(), AnalysisError> {
        if self.capture.is_some() {
            return Ok(());
        }
        let capture = CaptureHandle::spawn(
            source,
            params,
            revision,
            self.capture_demand,
            self.runtime.command_sender.clone(),
            Arc::clone(&self.hardware_status),
            Arc::clone(&self.runtime_error),
            Arc::clone(&self.batch_target_ms),
        )?;
        self.capture = Some(capture);
        Ok(())
    }

    pub(crate) fn has_source(&self) -> bool {
        self.capture.is_some()
    }

    pub(crate) fn set_hardware_params(&mut self, revision: u64, params: HardwareParams) {
        if let Some(capture) = &self.capture {
            capture.set_params(revision, params);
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
        if let Some(capture) = &self.capture {
            capture.set_demand(demand);
        }
    }

    /// Enable the coordinator-owned receive meter.
    pub(crate) fn enable_receive_meter(&mut self) {
        self.shared.lock().meter_enabled = true;
        self.set_capture_demand(true);
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        self.shared.notify_ui();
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
            if let Some(capture) = &self.capture {
                capture.set_demand(false);
            }
        }
        if let Some(capture) = &self.capture {
            capture.barrier();
        }
        let (sender, receiver) = mpsc::channel();
        self.runtime
            .command_sender
            .send(RuntimeCommand::StopRecording {
                recording_id,
                reply: sender,
            })
            .map_err(|_| self.runtime_failure())?;
        let result = receiver.recv().map_err(|_| self.runtime_failure());
        if resume_demand {
            self.capture_demand = true;
            if let Some(capture) = &self.capture {
                capture.set_demand(true);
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
            if !state.document.clips.contains_key(clip_id) {
                continue;
            }
            let Some(work) = state.processor_work.get(clip_id) else {
                return false;
            };
            for pid in &processors {
                let Some(entry) = state.document.processors.get(pid) else {
                    continue;
                };
                if !entry.processes_clip(*clip_id, &state.document.clips[clip_id].descriptor) {
                    continue;
                }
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

    pub fn reset_progress(&mut self) {
        let mut state = self.shared.lock();
        state.processor_work.clear();
        state.spectrogram_work.clear();
        state.spectrogram_views.clear();
    }

    pub(crate) fn shutdown_runtime(&mut self) {
        if self.shutdown {
            return;
        }
        self.shutdown = true;
        if let Some(capture) = &mut self.capture {
            capture.shutdown();
        }
        self.capture = None;
        self.runtime.shutdown();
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

    pub fn invalidate(&self, _reason: &str) {
        self.shared.notify_all();
    }

    pub(crate) fn runtime_failure(&self) -> AnalysisError {
        if let Some(error) = self.runtime_error() {
            return error;
        }
        if let Some(capture) = &self.capture
            && let Some(message) = capture.panic_message()
        {
            return AnalysisError::WorkerPanicked { message };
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

    pub fn history_instance_id(&self, processor_id: ProcessorId) -> Option<usize> {
        self.shared
            .lock()
            .histories
            .get(&processor_id)
            .map(|slot| slot.instance_id)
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
