//! Frontend handle to the background signal-processing runtime.
//!
//! The core owns an [`Analysis`] holding the GPU device/queue, the shared
//! centralized state handle, and the runtime command handle. [`Analysis::new`]
//! starts one `core` thread that runs the coordinator, processor engine, and
//! spectrogram engine over the shared GPU queue; the core thread owns the
//! attached `SignalSource` and its device lifecycle. Frontends never submit
//! document snapshots: they mutate the shared document directly under short
//! locks and notify the core thread.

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
    },
    time::Duration,
};
use wgpu::{Device, Queue};

use crate::processing::{CoordinatorControl, RuntimeCommand, RuntimeThread, spawn_runtime};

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
    control: Arc<CoordinatorControl>,
    source_attached: bool,
    hardware_status: Arc<Mutex<HardwareStatus>>,
    runtime_error: Arc<Mutex<Option<AnalysisError>>>,
    batch_target_ms: Arc<AtomicU64>,
    shutdown: bool,
}

impl Analysis {
    pub fn new(device: Device, queue: Queue) -> Analysis {
        let shared = SharedState::new(device.limits().max_storage_buffer_binding_size);
        let hardware_status = Arc::new(Mutex::new(empty_hardware_status()));
        let runtime_error = Arc::new(Mutex::new(None));
        let batch_target_ms = Arc::new(AtomicU64::new(
            crate::batch::processing_batch_target_ms().to_bits(),
        ));
        let control = Arc::new(CoordinatorControl::new(Arc::clone(&batch_target_ms)));
        let runtime = match spawn_runtime(
            device.clone(),
            queue.clone(),
            Arc::clone(&shared),
            Arc::clone(&control),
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
            control,
            source_attached: false,
            hardware_status,
            runtime_error,
            batch_target_ms,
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
        let request_id = self.control.request_attach(
            source,
            params,
            revision,
            Arc::clone(&self.hardware_status),
        );
        self.runtime
            .command_sender
            .send(RuntimeCommand::Wake)
            .map_err(|_| self.runtime_failure())?;
        if !self.control.wait_attach(request_id, Duration::from_secs(2)) {
            return Err(self.runtime_failure());
        }
        self.source_attached = true;
        Ok(())
    }

    pub(crate) fn has_source(&self) -> bool {
        self.source_attached
    }

    pub(crate) fn set_hardware_params(&mut self, revision: u64, params: HardwareParams) {
        if self.source_attached {
            self.control.request_params(revision, params);
            let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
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

    /// Enable the coordinator-owned receive meter.
    pub(crate) fn enable_receive_meter(&mut self) {
        self.shared.lock().meter_enabled = true;
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        self.shared.notify_ui();
    }

    /// Stop a recording by removing its state; the coordinator observes the
    /// absence of an active recording on subsequent chunks.
    pub(crate) fn stop_recording(
        &mut self,
        recording_id: RecordingId,
    ) -> Result<Vec<ClipId>, AnalysisError> {
        let request_id = self.control.request_stop(recording_id);
        self.runtime
            .command_sender
            .send(RuntimeCommand::Wake)
            .map_err(|_| self.runtime_failure())?;
        self.control
            .wait_stop(request_id, Duration::from_secs(30))
            .ok_or_else(|| self.runtime_failure())
    }

    /// Wake the coordinator after shared state changes.
    pub(crate) fn wake_coordinator(&self) {
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
    }

    /// Notify the core runtime and frontends after a document mutation.
    pub(crate) fn notify_document_changed(&self) {
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        self.shared.notify_processors();
        self.shared.notify_spectrogram();
        self.shared.notify_ui();
    }

    pub(crate) fn reset(&mut self) {
        let request_id = self.control.request_reset();
        let _ = self.runtime.command_sender.send(RuntimeCommand::Wake);
        let _ = self.control.wait_reset(request_id, Duration::from_secs(2));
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
