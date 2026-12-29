//! Minimal MCP server over newline-delimited JSON-RPC 2.0 on stdio.
//!
//! The server intentionally has no async runtime and no MCP SDK dependency:
//! stdio lines map directly to request/response values. It runs on its own
//! thread and talks to the single-owner core through a [`CoreHandle`].
//!
//! Calls time out after 30 s. A timed-out command that the core had not
//! started is cancelled; if the core was already executing it, the error says
//! the outcome is unknown. Clients must re-read document state before retrying
//! a mutating tool, because the first attempt may still apply.
//!
//! ## Jobs and concurrency
//!
//! Time-based calls (`record_for`, `play_for`, `processor_wait_until_idle`) are
//! jobs. The call waits for completion by default; `job_status` and
//! `job_cancel` expose the registry, and `notifications/cancelled` is honored.
//! Every job has a timeout and returns a structured status (job ID plus state)
//! instead of hanging.
//!
//! Concurrency policy (decision D8, conservative): while any job is running,
//! mutating MCP tools are refused with `busy` and read-only tools are allowed.
//! Separately, when the core runs in the GUI (`AppMode::Gui`) with a transport
//! action active, the core refuses state-changing commands with `busy` so an
//! agent cannot interleave edits with a human recording/playback session. The
//! headless runner has no human, so it keeps the non-interactive behavior.

use crate::core::{CoreCommand, CoreError, CoreHandle};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PROTOCOL_VERSION: &str = "2024-11-05";

/// Maximum bytes in one newline-delimited request. Anything larger is rejected
/// without being fully buffered, so a peer cannot exhaust memory with a huge
/// newline-free blob.
pub const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        RpcError {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub fn parse(message: impl Into<String>) -> Self {
        Self::new(-32700, message)
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(-32600, message)
    }

    pub fn method_not_found(method: &str) -> Self {
        Self::new(-32601, format!("method not found: {method}"))
    }

    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(-32602, message)
    }

    pub fn to_json(&self) -> Value {
        let mut value = json!({ "code": self.code, "message": self.message });
        if let Some(data) = &self.data {
            value["data"] = data.clone();
        }
        value
    }
}

/// Serve MCP until stdin closes, `app_shutdown` runs, or the peer disconnects.
/// `closed` is set when the loop ends so the runner can exit with it.
pub fn serve_stdio(handle: CoreHandle, closed: Arc<AtomicBool>) {
    // `BufReader<Stdin>` (not `StdinLock`) is `Send`, so the reader can move
    // to its own thread while the main loop owns stdout.
    let input = io::BufReader::new(io::stdin());
    let stdout = io::stdout();
    let output = stdout.lock();
    serve(input, output, &handle, &closed);
}

/// State of one long-running MCP call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Running,
    Completed,
    Failed,
    Cancelled,
    TimedOut,
}

struct JobEntry {
    action: String,
    state: JobState,
    progress: Option<f64>,
    started: Instant,
    result: Option<Value>,
    error: Option<Value>,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct RegistryInner {
    next_id: u64,
    jobs: BTreeMap<u64, JobEntry>,
    running: usize,
}

/// Registry of long-running MCP calls. Cloning is cheap and shares the state
/// with the worker threads that update progress and finish jobs.
#[derive(Clone, Default)]
pub struct JobRegistry {
    inner: Arc<Mutex<RegistryInner>>,
}

impl JobRegistry {
    fn register(&self, action: &str) -> (u64, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.next_id += 1;
        let job_id = inner.next_id;
        inner.running += 1;
        inner.jobs.insert(
            job_id,
            JobEntry {
                action: action.to_string(),
                state: JobState::Running,
                progress: Some(0.0),
                started: Instant::now(),
                result: None,
                error: None,
                cancel: Arc::clone(&cancel),
            },
        );
        (job_id, cancel)
    }

    fn set_progress(&self, job_id: u64, progress: f64) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = inner.jobs.get_mut(&job_id)
            && entry.state == JobState::Running
        {
            entry.progress = Some(progress.clamp(0.0, 1.0));
        }
    }

    /// Mark a running job finished and return its snapshot. A job that was
    /// already cancelled keeps the `cancelled` state.
    fn finish(
        &self,
        job_id: u64,
        state: JobState,
        result: Option<Value>,
        error: Option<Value>,
    ) -> Value {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = inner.jobs.get_mut(&job_id) {
            entry.state = if entry.state == JobState::Cancelled {
                JobState::Cancelled
            } else {
                state
            };
            if entry.state == JobState::Completed {
                entry.progress = Some(1.0);
            }
            entry.result = result;
            entry.error = error;
            let value = job_json(job_id, entry);
            inner.running = inner.running.saturating_sub(1);
            value
        } else {
            json!({ "job_id": job_id, "state": "failed", "error": { "code": "not_found" } })
        }
    }

    fn cancel(&self, job_id: u64) -> Option<Value> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = inner.jobs.get_mut(&job_id)?;
        if entry.state == JobState::Running {
            entry.cancel.store(true, Ordering::SeqCst);
            // Report cancellation immediately; the worker finalizes with the
            // GUI's stop behavior (a partial recording is kept) and sends the
            // response.
            entry.state = JobState::Cancelled;
        }
        Some(job_json(job_id, entry))
    }

    fn cancel_all(&self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for entry in inner.jobs.values_mut() {
            if entry.state == JobState::Running {
                entry.cancel.store(true, Ordering::SeqCst);
            }
        }
    }

    fn running_jobs(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .running
    }

    fn snapshot(&self, job_id: u64) -> Option<Value> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.jobs.get(&job_id).map(|entry| job_json(job_id, entry))
    }

    fn list(&self) -> Value {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let jobs: Vec<Value> = inner
            .jobs
            .iter()
            .map(|(job_id, entry)| job_json(*job_id, entry))
            .collect();
        Value::Array(jobs)
    }
}

fn job_json(job_id: u64, entry: &JobEntry) -> Value {
    json!({
        "job_id": job_id,
        "action": entry.action,
        "state": entry.state,
        "progress": entry.progress,
        "elapsed_seconds": entry.started.elapsed().as_secs_f64(),
        "result": entry.result,
        "error": entry.error,
    })
}

fn job_tool_result(job: Value) -> Value {
    let state = job["state"].as_str().unwrap_or_default();
    let is_error = matches!(state, "failed" | "timed_out");
    json!({
        "content": [{ "type": "text", "text": job.to_string() }],
        "structuredContent": { "job": job },
        "isError": is_error,
    })
}

enum BoundedLine {
    Line(Vec<u8>),
    TooLong,
}

/// Read one newline-delimited request, capped at `max` bytes (excluding the
/// newline). An over-limit line is drained to the next newline so the following
/// request still parses; the caller gets `TooLong` and can answer with an error.
fn read_bounded_line(input: &mut impl BufRead, max: usize) -> io::Result<Option<BoundedLine>> {
    let mut line = Vec::new();
    // Read one byte past the cap so a line of exactly `max` bytes plus a
    // newline is accepted while a longer line is detected.
    let read = std::io::Read::take(&mut *input, max as u64 + 1).read_until(b'\n', &mut line)?;
    if read == 0 {
        return Ok(None);
    }
    if line.last() == Some(&b'\n') {
        line.pop();
        return Ok(Some(BoundedLine::Line(line)));
    }
    if read > max {
        // Drain the rest of this overlong line so it cannot spill into the
        // next request.
        let mut drain = Vec::new();
        loop {
            drain.clear();
            let read = std::io::Read::take(&mut *input, 64 * 1024).read_until(b'\n', &mut drain)?;
            if read == 0 || drain.last() == Some(&b'\n') {
                break;
            }
        }
        return Ok(Some(BoundedLine::TooLong));
    }
    // EOF without a trailing newline: accept the final request.
    Ok(Some(BoundedLine::Line(line)))
}

enum Incoming {
    Line(Vec<u8>),
    TooLong,
    Eof,
    ReadError(io::Error),
}

enum ServeEvent {
    Incoming(Incoming),
    /// A response or notification value to write. Sent by worker threads and
    /// by the main loop, so all writes stay serialized.
    Write(Value),
    /// A finished job's response. Kept separate from `Write` so the loop does
    /// not exit on EOF before every job response has been written.
    JobDone(Value),
}

/// Read requests on a helper thread so the main loop can answer cancellations
/// and `job_status` while a long call runs.
fn spawn_reader(mut input: impl BufRead + Send + 'static, sender: Sender<ServeEvent>) {
    let _ = std::thread::Builder::new()
        .name("sdr-mcp-reader".to_string())
        .spawn(move || {
            loop {
                let event = match read_bounded_line(&mut input, MAX_REQUEST_BYTES) {
                    Ok(Some(BoundedLine::Line(line))) => Incoming::Line(line),
                    Ok(Some(BoundedLine::TooLong)) => Incoming::TooLong,
                    Ok(None) => Incoming::Eof,
                    Err(error) => Incoming::ReadError(error),
                };
                let eof = matches!(event, Incoming::Eof | Incoming::ReadError(_));
                if sender.send(ServeEvent::Incoming(event)).is_err() || eof {
                    break;
                }
            }
        });
}

fn serve(
    input: impl BufRead + Send + 'static,
    mut output: impl Write,
    handle: &CoreHandle,
    closed: &AtomicBool,
) {
    let (event_sender, event_receiver) = mpsc::channel::<ServeEvent>();
    spawn_reader(input, event_sender.clone());
    let registry = JobRegistry::default();
    // Request ID -> job ID, for `notifications/cancelled`.
    let mut pending: BTreeMap<String, u64> = BTreeMap::new();
    let mut eof_deadline: Option<Instant> = None;
    let mut terminating = false;
    // Job responses spawned but not yet written; EOF waits for them.
    let mut unreported_jobs = 0usize;

    loop {
        match event_receiver.recv_timeout(Duration::from_millis(10)) {
            Ok(ServeEvent::Write(value)) => write_response(&mut output, value),
            Ok(ServeEvent::JobDone(value)) => {
                write_response(&mut output, value);
                unreported_jobs = unreported_jobs.saturating_sub(1);
            }
            Ok(ServeEvent::Incoming(incoming)) => match incoming {
                Incoming::Line(line) => {
                    if handle_line(
                        &mut output,
                        handle,
                        &registry,
                        &event_sender,
                        &mut pending,
                        &mut unreported_jobs,
                        &line,
                    ) {
                        terminating = true;
                    }
                }
                Incoming::TooLong => write_response(
                    &mut output,
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": RpcError::invalid_request(format!(
                            "request exceeds the {MAX_REQUEST_BYTES}-byte limit"
                        ))
                        .to_json(),
                    }),
                ),
                Incoming::Eof => {
                    // Give running jobs a moment to stop and report. Their
                    // transport cleanup still runs through the core.
                    registry.cancel_all();
                    eof_deadline = Some(Instant::now() + Duration::from_secs(2));
                }
                Incoming::ReadError(error) => {
                    log::warn!("MCP stdio read error: {error}");
                    registry.cancel_all();
                    eof_deadline = Some(Instant::now() + Duration::from_secs(2));
                }
            },
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        if terminating {
            break;
        }
        let eof = eof_deadline.is_some();
        if eof && registry.running_jobs() == 0 && unreported_jobs == 0 {
            break;
        }
        if eof_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            break;
        }
    }

    closed.store(true, Ordering::SeqCst);
}

/// Handle one raw request line. Returns true when the session must end.
fn handle_line(
    output: &mut impl Write,
    handle: &CoreHandle,
    registry: &JobRegistry,
    events: &Sender<ServeEvent>,
    pending: &mut BTreeMap<String, u64>,
    unreported_jobs: &mut usize,
    line: &[u8],
) -> bool {
    let Ok(line) = std::str::from_utf8(line) else {
        write_response(
            output,
            json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": RpcError::parse("parse error: request is not valid UTF-8").to_json(),
            }),
        );
        return false;
    };
    let line = line.trim();
    if line.is_empty() {
        return false;
    }

    let request: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(error) => {
            write_response(
                output,
                json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": RpcError::parse(format!("parse error: {error}")).to_json(),
                }),
            );
            return false;
        }
    };

    let Some(object) = request.as_object() else {
        // JSON-RPC batches are not supported; a scalar or array is never a
        // notification, so answer explicitly instead of dropping it.
        let message = if request.is_array() {
            "JSON-RPC batch requests are not supported"
        } else {
            "request must be a JSON object"
        };
        write_response(
            output,
            json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": RpcError::invalid_request(message).to_json(),
            }),
        );
        return false;
    };

    let id = object.get("id").cloned();
    let method = object
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let params = object.get("params").cloned().unwrap_or(Value::Null);

    let Some(id) = id else {
        // Notification (e.g. notifications/initialized): no response.
        if method == "notifications/cancelled"
            && let Some(request_id) = params.get("requestId")
            && let Some(job_id) = pending.get(&request_key(request_id))
        {
            registry.cancel(*job_id);
        }
        return false;
    };

    let terminating = is_shutdown_request(&method, &params);
    let response = if method == "tools/call" {
        dispatch_tool_call(
            handle,
            registry,
            events,
            pending,
            unreported_jobs,
            &id,
            &params,
        )
    } else {
        Some(match handle_request(handle, &method, &params) {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err(error) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": error.to_json(),
            }),
        })
    };
    if let Some(response) = response {
        write_response(output, response);
    }
    terminating
}

fn request_key(id: &Value) -> String {
    id.to_string()
}

/// Dispatch `tools/call`. Returns `None` when a long-running job was started;
/// its response is written when the job finishes.
fn dispatch_tool_call(
    handle: &CoreHandle,
    registry: &JobRegistry,
    events: &Sender<ServeEvent>,
    pending: &mut BTreeMap<String, u64>,
    unreported_jobs: &mut usize,
    id: &Value,
    params: &Value,
) -> Option<Value> {
    let name = match params.get("name").and_then(Value::as_str) {
        Some(name) => name,
        None => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": RpcError::invalid_params("tools/call requires a string name").to_json(),
            }));
        }
    };
    let arguments = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    if name == "job_status" {
        let result = match optional_u64(&arguments, "job_id") {
            Ok(Some(job_id)) => match registry.snapshot(job_id) {
                Some(job) => Ok(json!({ "job": job })),
                None => Err(CoreError::not_found("job", job_id)),
            },
            Ok(None) => Ok(json!({ "jobs": registry.list() })),
            Err(error) => Err(error),
        };
        return Some(tool_call_response(id, name, result));
    }
    if name == "job_cancel" {
        let result = match optional_u64(&arguments, "job_id") {
            Ok(Some(job_id)) => match registry.cancel(job_id) {
                Some(job) => Ok(json!({ "job": job })),
                None => Err(CoreError::not_found("job", job_id)),
            },
            _ => Err(CoreError::invalid("job_cancel requires job_id")),
        };
        return Some(tool_call_response(id, name, result));
    }

    let long_job = match parse_long_job(name, &arguments) {
        Ok(Some(job)) => job,
        Ok(None) => {
            // A short tool: refuse mutations while a job is running.
            if registry.running_jobs() > 0 && !is_read_only_tool(name) {
                return Some(tool_call_response(
                    id,
                    name,
                    Err(CoreError::Busy {
                        message: "a long-running job is active; only read-only tools \
                                  are allowed until it completes or is cancelled"
                            .to_string(),
                    }),
                ));
            }
            let result = if name == "app_status" {
                handle.call(CoreCommand::AppStatus).map(|mut value| {
                    value["running_jobs"] = registry.list();
                    value
                })
            } else {
                command_for_tool(name, &arguments).and_then(|command| handle.call(command))
            };
            return Some(tool_call_response(id, name, result));
        }
        Err(error) => {
            return Some(tool_call_response(id, name, Err(error)));
        }
    };

    // Long job: one at a time (conservative policy).
    if registry.running_jobs() > 0 {
        return Some(tool_call_response(
            id,
            name,
            Err(CoreError::Busy {
                message: "another long-running job is active".to_string(),
            }),
        ));
    }

    let progress_token = params
        .get("_meta")
        .and_then(|meta| meta.get("progressToken"))
        .cloned();
    let (job_id, cancel) = registry.register(name);
    let key = request_key(id);
    pending.insert(key.clone(), job_id);
    let handle = handle.clone();
    let worker_registry = registry.clone();
    let events = events.clone();
    let id_for_worker = id.clone();
    let spawn = std::thread::Builder::new()
        .name(format!("sdr-job-{job_id}"))
        .spawn(move || {
            let mut reporter = ProgressReporter {
                token: progress_token,
                events: events.clone(),
                last: Instant::now() - Duration::from_secs(1),
                job_id,
            };
            let (state, result, error) = run_job_guarded(|| {
                run_job(&handle, &worker_registry, &cancel, &mut reporter, long_job)
            });
            let job = worker_registry.finish(job_id, state, result, error);
            let _ = events.send(ServeEvent::JobDone(json!({
                "jsonrpc": "2.0",
                "id": id_for_worker,
                "result": job_tool_result(job),
            })));
        });
    if spawn.is_err() {
        let job = registry.finish(
            job_id,
            JobState::Failed,
            None,
            Some(json!({ "code": "unavailable", "message": "could not start job thread" })),
        );
        let _ = pending.remove(&key);
        return Some(json!({ "jsonrpc": "2.0", "id": id, "result": job_tool_result(job) }));
    }
    *unreported_jobs += 1;
    None
}

fn tool_call_response(id: &Value, name: &str, reply: Result<Value, CoreError>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": tool_reply(name, reply) })
}

fn is_read_only_tool(name: &str) -> bool {
    matches!(
        name,
        "ping"
            | "app_status"
            | "hardware_list"
            | "hardware_get_state"
            | "viewport_get"
            | "selection_get"
            | "canvas_clip_box_bounds"
            | "clip_region_get"
            | "convert_dialog_get_state"
            | "clip_edit_dialog_get_state"
            | "map_get_state"
            | "document_get_state"
            | "document_list_clips"
            | "document_get_clip"
            | "document_get_processors"
            | "preferences_get"
    )
}

fn write_response(output: &mut impl Write, response: Value) {
    if writeln!(output, "{response}").is_err() {
        return;
    }
    let _ = output.flush();
}

fn is_shutdown_request(method: &str, params: &Value) -> bool {
    if method == "app_shutdown" || method == "shutdown" {
        return true;
    }
    method == "tools/call" && params.get("name").and_then(Value::as_str) == Some("app_shutdown")
}

pub fn handle_request(
    _handle: &CoreHandle,
    method: &str,
    _params: &Value,
) -> Result<Value, RpcError> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": "sdr", "version": env!("CARGO_PKG_VERSION") },
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools() })),
        "shutdown" => Ok(Value::Null),
        other => Err(RpcError::method_not_found(other)),
    }
}

fn tool_reply(name: &str, reply: Result<Value, CoreError>) -> Value {
    match reply {
        Ok(mut value) => {
            if name == "map_render_png" {
                let base64 = value
                    .as_object_mut()
                    .and_then(|object| object.remove("png_base64"))
                    .and_then(|value| value.as_str().map(str::to_string));
                if let Some(base64) = base64 {
                    let text = value.to_string();
                    return json!({
                        "content": [
                            { "type": "image", "data": base64, "mimeType": "image/png" },
                            { "type": "text", "text": text },
                        ],
                        "structuredContent": value,
                        "isError": false,
                    });
                }
            }
            tool_result(value)
        }
        Err(error) => {
            let error = serde_json::to_value(&error).unwrap_or_else(|_| json!({ "code": "error" }));
            json!({
                "content": [{
                    "type": "text",
                    "text": json!({ "tool": name, "error": error }).to_string(),
                }],
                "structuredContent": { "error": error },
                "isError": true,
            })
        }
    }
}

fn tool_result(value: Value) -> Value {
    json!({
        "content": [{ "type": "text", "text": value.to_string() }],
        "structuredContent": value,
        "isError": false,
    })
}

/// Execute a tool directly against a core, bypassing the channel. Used by the
/// server only as a mapping reference and by unit tests.
pub fn execute_tool(
    core: &mut crate::core::Core,
    name: &str,
    arguments: &Value,
) -> Result<Value, CoreError> {
    if name == "ping" {
        return Ok(json!({ "pong": true }));
    }
    let command = command_for_tool(name, arguments)?;
    core.execute(command)
}

fn recording_id_from(value: &Value) -> Option<usize> {
    value
        .get("recording_id")
        .and_then(Value::as_u64)
        .and_then(|id| usize::try_from(id).ok())
}

fn parse_record_for(
    arguments: &Value,
) -> Result<(f64, Option<String>, Option<PathBuf>), CoreError> {
    let seconds = arguments
        .get("seconds")
        .and_then(Value::as_f64)
        .ok_or_else(|| CoreError::invalid("missing number argument \"seconds\""))?;
    job_duration("seconds", seconds)?;
    let name = match arguments.get("name") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| CoreError::invalid("\"name\" must be a string"))?
                .to_string(),
        ),
    };
    let output = match arguments.get("output") {
        None | Some(Value::Null) => None,
        Some(value) => {
            Some(PathBuf::from(value.as_str().ok_or_else(|| {
                CoreError::invalid("\"output\" must be a string")
            })?))
        }
    };
    Ok((seconds, name, output))
}

const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(30);
const JOB_POLL: Duration = Duration::from_millis(20);
const PROGRESS_INTERVAL: Duration = Duration::from_millis(400);

/// Largest `seconds`/`timeout_s` a long-running tool accepts (about 11.6
/// days). This is far below the point where `Duration::try_from_secs_f64` or
/// `Instant + Duration` could overflow, while still allowing any realistic
/// capture or playback duration.
const MAX_JOB_SECONDS: f64 = 1_000_000.0;

/// Validate a positive wall-clock value and convert it to a `Duration`.
///
/// The conversion is checked so extreme or non-finite input can never panic
/// the MCP serve thread, a job thread, or the headless recording loop.
pub fn checked_job_duration(field: &str, value: f64) -> Result<Duration, String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("{field} must be a positive number"));
    }
    if value > MAX_JOB_SECONDS {
        return Err(format!("{field} must be at most {MAX_JOB_SECONDS} seconds"));
    }
    Duration::try_from_secs_f64(value)
        .map_err(|_| format!("{field} is outside the supported duration range"))
}

fn job_duration(field: &str, value: f64) -> Result<Duration, CoreError> {
    checked_job_duration(field, value).map_err(CoreError::invalid)
}

/// Default overall timeout for a job bounded by `seconds`.
fn default_job_timeout(seconds: f64) -> Result<Duration, CoreError> {
    job_duration("seconds", seconds)?
        .checked_add(DEFAULT_JOB_TIMEOUT)
        .ok_or_else(|| {
            CoreError::invalid("seconds is outside the supported duration range".to_string())
        })
}

/// Parsed arguments for one long-running tool.
enum JobKind {
    Record {
        seconds: f64,
        start_time: Option<f64>,
        name: Option<String>,
        output: Option<PathBuf>,
        wait_for_processing: bool,
        timeout: Duration,
    },
    Play {
        seconds: f64,
        start_time: Option<f64>,
        timeout: Duration,
    },
    Wait {
        processor_id: Option<usize>,
        target_revision: Option<u64>,
        timeout: Duration,
    },
}

struct ProgressReporter {
    token: Option<Value>,
    events: Sender<ServeEvent>,
    last: Instant,
    job_id: u64,
}

impl ProgressReporter {
    /// Record progress in the registry and, when the client supplied a
    /// progress token, send at most one notification per interval.
    fn report(&mut self, registry: &JobRegistry, progress: f64) {
        registry.set_progress(self.job_id, progress);
        if self.token.is_none() {
            return;
        }
        if self.last.elapsed() < PROGRESS_INTERVAL {
            return;
        }
        self.last = Instant::now();
        if let Some(token) = &self.token {
            let _ = self.events.send(ServeEvent::Write(json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": { "progressToken": token, "progress": progress },
            })));
        }
    }
}

fn optional_start_time(arguments: &Value) -> Result<Option<f64>, CoreError> {
    match optional_f64(arguments, "start_time")? {
        Some(value) if value.is_finite() && value >= 0.0 => Ok(Some(value)),
        Some(_) => Err(CoreError::invalid(
            "start_time must be a non-negative number of seconds",
        )),
        None => Ok(None),
    }
}

fn optional_timeout(arguments: &Value) -> Result<Option<Duration>, CoreError> {
    match optional_f64(arguments, "timeout_s")? {
        Some(value) => job_duration("timeout_s", value).map(Some),
        None => Ok(None),
    }
}

fn required_seconds(arguments: &Value) -> Result<f64, CoreError> {
    let seconds = arguments
        .get("seconds")
        .and_then(Value::as_f64)
        .ok_or_else(|| CoreError::invalid("missing number argument \"seconds\""))?;
    job_duration("seconds", seconds)?;
    Ok(seconds)
}

/// Parse a long-running tool. Returns `Ok(None)` for short tools.
fn parse_long_job(name: &str, arguments: &Value) -> Result<Option<JobKind>, CoreError> {
    let timeout = optional_timeout(arguments)?;
    match name {
        "record_for" => {
            let seconds = required_seconds(arguments)?;
            let (_, name, output) = parse_record_for(arguments)?;
            let wait_for_processing =
                optional_bool(arguments, "wait_for_processing")?.unwrap_or(false);
            Ok(Some(JobKind::Record {
                seconds,
                start_time: optional_start_time(arguments)?,
                name,
                output,
                wait_for_processing,
                timeout: match timeout {
                    Some(timeout) => timeout,
                    None => default_job_timeout(seconds)?,
                },
            }))
        }
        "play_for" => {
            let seconds = required_seconds(arguments)?;
            Ok(Some(JobKind::Play {
                seconds,
                start_time: optional_start_time(arguments)?,
                timeout: match timeout {
                    Some(timeout) => timeout,
                    None => default_job_timeout(seconds)?,
                },
            }))
        }
        "processor_wait_until_idle" => Ok(Some(JobKind::Wait {
            processor_id: optional_usize(arguments, "processor_id")?,
            target_revision: optional_u64(arguments, "target_revision")?,
            timeout: timeout.unwrap_or(DEFAULT_JOB_TIMEOUT),
        })),
        _ => Ok(None),
    }
}

fn error_value(error: CoreError) -> Value {
    serde_json::to_value(&error).unwrap_or_else(|_| json!({ "code": "error" }))
}

fn failed(error: CoreError) -> (JobState, Option<Value>, Option<Value>) {
    (JobState::Failed, None, Some(error_value(error)))
}

/// Run a job, converting a panic into a structured failure. The worker always
/// reaches [`JobRegistry::finish`] afterwards, so `running` cannot stay stuck
/// and later tools are not refused with `busy` forever.
fn run_job_guarded<F>(run: F) -> (JobState, Option<Value>, Option<Value>)
where
    F: FnOnce() -> (JobState, Option<Value>, Option<Value>),
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(outcome) => outcome,
        Err(_) => (
            JobState::Failed,
            None,
            Some(json!({
                "code": "internal",
                "message": "the job panicked before completing",
            })),
        ),
    }
}

/// Run one job, returning its final state, partial/complete result, and error.
fn run_job(
    handle: &CoreHandle,
    registry: &JobRegistry,
    cancel: &AtomicBool,
    reporter: &mut ProgressReporter,
    kind: JobKind,
) -> (JobState, Option<Value>, Option<Value>) {
    match kind {
        JobKind::Record {
            seconds,
            start_time,
            name,
            output,
            wait_for_processing,
            timeout,
        } => run_record(
            handle,
            registry,
            cancel,
            reporter,
            seconds,
            start_time,
            name,
            output,
            wait_for_processing,
            timeout,
        ),
        JobKind::Play {
            seconds,
            start_time,
            timeout,
        } => run_play(
            handle, registry, cancel, reporter, seconds, start_time, timeout,
        ),
        JobKind::Wait {
            processor_id,
            target_revision,
            timeout,
        } => {
            let Some(deadline) = Instant::now().checked_add(timeout) else {
                return failed(CoreError::invalid(
                    "timeout_s is outside the supported duration range",
                ));
            };
            wait_until_idle(
                handle,
                registry,
                reporter,
                cancel,
                processor_id,
                target_revision,
                deadline,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_record(
    handle: &CoreHandle,
    registry: &JobRegistry,
    cancel: &AtomicBool,
    reporter: &mut ProgressReporter,
    seconds: f64,
    start_time: Option<f64>,
    name: Option<String>,
    output: Option<PathBuf>,
    wait_for_processing: bool,
    timeout: Duration,
) -> (JobState, Option<Value>, Option<Value>) {
    let Some(overall_deadline) = Instant::now().checked_add(timeout) else {
        return failed(CoreError::invalid(
            "timeout_s is outside the supported duration range",
        ));
    };
    if let Some(playhead) = start_time
        && let Err(error) = handle.call(CoreCommand::PlaybackSeek { playhead })
    {
        return failed(error);
    }
    let start = match handle.call(CoreCommand::RecordingStart) {
        Ok(value) => value,
        Err(error) => return failed(error),
    };
    let recording_id = recording_id_from(&start);

    let record_duration = match job_duration("seconds", seconds) {
        Ok(duration) => duration,
        Err(error) => return failed(error),
    };
    let Some(record_deadline) = Instant::now().checked_add(record_duration) else {
        return failed(CoreError::invalid(
            "seconds is outside the supported duration range",
        ));
    };
    let mut cancelled = false;
    let mut timed_out = false;
    loop {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        let now = Instant::now();
        if now >= record_deadline {
            break;
        }
        if now >= overall_deadline {
            timed_out = true;
            break;
        }
        let progress = (seconds - (record_deadline - now).as_secs_f64()) / seconds;
        reporter.report(registry, progress);
        let sleep = (record_deadline - now)
            .min(JOB_POLL)
            .min(overall_deadline - now)
            .max(Duration::from_millis(1));
        std::thread::sleep(sleep);
    }

    // Always stop and finalize: matching the GUI's stop behavior keeps a
    // partial capture on cancellation. The recording id proves this job still
    // owns the recording; if the GUI stopped it first, the core returns the
    // finalized clips instead of failing.
    let stop = handle.call(CoreCommand::RecordingStop {
        name,
        path: output,
        recording_id,
    });
    let value = match stop {
        Ok(value) => value,
        Err(error) => return (JobState::Failed, None, Some(error_value(error))),
    };

    if wait_for_processing && !cancelled && !timed_out {
        let (state, _, error) = wait_until_idle(
            handle,
            registry,
            reporter,
            cancel,
            None,
            None,
            overall_deadline,
        );
        match state {
            JobState::Completed => {}
            JobState::Cancelled => cancelled = true,
            JobState::TimedOut => timed_out = true,
            JobState::Failed => return (JobState::Failed, Some(value), error),
            JobState::Running => {}
        }
    }

    let state = if cancelled {
        JobState::Cancelled
    } else if timed_out {
        JobState::TimedOut
    } else {
        JobState::Completed
    };
    (state, Some(value), None)
}

fn run_play(
    handle: &CoreHandle,
    registry: &JobRegistry,
    cancel: &AtomicBool,
    reporter: &mut ProgressReporter,
    seconds: f64,
    start_time: Option<f64>,
    timeout: Duration,
) -> (JobState, Option<Value>, Option<Value>) {
    let Some(overall_deadline) = Instant::now().checked_add(timeout) else {
        return failed(CoreError::invalid(
            "timeout_s is outside the supported duration range",
        ));
    };
    let play_start = match handle.call(CoreCommand::PlaybackStart { start_time }) {
        Ok(value) => value,
        Err(error) => return failed(error),
    };
    let transport_token = play_start.get("transport_token").and_then(Value::as_u64);

    let play_duration = match job_duration("seconds", seconds) {
        Ok(duration) => duration,
        Err(error) => return failed(error),
    };
    let Some(play_deadline) = Instant::now().checked_add(play_duration) else {
        return failed(CoreError::invalid(
            "seconds is outside the supported duration range",
        ));
    };
    let started = Instant::now();
    let mut cancelled = false;
    let mut timed_out = false;
    loop {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        let now = Instant::now();
        if now >= play_deadline {
            break;
        }
        if now >= overall_deadline {
            timed_out = true;
            break;
        }
        let progress = (seconds - (play_deadline - now).as_secs_f64()) / seconds;
        reporter.report(registry, progress);
        let sleep = (play_deadline - now)
            .min(JOB_POLL)
            .min(overall_deadline - now)
            .max(Duration::from_millis(1));
        std::thread::sleep(sleep);
    }

    // The GUI's stop cleanup (stop(), not just dropping playback state). The
    // token makes this a no-op if a newer action has since taken the transport.
    let mut value = match handle.call(CoreCommand::PlaybackStop {
        token: transport_token,
    }) {
        Ok(value) => value,
        Err(error) => return (JobState::Failed, None, Some(error_value(error))),
    };
    value["requested_seconds"] = json!(seconds);
    value["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());

    let state = if cancelled {
        JobState::Cancelled
    } else if timed_out {
        JobState::TimedOut
    } else {
        JobState::Completed
    };
    (state, Some(value), None)
}

/// Wait for the analysis cursors to process the target revision and flush.
/// The captured target bounds the wait during continuous live capture.
fn wait_until_idle(
    handle: &CoreHandle,
    registry: &JobRegistry,
    reporter: &mut ProgressReporter,
    cancel: &AtomicBool,
    processor_id: Option<usize>,
    target_revision: Option<u64>,
    deadline: Instant,
) -> (JobState, Option<Value>, Option<Value>) {
    let begin = match handle.call(CoreCommand::AnalysisWaitBegin {
        processor_id,
        target_revision,
    }) {
        Ok(value) => value,
        Err(error) => return failed(error),
    };
    let started = Instant::now();
    let budget = deadline.saturating_duration_since(started);
    let mut last = begin;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return (JobState::Cancelled, Some(last), None);
        }
        match handle.call(CoreCommand::AnalysisWaitCheck) {
            Ok(value) => {
                if value["idle"].as_bool() == Some(true) {
                    return (JobState::Completed, Some(value), None);
                }
                last = value;
            }
            Err(error) => return (JobState::Failed, Some(last), Some(error_value(error))),
        }
        let now = Instant::now();
        if now >= deadline {
            return (JobState::TimedOut, Some(last), None);
        }
        if !budget.is_zero() {
            reporter.report(
                registry,
                (started.elapsed().as_secs_f64() / budget.as_secs_f64()).min(1.0),
            );
        }
        let sleep = JOB_POLL.min(deadline - now).max(Duration::from_millis(1));
        std::thread::sleep(sleep);
    }
}

fn optional_direction(arguments: &Value) -> Result<crate::hardware::StreamDirection, CoreError> {
    use crate::hardware::StreamDirection;
    match optional_string(arguments, "direction")? {
        Some(text) => StreamDirection::parse(&text).ok_or_else(|| {
            CoreError::invalid(format!(
                "direction must be one of \"rx\" or \"tx\" (got {text:?})"
            ))
        }),
        None => Ok(StreamDirection::Rx),
    }
}

fn command_for_tool(name: &str, arguments: &Value) -> Result<CoreCommand, CoreError> {
    let command = match name {
        "app_status" => CoreCommand::AppStatus,
        "app_shutdown" => CoreCommand::AppShutdown,
        "hardware_enumerate" => CoreCommand::HardwareEnumerate,
        "hardware_list" | "hardware_get_state" => CoreCommand::HardwareGetState,
        "hardware_configure" => CoreCommand::HardwareConfigure {
            direction: optional_direction(arguments)?,
            device_id: optional_string(arguments, "device_id")?,
            stream_index: optional_usize(arguments, "stream_index")?,
            frequency: optional_f64(arguments, "frequency")?,
            sample_rate: optional_f64(arguments, "sample_rate")?,
            bandwidth: optional_f64(arguments, "bandwidth")?,
            gains: optional_gain_map(arguments, "gains")?,
            sample_format: match optional_string(arguments, "sample_format")? {
                Some(text) => Some(crate::hardware::IqSampleFormat::parse(&text).ok_or_else(
                    || {
                        CoreError::invalid(format!(
                            "sample_format must be one of \"i8\", \"i16\", or \"f32\" (got {text:?})"
                        ))
                    },
                )?),
                None => None,
            },
            full_scale: optional_f64(arguments, "full_scale")?,
            dc_block: optional_bool(arguments, "dc_block")?,
            active: optional_bool(arguments, "active")?,
        },
        "hardware_set_active" => CoreCommand::HardwareSetActive {
            direction: optional_direction(arguments)?,
            device_id: optional_string(arguments, "device_id")?,
            stream_index: optional_usize(arguments, "stream_index")?,
            active: required_bool(arguments, "active")?,
        },
        "viewport_get" => CoreCommand::ViewportGet,
        "viewport_set" => CoreCommand::ViewportSet {
            center_frequency: optional_f64(arguments, "center_frequency")?,
            frequency_span: optional_f64(arguments, "frequency_span")?,
            center_time: optional_f64(arguments, "center_time")?,
            time_span: optional_f64(arguments, "time_span")?,
        },
        "selection_get" => CoreCommand::SelectionGet,
        "selection_set" => CoreCommand::SelectionSet {
            clip_ids: required_usize_array(arguments, "clip_ids")?,
        },
        "canvas_box_select" => CoreCommand::CanvasBoxSelect {
            start_time: required_f64(arguments, "start_time")?,
            start_frequency: required_f64(arguments, "start_frequency")?,
            end_time: required_f64(arguments, "end_time")?,
            end_frequency: required_f64(arguments, "end_frequency")?,
            additive: optional_bool(arguments, "additive")?.unwrap_or(false),
        },
        "canvas_clip_box_bounds" => CoreCommand::CanvasClipBoxBounds {
            clip_id: required_usize(arguments, "clip_id")?,
            start_time: required_f64(arguments, "start_time")?,
            start_frequency: required_f64(arguments, "start_frequency")?,
            end_time: required_f64(arguments, "end_time")?,
            end_frequency: required_f64(arguments, "end_frequency")?,
        },
        "canvas_clip_box_select" => CoreCommand::CanvasClipBoxSelect {
            clip_id: required_usize(arguments, "clip_id")?,
            start_time: required_f64(arguments, "start_time")?,
            start_frequency: required_f64(arguments, "start_frequency")?,
            end_time: required_f64(arguments, "end_time")?,
            end_frequency: required_f64(arguments, "end_frequency")?,
        },
        "clip_region_get" => CoreCommand::ClipRegionGet,
        "convert_dialog_get_state" => CoreCommand::ConvertDialogGetState,
        "clip_edit_dialog_get_state" => CoreCommand::ClipEditDialogGetState,
        "map_get_state" => CoreCommand::MapGetState,
        "map_set_open" => CoreCommand::MapSetOpen {
            open: required_bool(arguments, "open")?,
        },
        "map_set_view" => CoreCommand::MapSetView {
            center_lon: optional_f64(arguments, "center_lon")?,
            center_lat: optional_f64(arguments, "center_lat")?,
            scale: optional_f64(arguments, "scale")?,
        },
        "map_download" => CoreCommand::MapDownload,
        "map_render_png" => CoreCommand::MapRenderPng {
            bounds: optional_bounds(arguments, "bounds")?,
            width: optional_u32(arguments, "width")?,
            height: optional_u32(arguments, "height")?,
            output: optional_string(arguments, "output")?.map(PathBuf::from),
        },
        "document_new" => CoreCommand::DocumentNew,
        "document_open" => CoreCommand::DocumentOpen {
            path: PathBuf::from(required_str(arguments, "path")?),
        },
        "document_save" => CoreCommand::DocumentSave {
            path: PathBuf::from(required_str(arguments, "path")?),
        },
        "document_get_state" => CoreCommand::DocumentGetState,
        "document_list_clips" => CoreCommand::DocumentListClips,
        "document_get_clip" => CoreCommand::DocumentGetClip {
            clip_id: required_usize(arguments, "clip_id")?,
        },
        "document_delete_clips" => CoreCommand::DocumentDeleteClips {
            clip_ids: required_usize_array(arguments, "clip_ids")?,
        },
        "document_copy_clips" => CoreCommand::DocumentCopyClips {
            clip_ids: required_usize_array(arguments, "clip_ids")?,
        },
        "document_cut_clips" => CoreCommand::DocumentCutClips {
            clip_ids: required_usize_array(arguments, "clip_ids")?,
        },
        "document_paste_clips" => CoreCommand::DocumentPasteClips {
            time: optional_f64(arguments, "time")?,
        },
        "document_undo" => CoreCommand::DocumentUndo,
        "document_redo" => CoreCommand::DocumentRedo,
        "document_set_clip_name" => CoreCommand::DocumentSetClipName {
            clip_id: required_usize(arguments, "clip_id")?,
            name: required_str(arguments, "name")?.to_string(),
        },
        "document_set_clip_direction" => {
            let text = required_str(arguments, "direction")?;
            let direction = crate::document::ClipDirection::parse(text).ok_or_else(|| {
                CoreError::invalid(format!(
                    "direction must be one of \"receive\" or \"transmit\" (got {text:?})"
                ))
            })?;
            CoreCommand::DocumentSetClipDirection {
                clip_id: required_usize(arguments, "clip_id")?,
                direction,
            }
        }
        "document_move_clips" => CoreCommand::DocumentMoveClips {
            clip_ids: required_usize_array(arguments, "clip_ids")?,
            time_delta: optional_f64(arguments, "time_delta")?,
            frequency_delta: optional_f64(arguments, "frequency_delta")?,
        },
        "document_convert_clip" => {
            let (time_start, time_end) = optional_nullable_pair_f64(arguments, "time_range")?;
            let (frequency_low, frequency_high) =
                optional_nullable_pair_f64(arguments, "frequency_range")?;
            let stft_size = optional_usize(arguments, "stft_size")?;
            let datatype = optional_string(arguments, "datatype")?;
            let output_format = match datatype.as_deref() {
                None => None,
                Some(text) => Some(parse_convert_datatype(text)?),
            };
            CoreCommand::DocumentConvertClip {
                clip_id: required_usize(arguments, "clip_id")?,
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                stft_size,
                output_format,
                full_scale: optional_f64(arguments, "full_scale")?,
                keep_original: optional_bool(arguments, "keep_original")?.unwrap_or(true),
                delta_t: optional_f64(arguments, "delta_t")?,
                source_clip: None,
            }
        }
        "document_zero_clip_region" | "document_noise_clip_region" => {
            let (time_start, time_end) = optional_nullable_pair_f64(arguments, "time_range")?;
            let (frequency_low, frequency_high) =
                optional_nullable_pair_f64(arguments, "frequency_range")?;
            CoreCommand::DocumentEditClipRegion {
                clip_id: required_usize(arguments, "clip_id")?,
                kind: if name == "document_zero_clip_region" {
                    crate::clip_convert::ClipEditKind::Zero
                } else {
                    crate::clip_convert::ClipEditKind::Noise
                },
                time_start,
                time_end,
                frequency_low,
                frequency_high,
                stft_size: optional_usize(arguments, "stft_size")?,
                seed: None,
            }
        }
        "document_get_processors" => CoreCommand::DocumentGetProcessors,
        "document_set_processor" => {
            let processor_id = optional_usize(arguments, "processor_id")?;
            let mut patch = Map::new();
            for key in [
                "name",
                "enabled",
                "associated_clip",
                "start_time",
                "end_time",
            ] {
                if let Some(value) = arguments.get(key) {
                    patch.insert(key.to_string(), value.clone());
                }
            }
            if let Some(value) = arguments.get("type") {
                patch.insert("processor_type".to_string(), value.clone());
            }
            CoreCommand::DocumentSetProcessor {
                processor_id,
                patch: Value::Object(patch),
            }
        }
        "preferences_get" => CoreCommand::PreferencesGet,
        "preferences_set" => CoreCommand::PreferencesSet {
            target_bin_width_hz: optional_f64(arguments, "target_bin_width_hz")?,
            averaging_count: optional_usize(arguments, "averaging_count")?,
            processor_target_bin_width_hz: optional_f64(
                arguments,
                "processor_target_bin_width_hz",
            )?,
            processing_batch_target_ms: optional_f64(arguments, "processing_batch_target_ms")?,
            continuous_recording_duration_seconds: optional_f64(
                arguments,
                "continuous_recording_duration_seconds",
            )?,
            transmit_buffer_size_ms: optional_f64(arguments, "transmit_buffer_size_ms")?,
        },
        "spectrogram_render_png" => CoreCommand::SpectrogramRenderPng {
            clip_id: required_usize(arguments, "clip_id")?,
            output: PathBuf::from(required_str(arguments, "output")?),
            time_range: optional_pair_f64(arguments, "time_range")?,
            frequency_range: optional_pair_f64(arguments, "frequency_range")?,
            width: optional_u32(arguments, "width")?
                .unwrap_or(crate::spectrogram_render::DEFAULT_WIDTH),
            height: optional_u32(arguments, "height")?
                .unwrap_or(crate::spectrogram_render::DEFAULT_HEIGHT),
            db_range: optional_pair_f32(arguments, "db_range")?,
        },
        other => {
            return Err(CoreError::invalid(format!("unknown tool {other:?}")));
        }
    };
    Ok(command)
}

fn optional_string(arguments: &Value, key: &str) -> Result<Option<String>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|value| Some(value.to_string()))
            .ok_or_else(|| CoreError::invalid(format!("{key:?} must be a string"))),
    }
}

fn optional_bool(arguments: &Value, key: &str) -> Result<Option<bool>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_bool()
            .map(Some)
            .ok_or_else(|| CoreError::invalid(format!("{key:?} must be a boolean"))),
    }
}

fn required_bool(arguments: &Value, key: &str) -> Result<bool, CoreError> {
    optional_bool(arguments, key)?
        .ok_or_else(|| CoreError::invalid(format!("missing boolean argument {key:?}")))
}

fn optional_gain_map(
    arguments: &Value,
    key: &str,
) -> Result<Option<BTreeMap<String, f64>>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => {
            let mut gains = BTreeMap::new();
            for (name, value) in map {
                let value = value
                    .as_f64()
                    .ok_or_else(|| CoreError::invalid(format!("gain {name:?} must be a number")))?;
                gains.insert(name.clone(), value);
            }
            Ok(Some(gains))
        }
        Some(_) => Err(CoreError::invalid(format!(
            "{key:?} must be an object mapping gain names to dB values"
        ))),
    }
}

fn required_str<'a>(arguments: &'a Value, key: &str) -> Result<&'a str, CoreError> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CoreError::invalid(format!("missing string argument {key:?}")))
}

fn required_usize(arguments: &Value, key: &str) -> Result<usize, CoreError> {
    optional_usize(arguments, key)?
        .ok_or_else(|| CoreError::invalid(format!("missing integer argument {key:?}")))
}

fn optional_usize(arguments: &Value, key: &str) -> Result<Option<usize>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(|value| Some(value as usize))
            .ok_or_else(|| CoreError::invalid(format!("{key:?} must be a non-negative integer"))),
    }
}

fn optional_u64(arguments: &Value, key: &str) -> Result<Option<u64>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| CoreError::invalid(format!("{key:?} must be a non-negative integer"))),
    }
}

fn required_f64(arguments: &Value, key: &str) -> Result<f64, CoreError> {
    optional_f64(arguments, key)?
        .ok_or_else(|| CoreError::invalid(format!("missing numeric argument {key:?}")))
}

fn optional_f64(arguments: &Value, key: &str) -> Result<Option<f64>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| CoreError::invalid(format!("{key:?} must be a number"))),
    }
}

fn optional_u32(arguments: &Value, key: &str) -> Result<Option<u32>, CoreError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| {
                CoreError::invalid(format!("{key:?} must be a non-negative 32-bit integer"))
            }),
    }
}

fn optional_bounds(arguments: &Value, key: &str) -> Result<Option<[f64; 4]>, CoreError> {
    let Some(value) = arguments.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let array = value
        .as_array()
        .filter(|array| array.len() == 4)
        .ok_or_else(|| {
            CoreError::invalid(format!(
                "{key:?} must be an array of four numbers [min_lon, min_lat, max_lon, max_lat]"
            ))
        })?;
    let mut bounds = [0.0; 4];
    for (index, slot) in bounds.iter_mut().enumerate() {
        *slot = array[index]
            .as_f64()
            .ok_or_else(|| CoreError::invalid(format!("{key:?}[{index}] must be a number")))?;
    }
    Ok(Some(bounds))
}

fn optional_pair_f64(arguments: &Value, key: &str) -> Result<Option<(f64, f64)>, CoreError> {
    let Some(value) = arguments.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let array = value
        .as_array()
        .filter(|array| array.len() == 2)
        .ok_or_else(|| {
            CoreError::invalid(format!("{key:?} must be an array of exactly two numbers"))
        })?;
    let first = array[0]
        .as_f64()
        .ok_or_else(|| CoreError::invalid(format!("{key:?}[0] must be a number")))?;
    let second = array[1]
        .as_f64()
        .ok_or_else(|| CoreError::invalid(format!("{key:?}[1] must be a number")))?;
    Ok(Some((first, second)))
}

fn optional_pair_f32(arguments: &Value, key: &str) -> Result<Option<(f32, f32)>, CoreError> {
    Ok(optional_pair_f64(arguments, key)?.map(|(first, second)| (first as f32, second as f32)))
}

/// Parse an optional two-element array whose entries may each be null.
/// A missing or null range yields `(None, None)`.
fn optional_nullable_pair_f64(
    arguments: &Value,
    key: &str,
) -> Result<(Option<f64>, Option<f64>), CoreError> {
    let Some(value) = arguments.get(key) else {
        return Ok((None, None));
    };
    if value.is_null() {
        return Ok((None, None));
    }
    let array = value
        .as_array()
        .filter(|array| array.len() == 2)
        .ok_or_else(|| {
            CoreError::invalid(format!(
                "{key:?} must be null or an array of exactly two numbers or nulls"
            ))
        })?;
    let parse = |index: usize| -> Result<Option<f64>, CoreError> {
        match &array[index] {
            Value::Null => Ok(None),
            other => other.as_f64().map(Some).ok_or_else(|| {
                CoreError::invalid(format!("{key:?}[{index}] must be a number or null"))
            }),
        }
    };
    Ok((parse(0)?, parse(1)?))
}

fn parse_convert_datatype(
    text: &str,
) -> Result<crate::clip_convert::ConvertOutputFormat, CoreError> {
    let normalized = text
        .trim()
        .to_ascii_lowercase()
        .replace(['_', '-', ' '], "");
    match normalized.as_str() {
        "i8" | "cs8" | "complexi8" => Ok(crate::clip_convert::ConvertOutputFormat::I8),
        "i16" | "cs16" | "complexi16" => Ok(crate::clip_convert::ConvertOutputFormat::I16 {
            full_scale: 32768.0,
        }),
        "f32" | "cf32" | "complexiq32" | "complexf32" => {
            Ok(crate::clip_convert::ConvertOutputFormat::F32)
        }
        _ => Err(CoreError::invalid(format!(
            "datatype must be one of \"i8\", \"i16\", or \"f32\" (got {text:?})"
        ))),
    }
}

fn required_usize_array(arguments: &Value, key: &str) -> Result<Vec<usize>, CoreError> {
    let array = arguments
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| CoreError::invalid(format!("{key:?} must be an array of integers")))?;
    array
        .iter()
        .map(|value| {
            value
                .as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| CoreError::invalid(format!("{key:?} must contain integers")))
        })
        .collect()
}

fn schema_object(properties: Value, required: Value) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn u64_property(description: &str) -> Value {
    json!({ "type": "integer", "minimum": 0, "description": description })
}

fn path_property(description: &str) -> Value {
    json!({ "type": "string", "description": description })
}

pub fn tools() -> Value {
    json!([
        {
            "name": "app_status",
            "description": "Report mode, document identity, playback, hardware, analysis status, preferences, and running jobs.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "app_shutdown",
            "description": "Stop capture, save preferences, and terminate the session.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "ping",
            "description": "Liveness check.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_enumerate",
            "description": "Request a fresh hardware enumeration on the next core tick.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_list",
            "description": "List hardware devices and receive/transmit streams.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_get_state",
            "description": "Return hardware devices, streams, active streams, and the last hardware error.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_configure",
            "description": "Tune a receive or transmit stream (frequency, sample rate, bandwidth, gains, sample format and full scale; DC block for receive only) and optionally activate it. Returns the updated hardware state; invalid or out-of-range values leave it unchanged.",
            "inputSchema": schema_object(
                json!({
                    "device_id": {
                        "type": "string",
                        "description": "Device ID; omit when exactly one device is present.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["rx", "tx"],
                        "description": "Stream direction; defaults to rx.",
                    },
                    "stream_index": u64_property("RX or TX stream index; omit when the device has one stream."),
                    "frequency": { "type": "number", "description": "Center frequency in Hz." },
                    "sample_rate": { "type": "number", "description": "Sample rate in samples per second." },
                    "bandwidth": { "type": "number", "description": "Filter bandwidth in Hz." },
                    "gains": {
                        "type": "object",
                        "additionalProperties": { "type": "number" },
                        "description": "Map of gain element name to dB value.",
                    },
                    "sample_format": {
                        "type": "string",
                        "enum": ["i8", "i16", "f32"],
                        "description": "Stream sample format; must be one of the stream's available_sample_formats when that list is non-empty.",
                    },
                    "full_scale": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Positive normalization full scale for i16 samples (for example 32768 for 16-bit, 2048 for 12-bit, 512 for 10-bit data).",
                    },
                    "dc_block": {
                        "type": "boolean",
                        "description": "Receive-only. Track and subtract the stream's DC offset on the GPU with a leaky integrator. Integer sample formats add 1 LSB peak-to-peak dithering before rounding; f32 is not dithered.",
                    },
                    "active": {
                        "type": "boolean",
                        "description": "Activate/deactivate the selected stream, or the device when no stream fields are given.",
                    },
                }),
                json!([]),
            ),
        },
        {
            "name": "hardware_set_active",
            "description": "Activate or deactivate a hardware device, or one receive/transmit stream when stream_index is given.",
            "inputSchema": schema_object(
                json!({
                    "device_id": {
                        "type": "string",
                        "description": "Device ID; omit when exactly one device is present.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["rx", "tx"],
                        "description": "Stream direction when stream_index is given; defaults to rx.",
                    },
                    "stream_index": u64_property("RX or TX stream index; omit to target the device."),
                    "active": { "type": "boolean", "description": "Desired active state." },
                }),
                json!(["active"]),
            ),
        },
        {
            "name": "viewport_get",
            "description": "Return the GUI canvas viewport. Center and span fields are present once the GUI canvas has drawn; headless has no canvas.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "viewport_set",
            "description": "Set the GUI canvas viewport by center and span in document units. Omitted fields keep their current values. Fails with unavailable in headless mode.",
            "inputSchema": schema_object(
                json!({
                    "center_frequency": {
                        "type": "number",
                        "description": "Frequency at the vertical center of the canvas, in Hz.",
                    },
                    "frequency_span": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Frequency range across the canvas height, in Hz.",
                    },
                    "center_time": {
                        "type": "number",
                        "description": "Time at the horizontal center of the canvas, in document seconds.",
                    },
                    "time_span": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Time range across the canvas width, in seconds.",
                    },
                }),
                json!([]),
            ),
        },
        {
            "name": "selection_get",
            "description": "Return the GUI canvas clip selection. Headless has no selection.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "selection_set",
            "description": "Replace the GUI canvas clip selection. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to select.",
                    },
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "canvas_box_select",
            "description": "Apply a canvas box-selection drag given by document-space corners (start and end time/frequency). A vertical-only or horizontal-only drag drops the other axis; down-and-right selects fully enclosed clips and other directions select touching clips. Updates the GUI selection. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "start_time": { "type": "number", "description": "Drag start time in seconds." },
                    "start_frequency": { "type": "number", "description": "Drag start frequency in Hz." },
                    "end_time": { "type": "number", "description": "Drag end time in seconds." },
                    "end_frequency": { "type": "number", "description": "Drag end frequency in Hz." },
                    "additive": { "type": "boolean", "description": "Add matches to the current selection (default false)." },
                }),
                json!(["start_time", "start_frequency", "end_time", "end_frequency"]),
            ),
        },
        {
            "name": "canvas_clip_box_bounds",
            "description": "Compute the conversion-dialog bounds for a within-clip box-selection drag given by document-space corners. A vertical-only drag leaves time unset and a horizontal-only drag leaves frequency unset. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Clip to select within."),
                    "start_time": { "type": "number", "description": "Drag start time in seconds." },
                    "start_frequency": { "type": "number", "description": "Drag start frequency in Hz." },
                    "end_time": { "type": "number", "description": "Drag end time in seconds." },
                    "end_frequency": { "type": "number", "description": "Drag end frequency in Hz." },
                }),
                json!([
                    "clip_id",
                    "start_time",
                    "start_frequency",
                    "end_time",
                    "end_frequency",
                ]),
            ),
        },
        {
            "name": "canvas_clip_box_select",
            "description": "Apply a within-clip box-selection drag and persist the resulting selection region on the clip; an axis-only drag uses the clip edge for the missing axis. The region is used by the clip Convert, Zero, and Noise dialogs and is drawn draggable on the canvas. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Clip to select within."),
                    "start_time": { "type": "number", "description": "Drag start time in seconds." },
                    "start_frequency": { "type": "number", "description": "Drag start frequency in Hz." },
                    "end_time": { "type": "number", "description": "Drag end time in seconds." },
                    "end_frequency": { "type": "number", "description": "Drag end frequency in Hz." },
                }),
                json!([
                    "clip_id",
                    "start_time",
                    "start_frequency",
                    "end_time",
                    "end_frequency",
                ]),
            ),
        },
        {
            "name": "clip_region_get",
            "description": "Return the persisted per-clip selection regions used by the Convert, Zero, and Noise dialogs.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "map_get_state",
            "description": "Return the GUI map panel state: open flag, load status, memory usage, view center/scale/zoom, whether map files are downloaded, and map-data download status/progress. Headless reports available false.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "map_set_open",
            "description": "Open or close the pop-out map panel. Opening loads the downloaded Natural Earth 1:10m layers; closing frees them. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "open": { "type": "boolean", "description": "Whether the map panel is open." },
                }),
                json!(["open"]),
            ),
        },
        {
            "name": "map_set_view",
            "description": "Set the orthographic globe view center longitude/latitude and/or scale in logical pixels per degree at the globe center. Omitted fields keep their current values. GUI only.",
            "inputSchema": schema_object(
                json!({
                    "center_lon": { "type": "number", "minimum": -180, "maximum": 180, "description": "View center longitude in degrees." },
                    "center_lat": { "type": "number", "minimum": -90, "maximum": 90, "description": "View center latitude in degrees." },
                    "scale": { "type": "number", "exclusiveMinimum": 0.01, "maximum": 65536, "description": "Logical pixels per degree at the globe center." },
                }),
                json!([]),
            ),
        },
        {
            "name": "map_download",
            "description": "Start downloading (or re-downloading) the Natural Earth 1:10m map archives into the config directory. map_get_state reports progress. Available in GUI and headless modes.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "map_render_png",
            "description": "Render the orthographic Natural Earth globe for explicit geographic bounds and canvas size, or the current GUI map view when bounds are omitted, and return a PNG image content block plus metadata. Works in headless mode as well. Place labels are omitted; map geometry and populated-place dots are rendered.",
            "inputSchema": schema_object(
                json!({
                    "bounds": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "[min_lon, min_lat, max_lon, max_lat] in degrees within [-180,180] / [-90,90]. Defaults to the current GUI map view bounds when the map panel is open, otherwise world bounds.",
                    },
                    "width": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 4096,
                        "description": "Output image width in pixels (default 1024).",
                    },
                    "height": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 4096,
                        "description": "Output image height in pixels (default 512).",
                    },
                    "output": path_property("Optional path to also write the PNG image."),
                }),
                json!([]),
            ),
        },
        {
            "name": "convert_dialog_get_state",
            "description": "Return the GUI conversion dialog state, including open flag, clip, concrete time and frequency bounds, STFT size, datatype, full scale, and keep-original choice. Top-level fields mirror the first open dialog; dialogs lists every open dialog. GUI only.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "clip_edit_dialog_get_state",
            "description": "Return the GUI Zero/Noise in-place edit dialog state, including open flag, kind, clip, concrete time and frequency bounds, STFT size, and error. Top-level fields mirror the first open dialog; dialogs lists every open dialog. GUI only.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "record_for",
            "description": "Record from the active hardware for a wall-clock duration, then stop. Returns the resulting clips and time range; optionally saves the document. Waits for completion by default.",
            "inputSchema": schema_object(
                json!({
                    "seconds": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_JOB_SECONDS,
                        "description": "Recording duration in seconds.",
                    },
                    "start_time": {
                        "type": "number",
                        "minimum": 0,
                        "description": "Optional playhead position in document seconds before recording.",
                    },
                    "name": { "type": "string", "description": "Optional clip name." },
                    "output": path_property("Optional .sdr path to save after recording."),
                    "wait_for_processing": {
                        "type": "boolean",
                        "description": "Also wait for processor analysis to catch up (default false).",
                    },
                    "timeout_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_JOB_SECONDS,
                        "description": "Overall timeout; defaults to the duration plus 30 s.",
                    },
                }),
                json!(["seconds"]),
            ),
        },
        {
            "name": "play_for",
            "description": "Play from the playhead for a wall-clock duration, then stop with the GUI's stop cleanup. Waits for completion by default.",
            "inputSchema": schema_object(
                json!({
                    "seconds": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_JOB_SECONDS,
                        "description": "Playback duration in seconds.",
                    },
                    "start_time": {
                        "type": "number",
                        "minimum": 0,
                        "description": "Optional playhead position in document seconds before playing.",
                    },
                    "timeout_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_JOB_SECONDS,
                        "description": "Overall timeout; defaults to the duration plus 30 s.",
                    },
                }),
                json!(["seconds"]),
            ),
        },
        {
            "name": "processor_wait_until_idle",
            "description": "Wait until analysis cursors have processed every chunk present when the wait began and queued GPU work is flushed. The captured target bounds the wait during continuous live capture. Waits for completion by default.",
            "inputSchema": schema_object(
                json!({
                    "processor_id": u64_property("Optional processor to wait for; omit for all processors."),
                    "target_revision": u64_property("Optional caller-defined wait tag echoed in the result; defaults to the current document ID."),
                    "timeout_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": MAX_JOB_SECONDS,
                        "description": "Timeout in seconds (default 30).",
                    },
                }),
                json!([]),
            ),
        },
        {
            "name": "job_status",
            "description": "Return one job by ID, or all known jobs when job_id is omitted.",
            "inputSchema": schema_object(
                json!({ "job_id": u64_property("Job ID; omit to list jobs.") }),
                json!([]),
            ),
        },
        {
            "name": "job_cancel",
            "description": "Request cancellation of a running job. The job still finalizes through the core's stop path and returns a structured status with any partial result.",
            "inputSchema": schema_object(
                json!({ "job_id": u64_property("Job ID to cancel.") }),
                json!(["job_id"]),
            ),
        },
        {
            "name": "spectrogram_render_png",
            "description": "Render a clip's classic spectrogram to a PNG using the waterfall jet colormap and dB normalization. Returns the output path plus clip, range, size, dB range, and sample-rate metadata.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID to render."),
                    "output": path_property("Destination PNG path."),
                    "time_range": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [start, end] in document seconds; defaults to the retained clip range.",
                    },
                    "frequency_range": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [low, high] frequency range in Hz; defaults to the clip band.",
                    },
                    "width": u64_property("Output width in pixels (default 1024)."),
                    "height": u64_property("Output height in pixels (default 512)."),
                    "db_range": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [min, max] display range in dB; defaults to adaptive quantiles.",
                    },
                }),
                json!(["clip_id", "output"]),
            ),
        },
        {
            "name": "document_new",
            "description": "Replace the active document with a new empty one.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_open",
            "description": "Open a .sdr document from disk.",
            "inputSchema": schema_object(
                json!({ "path": path_property("Path to a .sdr document.") }),
                json!(["path"]),
            ),
        },
        {
            "name": "document_save",
            "description": "Save the active document to disk.",
            "inputSchema": schema_object(
                json!({ "path": path_property("Destination .sdr path.") }),
                json!(["path"]),
            ),
        },
        {
            "name": "document_get_state",
            "description": "Return the document ID, clips, processors, spectrogram targets, and playback state.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_list_clips",
            "description": "List clips with their IDs and metadata.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_get_clip",
            "description": "Return one clip by ID.",
            "inputSchema": schema_object(
                json!({ "clip_id": u64_property("Document-scoped clip ID.") }),
                json!(["clip_id"]),
            ),
        },
        {
            "name": "document_delete_clips",
            "description": "Delete clips. Active recording clips are refused; missing IDs fail with not_found.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to delete.",
                    },
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "document_copy_clips",
            "description": "Copy clips into the session clipboard without modifying the document. Returns the copied clip IDs and clipboard count.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to copy.",
                    },
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "document_cut_clips",
            "description": "Copy clips into the session clipboard and delete them from the document. Active recording clips are refused.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to cut.",
                    },
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "document_paste_clips",
            "description": "Paste the session clipboard's clips with the earliest copied clip starting at time (default: playhead). Returns the new clip IDs and descriptors.",
            "inputSchema": schema_object(
                json!({
                    "time": {
                        "type": "number",
                        "description": "Document time in seconds for the earliest pasted clip's retained start; defaults to the playhead.",
                    },
                }),
                json!([]),
            ),
        },
        {
            "name": "document_undo",
            "description": "Undo the most recent document edit. Returns whether anything was undone and undo/redo availability.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_redo",
            "description": "Redo the most recently undone document edit. Returns whether anything was redone and undo/redo availability.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_set_clip_name",
            "description": "Rename a clip.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID."),
                    "name": { "type": "string", "description": "New clip name." },
                }),
                json!(["clip_id", "name"]),
            ),
        },
        {
            "name": "document_set_clip_direction",
            "description": "Set a clip's receive/transmit direction. Receive clips come from recordings and are analyzed; transmit clips are synthesized for transmission. Active recording clips are refused.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID."),
                    "direction": {
                        "type": "string",
                        "enum": ["receive", "transmit"],
                        "description": "Clip direction.",
                    },
                }),
                json!(["clip_id", "direction"]),
            ),
        },
        {
            "name": "document_move_clips",
            "description": "Move one or more clips together by the same time and/or frequency delta. Active recording clips are refused.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to move together.",
                    },
                    "time_delta": { "type": "number", "description": "Time shift in seconds." },
                    "frequency_delta": { "type": "number", "description": "Frequency shift in Hz." },
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "document_convert_clip",
            "description": "Convert a clip using an STFT and selected time/frequency bounds, creating a new clip placed over the selected time and frequency range. The new clip inherits the source clip's direction. Omit a bound or pass null for an unbounded side; bounds may extend beyond the clip and are zero-filled. Optionally deletes the original clip.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID to convert."),
                    "time_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [start, end] document seconds; either bound or the whole range may be null.",
                    },
                    "frequency_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [low, high] frequency bounds in Hz; either bound or the whole range may be null.",
                    },
                    "stft_size": {
                        "type": "integer",
                        "minimum": 4,
                        "description": "Power-of-two STFT size affecting time and frequency bound resolution; defaults to the clip's FFT size.",
                    },
                    "datatype": {
                        "type": "string",
                        "enum": ["i8", "i16", "f32"],
                        "description": "Output storage format (default f32).",
                    },
                    "full_scale": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Normalization full-scale for i16 output (default 32768; use 2048 for 12-bit or 512 for 10-bit data).",
                    },
                    "keep_original": {
                        "type": "boolean",
                        "description": "Keep the source clip (default true); false deletes it after conversion.",
                    },
                    "delta_t": {
                        "type": "number",
                        "description": "Time offset in seconds applied to the new clip's placement (default 0).",
                    },
                }),
                json!(["clip_id"]),
            ),
        },
        {
            "name": "document_zero_clip_region",
            "description": "Replace the selected time/frequency region of a clip in place with zeros using a full-band STFT. Omit a bound or pass null for a clip edge; the clip's descriptor, duration, and storage format are unchanged.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID to edit."),
                    "time_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [start, end] document seconds; either bound or the whole range may be null.",
                    },
                    "frequency_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [low, high] frequency bounds in Hz; either bound or the whole range may be null.",
                    },
                    "stft_size": {
                        "type": "integer",
                        "minimum": 4,
                        "description": "Power-of-two STFT size affecting time and frequency bound resolution; defaults to the clip's FFT size.",
                    },
                }),
                json!(["clip_id"]),
            ),
        },
        {
            "name": "document_noise_clip_region",
            "description": "Replace the selected time/frequency region of a clip in place with white noise using a full-band STFT. Omit a bound or pass null for a clip edge; the clip's descriptor, duration, and storage format are unchanged.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID to edit."),
                    "time_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [start, end] document seconds; either bound or the whole range may be null.",
                    },
                    "frequency_range": {
                        "type": ["array", "null"],
                        "items": { "type": ["number", "null"] },
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Optional [low, high] frequency bounds in Hz; either bound or the whole range may be null.",
                    },
                    "stft_size": {
                        "type": "integer",
                        "minimum": 4,
                        "description": "Power-of-two STFT size affecting time and frequency bound resolution; defaults to the clip's FFT size.",
                    },
                }),
                json!(["clip_id"]),
            ),
        },
        {
            "name": "document_get_processors",
            "description": "List document processors.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_set_processor",
            "description": "Add a processor (omit processor_id) or update one.",
            "inputSchema": schema_object(
                json!({
                    "processor_id": u64_property("Existing processor ID; omit to add."),
                    "type": { "type": "string", "description": "Processor type when adding (FM Demodulator, AM Demodulator, or ADSB Receiver; default FM Demodulator)." },
                    "name": { "type": "string", "description": "New processor name." },
                    "enabled": { "type": "boolean", "description": "Whether the processor runs." },
                    "associated_clip": {
                        "type": ["integer", "null"],
                        "description": "Optional clip ID to restrict the processor; null clears it.",
                    },
                    "start_time": {
                        "type": ["number", "null"],
                        "description": "Optional document time where processing starts; null clears it.",
                    },
                    "end_time": {
                        "type": ["number", "null"],
                        "description": "Optional document time where processing ends; null clears it.",
                    },
                }),
                json!([]),
            ),
        },
        {
            "name": "preferences_get",
            "description": "Return system preferences.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "preferences_set",
            "description": "Update and persist system preferences.",
            "inputSchema": schema_object(
                json!({
                    "target_bin_width_hz": { "type": "number", "description": "Target spectrogram bin width in Hz." },
                    "averaging_count": { "type": "integer", "minimum": 1, "description": "Number of STFT frames averaged into each display row." },
                    "processor_target_bin_width_hz": { "type": "number", "exclusiveMinimum": 0, "description": "Target bin width in Hz for the shared processor front-end STFT. Changing it rebuilds existing processors." },
                    "transmit_buffer_size_ms": { "type": "number", "exclusiveMinimum": 0, "description": "Lookahead size of the transmit sample buffer in milliseconds (default 100)." },
                    "processing_batch_target_ms": { "type": "number", "description": "Approximate IQ span per batch for the independent processor and spectrogram streams, in milliseconds (clamped to 5-200), quantized to each stream's FFT. Scheduling only; never changes DSP output." },
                    "continuous_recording_duration_seconds": { "type": "number", "exclusiveMinimum": 0, "description": "Retained time window for continuous mode, in seconds." },
                }),
                json!([]),
            ),
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_rejects_oversized_and_non_object_requests() {
        let (sender, _receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);

        let mut input = Vec::new();
        input.extend(std::iter::repeat_n(b'x', MAX_REQUEST_BYTES + 1));
        input.push(b'\n');
        input.extend_from_slice(b"42\n");
        input.extend_from_slice(b"[{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}]\n");
        input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n");

        let mut output = Vec::new();
        let closed = AtomicBool::new(false);
        serve(std::io::Cursor::new(input), &mut output, &handle, &closed);

        assert!(closed.load(Ordering::SeqCst));
        let responses: Vec<Value> = std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 4, "got {responses:?}");
        for (index, response) in responses[..3].iter().enumerate() {
            assert_eq!(response["id"], Value::Null, "response {index}: {response}");
            assert_eq!(response["error"]["code"], -32600, "response {index}");
        }
        assert_eq!(responses[3]["id"], 7);
        assert_eq!(responses[3]["result"], json!({}));
    }

    #[test]
    fn serve_answers_malformed_json_with_a_parse_error() {
        let (sender, _receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let mut output = Vec::new();
        let closed = AtomicBool::new(false);
        serve(
            std::io::Cursor::new(b"not json\n".to_vec()),
            &mut output,
            &handle,
            &closed,
        );

        let response: Value =
            serde_json::from_str(std::str::from_utf8(&output).unwrap().trim()).unwrap();
        assert_eq!(response["id"], Value::Null);
        assert_eq!(response["error"]["code"], -32700);
    }

    #[test]
    fn tools_list_includes_the_required_surface() {
        let tools = tools();
        let names: Vec<&str> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        for required in [
            "app_status",
            "app_shutdown",
            "ping",
            "hardware_enumerate",
            "hardware_get_state",
            "hardware_configure",
            "hardware_set_active",
            "viewport_get",
            "viewport_set",
            "selection_get",
            "selection_set",
            "canvas_box_select",
            "canvas_clip_box_bounds",
            "canvas_clip_box_select",
            "clip_region_get",
            "convert_dialog_get_state",
            "clip_edit_dialog_get_state",
            "map_get_state",
            "map_set_open",
            "map_set_view",
            "map_download",
            "map_render_png",
            "record_for",
            "play_for",
            "processor_wait_until_idle",
            "job_status",
            "job_cancel",
            "document_new",
            "document_open",
            "document_save",
            "document_get_state",
            "document_list_clips",
            "document_get_clip",
            "document_delete_clips",
            "document_copy_clips",
            "document_cut_clips",
            "document_paste_clips",
            "document_undo",
            "document_redo",
            "document_set_clip_name",
            "document_set_clip_direction",
            "document_move_clips",
            "document_convert_clip",
            "document_zero_clip_region",
            "document_noise_clip_region",
            "document_get_processors",
            "document_set_processor",
            "preferences_get",
            "preferences_set",
            "spectrogram_render_png",
        ] {
            assert!(names.contains(&required), "missing tool {required}");
        }
    }

    #[test]
    fn initialize_advertises_tools() {
        let (sender, _receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let result = handle_request(&handle, "initialize", &Value::Null).unwrap();
        assert_eq!(result["protocolVersion"], PROTOCOL_VERSION);
        assert!(result["capabilities"]["tools"].is_object());
    }

    #[test]
    fn advertised_tools_match_the_documented_surface() {
        let tools = tools();
        let listed: Vec<&str> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        for required in [
            "hardware_configure",
            "selection_get",
            "canvas_clip_box_bounds",
            "canvas_clip_box_select",
            "clip_region_get",
            "convert_dialog_get_state",
            "clip_edit_dialog_get_state",
            "map_get_state",
            "map_set_open",
            "map_set_view",
            "map_download",
            "map_render_png",
            "document_zero_clip_region",
            "document_noise_clip_region",
        ] {
            assert!(listed.contains(&required), "missing tool {required}");
        }

        let configure = tools
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == "hardware_configure")
            .unwrap();
        let properties = &configure["inputSchema"]["properties"];
        assert_eq!(properties["sample_format"]["type"], "string");
        assert_eq!(
            properties["sample_format"]["enum"],
            json!(["i8", "i16", "f32"])
        );
        assert_eq!(properties["full_scale"]["type"], "number");
        assert_eq!(properties["full_scale"]["exclusiveMinimum"], 0);
        assert_eq!(properties["dc_block"]["type"], "boolean");
    }

    #[test]
    fn read_only_tool_set_covers_documented_reads() {
        for name in [
            "ping",
            "app_status",
            "hardware_list",
            "hardware_get_state",
            "viewport_get",
            "selection_get",
            "canvas_clip_box_bounds",
            "clip_region_get",
            "convert_dialog_get_state",
            "clip_edit_dialog_get_state",
            "map_get_state",
            "document_get_state",
            "document_list_clips",
            "document_get_clip",
            "document_get_processors",
            "preferences_get",
        ] {
            assert!(is_read_only_tool(name), "{name} must stay available");
        }
        for name in [
            "document_new",
            "selection_set",
            "canvas_clip_box_select",
            "map_set_open",
            "map_set_view",
            "map_download",
            "job_status",
            "job_cancel",
        ] {
            assert!(
                !is_read_only_tool(name),
                "{name} is not handled by the read-only fast path"
            );
        }
    }

    #[test]
    fn spectrogram_render_arguments_are_validated() {
        let mut core = crate::core::Core::without_gpu(None);
        let error = execute_tool(&mut core, "spectrogram_render_png", &json!({})).unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));

        let error = execute_tool(
            &mut core,
            "spectrogram_render_png",
            &json!({
                "clip_id": 0,
                "output": "out.png",
                "time_range": [0.0],
            }),
        )
        .unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));
    }

    #[test]
    fn direct_tool_calls_drive_the_core() {
        let mut core = crate::core::Core::without_gpu(None);
        let state = execute_tool(&mut core, "document_get_state", &json!({})).unwrap();
        let first_document_id = state["document_id"].as_u64().expect("document id");
        assert!(first_document_id > 0);

        let new_state = execute_tool(&mut core, "document_new", &json!({})).unwrap();
        assert_ne!(new_state["document_id"].as_u64(), Some(first_document_id));

        let missing = execute_tool(
            &mut core,
            "document_delete_clips",
            &json!({ "clip_ids": [0] }),
        )
        .unwrap_err();
        assert!(matches!(missing, CoreError::NotFound { .. }));

        let prefs = execute_tool(
            &mut core,
            "preferences_set",
            &json!({
                "target_bin_width_hz": 250.0,
                "averaging_count": 4,
                "processor_target_bin_width_hz": 1250.0,
                "processing_batch_target_ms": 30.0,
                "transmit_buffer_size_ms": 150.0,
            }),
        )
        .unwrap();
        assert_eq!(prefs["spectrogram"]["target_bin_width_hz"], 250.0);
        assert_eq!(prefs["spectrogram"]["averaging_count"], 4);
        assert_eq!(prefs["spectrogram"]["retained_row_mb_per_s_per_msps"], 2.0);
        assert_eq!(prefs["processor_target_bin_width_hz"], 1250.0);
        assert_eq!(prefs["processing_batch_target_ms"], 30.0);
        assert_eq!(prefs["transmit_buffer_size_ms"], 150.0);

        // Out-of-range values clamp to the documented bounds.
        let prefs = execute_tool(
            &mut core,
            "preferences_set",
            &json!({ "processing_batch_target_ms": 1.0 }),
        )
        .unwrap();
        assert_eq!(prefs["processing_batch_target_ms"], 5.0);
    }

    #[test]
    fn clipboard_and_history_tools_drive_the_core() {
        let mut core = crate::core::Core::without_gpu(None);
        let clip_id = core
            .shared
            .lock()
            .insert_clip_data(crate::document::ClipData {
                descriptor: crate::document::ClipDescriptor {
                    name: "Original".to_string(),
                    direction: crate::document::ClipDirection::Receive,
                    frequency: 100e6,
                    sample_rate: 2.4e6,
                    reference_time: 0.0,
                    chunk_size: 128,
                    fft_size: 8192,
                    averaging_count: 8,
                },
                chunks: crate::chunked_deque::ChunkedDeque::new(),
            });
        core.refresh_view();

        let copied = execute_tool(
            &mut core,
            "document_copy_clips",
            &json!({ "clip_ids": [clip_id] }),
        )
        .unwrap();
        assert_eq!(copied["copied"], json!([clip_id]));

        let pasted =
            execute_tool(&mut core, "document_paste_clips", &json!({ "time": 5.0 })).unwrap();
        let pasted_id = pasted["pasted"][0].as_u64().unwrap() as usize;
        assert_eq!(
            execute_tool(
                &mut core,
                "document_get_clip",
                &json!({ "clip_id": pasted_id })
            )
            .unwrap()["reference_time"],
            5.0
        );

        let undone = execute_tool(&mut core, "document_undo", &json!({})).unwrap();
        assert_eq!(undone["undone"], true);
        let missing = execute_tool(
            &mut core,
            "document_get_clip",
            &json!({ "clip_id": pasted_id }),
        )
        .unwrap_err();
        assert!(matches!(missing, CoreError::NotFound { .. }));

        let redone = execute_tool(&mut core, "document_redo", &json!({})).unwrap();
        assert_eq!(redone["redone"], true);

        let flagged = execute_tool(
            &mut core,
            "document_set_clip_direction",
            &json!({ "clip_id": clip_id, "direction": "transmit" }),
        )
        .unwrap();
        assert_eq!(flagged["direction"], "transmit");
        assert_eq!(
            execute_tool(
                &mut core,
                "document_get_clip",
                &json!({ "clip_id": clip_id })
            )
            .unwrap()["direction"],
            "transmit"
        );
        let invalid_flag = execute_tool(
            &mut core,
            "document_set_clip_direction",
            &json!({ "clip_id": clip_id, "direction": "sideways" }),
        )
        .unwrap_err();
        assert!(matches!(invalid_flag, CoreError::InvalidArgument { .. }));

        let cut = execute_tool(
            &mut core,
            "document_cut_clips",
            &json!({ "clip_ids": [clip_id] }),
        )
        .unwrap();
        assert_eq!(cut["cut"], json!([clip_id]));
    }

    #[test]
    fn associated_clip_is_set_kept_and_cleared_through_mcp() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{ClipData, ClipDescriptor};

        let mut core = crate::core::Core::without_gpu(None);
        let clip_id = core.shared.lock().insert_clip_data(ClipData {
            descriptor: ClipDescriptor {
                name: "Clip".into(),
                direction: crate::document::ClipDirection::Receive,
                frequency: 0.0,
                sample_rate: 128.0,
                reference_time: 0.0,
                chunk_size: 128,
                fft_size: 128,
                averaging_count: 2,
            },
            chunks: ChunkedDeque::new(),
        });
        core.refresh_view();
        assert_eq!(clip_id, 0);

        // An integer sets the association.
        let created = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "associated_clip": 0 }),
        )
        .unwrap();
        let processor_id = created["processor_id"].as_u64().unwrap();
        assert_eq!(created["processor"]["associated_clip"], 0);

        // Omitting the field leaves the association unchanged.
        let renamed = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "processor_id": processor_id, "name": "Renamed" }),
        )
        .unwrap();
        assert_eq!(renamed["processor"]["associated_clip"], 0);

        // An explicit JSON null clears it.
        let cleared = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "processor_id": processor_id, "associated_clip": null }),
        )
        .unwrap();
        assert!(cleared["processor"]["associated_clip"].is_null());
        assert!(
            core.document.document.processors[&(processor_id as usize)]
                .associated_clip
                .is_none()
        );

        // Start time uses the same null-clears/omitted-keeps convention.
        let timed = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "processor_id": processor_id, "start_time": 12.5, "end_time": 20.0 }),
        )
        .unwrap();
        assert_eq!(timed["processor"]["start_time"], 12.5);
        assert_eq!(timed["processor"]["end_time"], 20.0);
        let untouched = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "processor_id": processor_id, "name": "Timed" }),
        )
        .unwrap();
        assert_eq!(untouched["processor"]["start_time"], 12.5);
        let cleared_time = execute_tool(
            &mut core,
            "document_set_processor",
            &json!({ "processor_id": processor_id, "start_time": null, "end_time": null }),
        )
        .unwrap();
        assert!(cleared_time["processor"]["start_time"].is_null());
        assert!(cleared_time["processor"]["end_time"].is_null());
    }

    #[test]
    fn hardware_tools_configure_and_validate_a_synthetic_stream() {
        use crate::hardware::SyntheticSource;

        let mut core = crate::core::Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));
        core.tick();

        let state = execute_tool(
            &mut core,
            "hardware_configure",
            &json!({
                "stream_index": 0,
                "frequency": 110_000_000.0,
                "sample_rate": 20_000_000.0,
                "bandwidth": 20_000_000.0,
                "gains": { "LNA": 24.0, "VGA": 30.0, "AMP": 10.0 },
                "active": true,
            }),
        )
        .unwrap();
        let stream = &state["devices"][0]["rx_streams"][0];
        assert_eq!(stream["frequency"], 110_000_000.0);
        assert_eq!(stream["sample_rate"], 20_000_000.0);
        assert_eq!(stream["gains"]["LNA"], 24.0);

        let error = execute_tool(
            &mut core,
            "hardware_configure",
            &json!({ "stream_index": 0, "gains": { "NOT_A_GAIN": 1.0 } }),
        )
        .unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));

        let state = execute_tool(
            &mut core,
            "hardware_set_active",
            &json!({ "stream_index": 0, "active": false }),
        )
        .unwrap();
        assert_eq!(state["devices"][0]["rx_streams"][0]["active"], false);

        let error = execute_tool(
            &mut core,
            "hardware_configure",
            &json!({ "direction": "tx", "dc_block": true }),
        )
        .unwrap_err();
        assert!(matches!(error, CoreError::InvalidArgument { .. }));

        let state = execute_tool(
            &mut core,
            "hardware_set_active",
            &json!({ "direction": "tx", "stream_index": 0, "active": true }),
        )
        .unwrap();
        assert_eq!(state["devices"][0]["tx_streams"][0]["active"], true);
        assert_eq!(state["devices"][0]["rx_streams"][0]["active"], false);
    }

    #[test]
    fn record_for_tool_records_saves_and_returns_clips() {
        use crate::hardware::SyntheticSource;

        let dir = std::env::temp_dir().join(format!(
            "sdr-mcp-record-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcp-record.sdr");

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping MCP record test");
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let (handle_sender, handle_receiver) = std::sync::mpsc::channel();
        let join = std::thread::spawn(move || {
            let mut core = crate::core::Core::new(
                crate::core::AppMode::Headless,
                Some(Box::new(SyntheticSource::realtime())),
                Some(crate::analysis::Analysis::new(device, queue)),
                None,
                None,
            );
            let (job_sender, job_receiver) = std::sync::mpsc::channel();
            handle_sender
                .send(CoreHandle::new(job_sender))
                .expect("test holds the receiver");
            while !stop_thread.load(Ordering::SeqCst) {
                crate::core::drain_commands(&job_receiver, &mut core);
                core.tick();
                std::thread::sleep(core.tick_interval());
            }
            core.shutdown();
        });

        let handle = handle_receiver.recv().unwrap();
        let mut harness = ServeHarness::start(handle);
        harness.send(tool_call(
            1,
            "record_for",
            json!({
                "seconds": 0.5,
                "name": "Mcp Capture",
                "output": path.to_string_lossy(),
            }),
        ));
        let response = harness.wait_for_id(1, Duration::from_secs(30));
        harness.finish();
        stop_core(stop, join);

        assert_eq!(response["result"]["isError"], false);
        let job = &response["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "completed");
        let content = &job["result"];
        let clips = content["clips"].as_array().unwrap();
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0]["name"], "Mcp Capture");
        let duration = content["duration_seconds"].as_f64().unwrap();
        assert!(
            (duration - 0.5).abs() < 0.1,
            "recorded {duration} s for a 0.5 s request"
        );
        assert_eq!(content["saved"], path.display().to_string());

        let (device, queue) = crate::test_gpu::gpu().unwrap();
        let stored = crate::document::read_stored_document(&path).unwrap();
        let mut loaded =
            crate::core_state::CoreState::new(device.limits().max_storage_buffer_binding_size);
        loaded
            .load_from_stored(stored, Some((&device, &queue)))
            .unwrap();
        assert_eq!(loaded.document.clips.len(), 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn record_for_requires_a_positive_seconds_argument() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);
        harness.send(tool_call(1, "record_for", json!({})));
        let response = harness.wait_for_id(1, Duration::from_secs(5));
        harness.finish();
        stop_core(stop, core_join);

        assert_eq!(response["result"]["isError"], true);
        assert_eq!(
            response["result"]["structuredContent"]["error"]["code"],
            "invalid_argument"
        );
    }

    #[test]
    fn document_tools_stop_an_active_recording_before_replacing() {
        use crate::core::{PlaybackAction, PlaybackState};
        use crate::hardware::SyntheticSource;

        let Some((device, queue)) = crate::test_gpu::gpu() else {
            eprintln!("no GPU adapter, skipping MCP recording test");
            return;
        };
        let mut core = crate::core::Core::new(
            crate::core::AppMode::Headless,
            Some(Box::new(SyntheticSource::new(256))),
            Some(crate::analysis::Analysis::new(device, queue)),
            None,
            None,
        );

        let _recording_id = core.start_recording();
        core.tick();
        assert!(core.is_recording());

        let state = execute_tool(&mut core, "document_new", &json!({})).unwrap();
        assert_eq!(state["playback"]["state"], "stopped");
        assert!(core.playback_state.is_none());
        // A tick after the MCP replacement must not panic.
        core.tick();

        let dir = std::env::temp_dir().join(format!("sdr-mcp-doc-switch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("document.sdr");
        crate::document::write_stored_document(&crate::document::StoredDocument::default(), &path)
            .unwrap();

        let recording_id = core.start_recording();
        core.set_playback_state(Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::PlayAndRecord(recording_id),
        }));
        core.tick();
        assert!(core.is_recording());

        let state = execute_tool(
            &mut core,
            "document_open",
            &json!({ "path": path.to_string_lossy() }),
        )
        .unwrap();
        assert_eq!(state["playback"]["state"], "stopped");
        assert!(core.playback_state.is_none());
        core.tick();

        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ------------------------------------------------------------------
    // Job registry / long-running call tests (synthetic source, no hardware)
    // ------------------------------------------------------------------

    fn spawn_synthetic_core() -> (CoreHandle, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        use crate::hardware::SyntheticSource;

        let gpu = crate::test_gpu::gpu();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let (handle_sender, handle_receiver) = std::sync::mpsc::channel();
        let join = std::thread::spawn(move || {
            let analysis = gpu.as_ref().map(|(device, queue)| {
                crate::analysis::Analysis::new(device.clone(), queue.clone())
            });
            let mut core = crate::core::Core::new(
                crate::core::AppMode::Headless,
                Some(Box::new(SyntheticSource::new(256))),
                analysis,
                None,
                None,
            );
            let (job_sender, job_receiver) = std::sync::mpsc::channel();
            handle_sender
                .send(CoreHandle::new(job_sender))
                .expect("test holds the receiver");
            while !stop_thread.load(Ordering::SeqCst) {
                crate::core::drain_commands(&job_receiver, &mut core);
                core.tick();
                std::thread::sleep(core.tick_interval());
            }
            core.shutdown();
        });
        (handle_receiver.recv().unwrap(), stop, join)
    }

    #[derive(Clone)]
    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuffer {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct ServeHarness {
        writer: std::os::unix::net::UnixStream,
        buffer: Arc<Mutex<Vec<u8>>>,
        serve: std::thread::JoinHandle<()>,
    }

    impl ServeHarness {
        fn start(handle: CoreHandle) -> Self {
            let (reader, writer) = std::os::unix::net::UnixStream::pair().unwrap();
            let closed = Arc::new(AtomicBool::new(false));
            let buffer = Arc::new(Mutex::new(Vec::new()));
            let output = SharedBuffer(buffer.clone());
            let serve = std::thread::spawn(move || {
                serve(io::BufReader::new(reader), output, &handle, &closed);
            });
            ServeHarness {
                writer,
                buffer,
                serve,
            }
        }

        fn send(&mut self, value: Value) {
            writeln!(self.writer, "{value}").unwrap();
            self.writer.flush().unwrap();
        }

        fn responses(&self) -> Vec<Value> {
            let bytes = self.buffer.lock().unwrap().clone();
            let text = String::from_utf8_lossy(&bytes).into_owned();
            // The writer is another thread: ignore a trailing partial line.
            let complete = match text.rfind('\n') {
                Some(index) => &text[..=index],
                None => "",
            };
            complete
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        fn wait_for_id(&self, id: u64, timeout: Duration) -> Value {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                if let Some(response) = self
                    .responses()
                    .into_iter()
                    .find(|response| response["id"] == id)
                {
                    return response;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("no response for id {id} within {timeout:?}");
        }

        fn finish(self) {
            drop(self.writer);
            self.serve.join().unwrap();
        }
    }

    fn stop_core(stop: Arc<AtomicBool>, join: std::thread::JoinHandle<()>) {
        stop.store(true, Ordering::SeqCst);
        join.join().unwrap();
    }

    fn tool_call(id: u64, name: &str, arguments: Value) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        })
    }

    #[test]
    fn job_registry_tracks_progress_completion_and_cancel() {
        let registry = JobRegistry::default();
        let (job_id, cancel) = registry.register("record_for");
        assert_eq!(registry.running_jobs(), 1);

        registry.set_progress(job_id, 0.5);
        let running = registry.snapshot(job_id).unwrap();
        assert_eq!(running["state"], "running");
        assert_eq!(running["progress"], 0.5);

        let cancelled = registry.cancel(job_id).unwrap();
        assert_eq!(cancelled["state"], "cancelled");
        assert!(cancel.load(Ordering::SeqCst));

        // The worker finalizes and must keep the cancelled state.
        let finished = registry.finish(
            job_id,
            JobState::Completed,
            Some(json!({ "partial": true })),
            None,
        );
        assert_eq!(finished["state"], "cancelled");
        assert_eq!(finished["result"]["partial"], true);
        assert_eq!(registry.running_jobs(), 0);
        assert!(registry.snapshot(999).is_none());
    }

    #[test]
    fn serve_play_for_completes_and_reports_job_status() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(
            1,
            "play_for",
            json!({ "seconds": 0.15, "start_time": 0.0 }),
        ));
        let completed = harness.wait_for_id(1, Duration::from_secs(5));
        assert_eq!(completed["result"]["isError"], false);
        let job = &completed["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "completed");
        assert_eq!(job["action"], "play_for");
        assert_eq!(job["result"]["state"], "stopped");
        assert!(job["result"]["elapsed_seconds"].as_f64().unwrap() >= 0.1);

        // Registry polling and app_status expose the finished job.
        harness.send(tool_call(
            2,
            "job_status",
            json!({ "job_id": job["job_id"] }),
        ));
        let status = harness.wait_for_id(2, Duration::from_secs(5));
        assert_eq!(
            status["result"]["structuredContent"]["job"]["state"],
            "completed"
        );

        harness.send(tool_call(3, "job_status", json!({})));
        let all = harness.wait_for_id(3, Duration::from_secs(5));
        assert_eq!(
            all["result"]["structuredContent"]["jobs"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn serve_honors_cancellation_notification_with_partial_result() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(
            1,
            "play_for",
            json!({ "seconds": 5.0, "start_time": 0.0 }),
        ));
        // Give the worker time to start playback, then cancel the request.
        std::thread::sleep(Duration::from_millis(80));
        harness.send(json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": 1, "reason": "test cancellation" },
        }));

        let response = harness.wait_for_id(1, Duration::from_secs(5));
        let job = &response["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "cancelled");
        // Playback was stopped and a partial result is still returned.
        assert_eq!(job["result"]["state"], "stopped");
        assert!(job["result"]["elapsed_seconds"].as_f64().unwrap() < 2.0);

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn serve_returns_a_structured_timeout_instead_of_hanging() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(
            1,
            "play_for",
            json!({ "seconds": 5.0, "timeout_s": 0.1 }),
        ));
        let started = Instant::now();
        let response = harness.wait_for_id(1, Duration::from_secs(5));
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timeout must not wait for the full duration"
        );
        let job = &response["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "timed_out");
        assert_eq!(job["result"]["state"], "stopped");

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn serve_rejects_extreme_job_durations_without_panicking() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);

        for (id, name, arguments) in [
            (1, "record_for", json!({ "seconds": 1e20 })),
            (2, "play_for", json!({ "seconds": 1.0, "timeout_s": 1e19 })),
            (3, "processor_wait_until_idle", json!({ "timeout_s": 1e20 })),
        ] {
            harness.send(tool_call(id, name, arguments));
            let response = harness.wait_for_id(id, Duration::from_secs(5));
            assert_eq!(response["result"]["isError"], true, "{name} must fail");
            assert_eq!(
                response["result"]["structuredContent"]["error"]["code"], "invalid_argument",
                "{name} must reject the out-of-range duration"
            );
        }

        // The serve thread survived (a panic would have killed it before the
        // responses above) and no job was registered, so mutations still work.
        harness.send(tool_call(4, "document_new", json!({})));
        let response = harness.wait_for_id(4, Duration::from_secs(5));
        assert_eq!(response["result"]["isError"], false);

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn panicking_job_still_releases_the_registry() {
        let registry = JobRegistry::default();
        let (job_id, _cancel) = registry.register("record_for");
        assert_eq!(registry.running_jobs(), 1);

        let (state, result, error) = run_job_guarded(|| panic!("deliberate test panic"));
        assert_eq!(state, JobState::Failed);
        assert!(result.is_none());
        assert_eq!(error.as_ref().unwrap()["code"], "internal");

        let job = registry.finish(job_id, state, result, error);
        assert_eq!(job["state"], "failed");
        assert_eq!(job["error"]["code"], "internal");
        assert_eq!(registry.running_jobs(), 0);

        // A zero running count is what admits later mutating tools.
        assert!(registry.snapshot(job_id).is_some());
    }

    #[test]
    fn job_duration_accepts_the_maximum_and_rejects_beyond_it() {
        assert_eq!(
            job_duration("seconds", MAX_JOB_SECONDS).unwrap(),
            Duration::from_secs_f64(MAX_JOB_SECONDS)
        );
        assert!(job_duration("seconds", MAX_JOB_SECONDS + 1.0).is_err());
        assert!(job_duration("seconds", 1e20).is_err());
        assert!(job_duration("timeout_s", 1e19).is_err());
        assert!(job_duration("timeout_s", f64::INFINITY).is_err());
        assert!(job_duration("timeout_s", f64::NAN).is_err());
        assert!(job_duration("seconds", 0.0).is_err());
    }

    #[test]
    fn serve_record_for_returns_clips_after_an_external_stop() {
        if crate::test_gpu::gpu().is_none() {
            eprintln!("no GPU adapter, skipping MCP record test");
            return;
        }
        let (handle, stop, core_join) = spawn_synthetic_core();
        let external = handle.clone();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(1, "record_for", json!({ "seconds": 0.5 })));
        // Let the job start and create at least one clip, then stop the
        // recording the way the GUI Stop button does; the job's own deadline
        // and stop come later.
        std::thread::sleep(Duration::from_millis(200));
        external
            .call(CoreCommand::PlaybackStop { token: None })
            .unwrap();

        let response = harness.wait_for_id(1, Duration::from_secs(5));
        let job = &response["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "completed");
        assert_eq!(job["result"]["stopped"], true);
        let clips = job["result"]["clips"].as_array().unwrap();
        assert!(
            !clips.is_empty(),
            "an externally stopped recording must still return its clips"
        );

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn serve_play_for_does_not_stop_a_newer_transport_action() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let external = handle.clone();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(
            1,
            "play_for",
            json!({ "seconds": 0.5, "start_time": 0.0 }),
        ));
        std::thread::sleep(Duration::from_millis(100));
        // Human Stop, then a new human Play; the job's late stop must not tear
        // down the newer action.
        external
            .call(CoreCommand::PlaybackStop { token: None })
            .unwrap();
        let restarted = external
            .call(CoreCommand::PlaybackStart { start_time: None })
            .unwrap();
        assert_eq!(restarted["state"], "playing");

        let response = harness.wait_for_id(1, Duration::from_secs(5));
        let job = &response["result"]["structuredContent"]["job"];
        assert_eq!(job["state"], "completed");
        assert_eq!(job["result"]["stopped"], false);
        assert_eq!(job["result"]["state"], "playing");

        let current = external.call(CoreCommand::AppStatus).unwrap();
        assert_eq!(current["playback"]["state"], "playing");
        external
            .call(CoreCommand::PlaybackStop { token: None })
            .unwrap();

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn serve_rejects_a_conflicting_write_while_a_job_runs() {
        let (handle, stop, core_join) = spawn_synthetic_core();
        let mut harness = ServeHarness::start(handle);

        harness.send(tool_call(
            1,
            "play_for",
            json!({ "seconds": 2.0, "start_time": 0.0 }),
        ));
        // The job is running; a mutating tool must get `busy`.
        std::thread::sleep(Duration::from_millis(50));
        harness.send(tool_call(2, "document_new", json!({})));
        let response = harness.wait_for_id(2, Duration::from_secs(5));
        assert_eq!(response["result"]["isError"], true);
        assert_eq!(
            response["result"]["structuredContent"]["error"]["code"],
            "busy"
        );

        // Reads are still allowed.
        harness.send(tool_call(3, "app_status", json!({})));
        let status = harness.wait_for_id(3, Duration::from_secs(5));
        assert_eq!(status["result"]["isError"], false);
        assert_eq!(status["result"]["structuredContent"]["mode"], "headless");
        assert!(
            !status["result"]["structuredContent"]["running_jobs"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Cancel so the session can finish promptly.
        harness.send(tool_call(4, "job_cancel", json!({ "job_id": 1 })));
        let _ = harness.wait_for_id(4, Duration::from_secs(5));
        let _ = harness.wait_for_id(1, Duration::from_secs(5));

        harness.finish();
        stop_core(stop, core_join);
    }

    #[test]
    fn map_tools_report_state_and_validate_arguments() {
        let mut headless = crate::core::Core::without_gpu(None);
        let state = execute_tool(&mut headless, "map_get_state", &json!({})).unwrap();
        assert_eq!(state["mode"], "headless");
        assert_eq!(state["open"], false);
        assert!(state["downloaded_files"].is_boolean());
        assert_eq!(state["load_status"], "closed");
        assert!(matches!(
            execute_tool(&mut headless, "map_set_open", &json!({"open": true})).unwrap_err(),
            CoreError::Unavailable { .. }
        ));
        assert!(matches!(
            execute_tool(&mut headless, "map_set_view", &json!({"center_lon": 10.0})).unwrap_err(),
            CoreError::Unavailable { .. }
        ));

        let mut gui = crate::core::Core::new(crate::core::AppMode::Gui, None, None, None, None);
        let state = execute_tool(&mut gui, "map_set_open", &json!({"open": true})).unwrap();
        assert_eq!(state["mode"], "gui");
        assert_eq!(state["open"], true);
        let state = execute_tool(
            &mut gui,
            "map_set_view",
            &json!({"center_lon": 10.0, "center_lat": 45.0, "scale": 2.0}),
        )
        .unwrap();
        assert_eq!(state["view"]["center_lon"], 10.0);
        assert_eq!(state["view"]["center_lat"], 45.0);
        assert_eq!(state["view"]["scale"], 2.0);
        assert!(matches!(
            execute_tool(&mut gui, "map_set_view", &json!({"center_lon": 200.0})).unwrap_err(),
            CoreError::InvalidArgument { .. }
        ));
        assert!(matches!(
            execute_tool(
                &mut gui,
                "map_render_png",
                &json!({"bounds": [0.0, 0.0, 0.0, 10.0]})
            )
            .unwrap_err(),
            CoreError::InvalidArgument { .. }
        ));
        assert!(matches!(
            execute_tool(&mut gui, "map_render_png", &json!({"width": 8})).unwrap_err(),
            CoreError::InvalidArgument { .. }
        ));
        let state = execute_tool(&mut gui, "map_set_open", &json!({"open": false})).unwrap();
        assert_eq!(state["open"], false);
        assert_eq!(state["memory_bytes"], 0);
    }

    #[test]
    fn map_render_png_reply_embeds_image_content() {
        let reply = tool_reply(
            "map_render_png",
            Ok(json!({ "png_base64": "Zm9v", "width": 16, "height": 16 })),
        );
        assert_eq!(reply["isError"], false);
        assert_eq!(reply["content"][0]["type"], "image");
        assert_eq!(reply["content"][0]["mimeType"], "image/png");
        assert_eq!(reply["content"][0]["data"], "Zm9v");
        assert_eq!(reply["structuredContent"]["width"], 16);
        assert!(reply["structuredContent"].get("png_base64").is_none());
    }
}
