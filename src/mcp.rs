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

use crate::core::{CoreCommand, CoreError, CoreHandle};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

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
    let stdin = io::stdin();
    let stdout = io::stdout();
    let input = stdin.lock();
    let output = stdout.lock();
    serve(input, output, &handle, &closed);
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

fn serve(
    mut input: impl BufRead,
    mut output: impl Write,
    handle: &CoreHandle,
    closed: &AtomicBool,
) {
    loop {
        let line = match read_bounded_line(&mut input, MAX_REQUEST_BYTES) {
            Ok(Some(BoundedLine::Line(line))) => line,
            Ok(Some(BoundedLine::TooLong)) => {
                write_response(
                    &mut output,
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": RpcError::invalid_request(format!(
                            "request exceeds the {MAX_REQUEST_BYTES}-byte limit"
                        ))
                        .to_json(),
                    }),
                );
                continue;
            }
            Ok(None) => break,
            Err(error) => {
                log::warn!("MCP stdio read error: {error}");
                break;
            }
        };

        let Ok(line) = std::str::from_utf8(&line) else {
            write_response(
                &mut output,
                json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": RpcError::parse("parse error: request is not valid UTF-8").to_json(),
                }),
            );
            continue;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let request: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => {
                write_response(
                    &mut output,
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": RpcError::parse(format!("parse error: {error}")).to_json(),
                    }),
                );
                continue;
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
                &mut output,
                json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": RpcError::invalid_request(message).to_json(),
                }),
            );
            continue;
        };

        let id = object.get("id").cloned();
        let Some(id) = id else {
            // Notification (e.g. notifications/initialized): no response.
            continue;
        };
        let method = object
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let params = object.get("params").cloned().unwrap_or(Value::Null);

        let terminating = is_shutdown_request(&method, &params);
        let response = match handle_request(handle, &method, &params) {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err(error) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": error.to_json(),
            }),
        };
        write_response(&mut output, response);

        if terminating {
            break;
        }
    }

    closed.store(true, Ordering::SeqCst);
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
    handle: &CoreHandle,
    method: &str,
    params: &Value,
) -> Result<Value, RpcError> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": "sdr", "version": env!("CARGO_PKG_VERSION") },
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| RpcError::invalid_params("tools/call requires a string name"))?;
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if name == "ping" {
                return Ok(tool_result(json!({ "pong": true })));
            }
            if name == "record_for" {
                let (seconds, clip_name, output) =
                    parse_record_for(&arguments).map_err(|error| {
                        RpcError::invalid_params(format!("invalid arguments for {name}: {error:?}"))
                    })?;
                // Blocks this MCP thread, not the core: the runner keeps
                // draining commands and ticking while we sleep.
                let reply = record_for_blocking(handle, seconds, clip_name, output);
                return Ok(tool_reply(name, reply));
            }
            let command = command_for_tool(name, &arguments).map_err(|error| {
                RpcError::invalid_params(format!("invalid arguments for {name}: {error:?}"))
            })?;
            let reply = handle.call(command);
            Ok(tool_reply(name, reply))
        }
        "shutdown" => Ok(Value::Null),
        other => Err(RpcError::method_not_found(other)),
    }
}

fn tool_reply(name: &str, reply: Result<Value, CoreError>) -> Value {
    match reply {
        Ok(value) => tool_result(value),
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

/// Start recording, sleep for the requested wall-clock duration, then stop
/// and (optionally) save. The core continues ticking on its owner thread.
fn record_for_blocking(
    handle: &CoreHandle,
    seconds: f64,
    name: Option<String>,
    output: Option<PathBuf>,
) -> Result<Value, CoreError> {
    handle.call(CoreCommand::RecordingStart)?;
    std::thread::sleep(Duration::from_secs_f64(seconds));
    handle.call(CoreCommand::RecordingStop { name, path: output })
}

fn parse_record_for(
    arguments: &Value,
) -> Result<(f64, Option<String>, Option<PathBuf>), CoreError> {
    let seconds = arguments
        .get("seconds")
        .and_then(Value::as_f64)
        .ok_or_else(|| CoreError::invalid("missing number argument \"seconds\""))?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(CoreError::invalid("seconds must be a positive number"));
    }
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

fn command_for_tool(name: &str, arguments: &Value) -> Result<CoreCommand, CoreError> {
    let command = match name {
        "app_status" => CoreCommand::AppStatus,
        "app_shutdown" => CoreCommand::AppShutdown,
        "hardware_enumerate" => CoreCommand::HardwareEnumerate,
        "hardware_list" | "hardware_get_state" => CoreCommand::HardwareGetState,
        "hardware_configure" => CoreCommand::HardwareConfigure {
            device_id: optional_string(arguments, "device_id")?,
            stream_index: optional_usize(arguments, "stream_index")?,
            frequency: optional_f64(arguments, "frequency")?,
            sample_rate: optional_f64(arguments, "sample_rate")?,
            bandwidth: optional_f64(arguments, "bandwidth")?,
            gains: optional_gain_map(arguments, "gains")?,
            active: optional_bool(arguments, "active")?,
        },
        "hardware_set_active" => CoreCommand::HardwareSetActive {
            device_id: optional_string(arguments, "device_id")?,
            stream_index: optional_usize(arguments, "stream_index")?,
            active: required_bool(arguments, "active")?,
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
            generation: optional_u64(arguments, "generation")?,
        },
        "document_set_clip_name" => CoreCommand::DocumentSetClipName {
            clip_id: required_usize(arguments, "clip_id")?,
            name: required_str(arguments, "name")?.to_string(),
            generation: optional_u64(arguments, "generation")?,
        },
        "document_get_processors" => CoreCommand::DocumentGetProcessors,
        "document_set_processor" => {
            let processor_id = optional_usize(arguments, "processor_id")?;
            let mut patch = Map::new();
            for key in ["name", "enabled", "associated_clip"] {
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
                generation: optional_u64(arguments, "generation")?,
            }
        }
        "preferences_get" => CoreCommand::PreferencesGet,
        "preferences_set" => CoreCommand::PreferencesSet {
            target_bin_width_hz: optional_f64(arguments, "target_bin_width_hz")?,
            target_memory_mb_per_s_per_msps: optional_f64(
                arguments,
                "target_memory_mb_per_s_per_msps",
            )?,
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
            "description": "Report mode, document generation, playback, hardware, analysis status, preferences, and running jobs.",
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
            "description": "List hardware devices and receive streams.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_get_state",
            "description": "Return hardware devices, streams, active streams, and the last hardware error.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "hardware_configure",
            "description": "Tune a receive stream (frequency, sample rate, bandwidth, gains) and optionally activate it. Returns the updated hardware state; invalid or out-of-range values leave it unchanged.",
            "inputSchema": schema_object(
                json!({
                    "device_id": {
                        "type": "string",
                        "description": "Device ID; omit when exactly one device is present.",
                    },
                    "stream_index": u64_property("RX stream index; omit when the device has one stream."),
                    "frequency": { "type": "number", "description": "Center frequency in Hz." },
                    "sample_rate": { "type": "number", "description": "Sample rate in samples per second." },
                    "bandwidth": { "type": "number", "description": "Filter bandwidth in Hz." },
                    "gains": {
                        "type": "object",
                        "additionalProperties": { "type": "number" },
                        "description": "Map of gain element name to dB value.",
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
            "description": "Activate or deactivate a hardware device, or one receive stream when stream_index is given.",
            "inputSchema": schema_object(
                json!({
                    "device_id": {
                        "type": "string",
                        "description": "Device ID; omit when exactly one device is present.",
                    },
                    "stream_index": u64_property("RX stream index; omit to target the device."),
                    "active": { "type": "boolean", "description": "Desired active state." },
                }),
                json!(["active"]),
            ),
        },
        {
            "name": "record_for",
            "description": "Record from the active hardware for a wall-clock duration, then stop. Returns the resulting clips, time range, and document generation; optionally saves the document.",
            "inputSchema": schema_object(
                json!({
                    "seconds": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Recording duration in seconds.",
                    },
                    "name": { "type": "string", "description": "Optional clip name." },
                    "output": path_property("Optional .sdr path to save after recording."),
                }),
                json!(["seconds"]),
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
            "description": "Return the document generation, clips, processors, spectrogram targets, and playback state.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_list_clips",
            "description": "List clips with their document generation.",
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
            "description": "Delete clips. Rejects stale generation with a stale_document error.",
            "inputSchema": schema_object(
                json!({
                    "clip_ids": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Clip IDs to delete.",
                    },
                    "generation": u64_property("Generation the client read; omitted means current."),
                }),
                json!(["clip_ids"]),
            ),
        },
        {
            "name": "document_set_clip_name",
            "description": "Rename a clip. Rejects stale generation with a stale_document error.",
            "inputSchema": schema_object(
                json!({
                    "clip_id": u64_property("Document-scoped clip ID."),
                    "name": { "type": "string", "description": "New clip name." },
                    "generation": u64_property("Generation the client read; omitted means current."),
                }),
                json!(["clip_id", "name"]),
            ),
        },
        {
            "name": "document_get_processors",
            "description": "List document processors with the document generation.",
            "inputSchema": schema_object(json!({}), json!([])),
        },
        {
            "name": "document_set_processor",
            "description": "Add a processor (omit processor_id) or update one. Rejects stale generation.",
            "inputSchema": schema_object(
                json!({
                    "processor_id": u64_property("Existing processor ID; omit to add."),
                    "type": { "type": "string", "description": "Processor type when adding (default FM Demodulator)." },
                    "name": { "type": "string", "description": "New processor name." },
                    "enabled": { "type": "boolean", "description": "Whether the processor runs." },
                    "associated_clip": {
                        "type": ["integer", "null"],
                        "description": "Optional clip ID to restrict the processor; null clears it.",
                    },
                    "generation": u64_property("Generation the client read; omitted means current."),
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
                    "target_memory_mb_per_s_per_msps": { "type": "number", "description": "Retained-row target memory in MB/s per MSPS." },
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
            "record_for",
            "document_new",
            "document_open",
            "document_save",
            "document_get_state",
            "document_list_clips",
            "document_get_clip",
            "document_delete_clips",
            "document_set_clip_name",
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
        assert_eq!(state["generation"], 0);

        let new_state = execute_tool(&mut core, "document_new", &json!({})).unwrap();
        assert_eq!(new_state["generation"], 1);

        let stale = execute_tool(
            &mut core,
            "document_delete_clips",
            &json!({ "clip_ids": [0], "generation": 0 }),
        )
        .unwrap_err();
        assert!(matches!(stale, CoreError::StaleDocument { .. }));

        let prefs = execute_tool(
            &mut core,
            "preferences_set",
            &json!({ "target_bin_width_hz": 250.0 }),
        )
        .unwrap();
        assert_eq!(prefs["spectrogram"]["target_bin_width_hz"], 250.0);
    }

    #[test]
    fn associated_clip_is_set_kept_and_cleared_through_mcp() {
        use crate::chunked_deque::ChunkedDeque;
        use crate::document::{Clip, ClipDescriptor};
        use std::sync::Arc;

        let mut core = crate::core::Core::without_gpu(None);
        core.document.document.clips.insert(
            0,
            Arc::new(Clip {
                descriptor: ClipDescriptor {
                    name: "Clip".into(),
                    frequency: 0.0,
                    sample_rate: 128.0,
                    reference_time: 0.0,
                    chunk_size: 128,
                    fft_size: 128,
                    averaging_count: 2,
                },
                chunks: ChunkedDeque::new(),
            }),
        );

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
        assert_eq!(stream["gains"]["LNA"]["value"], 24.0);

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

        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let (handle_sender, handle_receiver) = std::sync::mpsc::channel();
        let join = std::thread::spawn(move || {
            let mut core =
                crate::core::Core::without_gpu(Some(Box::new(SyntheticSource::realtime())));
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
        let response = handle_request(
            &handle,
            "tools/call",
            &json!({
                "name": "record_for",
                "arguments": {
                    "seconds": 0.5,
                    "name": "Mcp Capture",
                    "output": path.to_string_lossy(),
                },
            }),
        )
        .unwrap();

        stop.store(true, Ordering::SeqCst);
        join.join().unwrap();

        assert_eq!(response["isError"], false);
        let content = &response["structuredContent"];
        let clips = content["clips"].as_array().unwrap();
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0]["name"], "Mcp Capture");
        let duration = content["duration_seconds"].as_f64().unwrap();
        assert!(
            (duration - 0.5).abs() < 0.1,
            "recorded {duration} s for a 0.5 s request"
        );
        assert_eq!(content["saved"], path.display().to_string());

        let loaded = crate::document::ActiveDocument::load_from_file(&path).unwrap();
        assert_eq!(loaded.document.clips.len(), 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn record_for_requires_a_positive_seconds_argument() {
        let (sender, _receiver) = std::sync::mpsc::channel();
        let handle = CoreHandle::new(sender);
        let result = handle_request(
            &handle,
            "tools/call",
            &json!({ "name": "record_for", "arguments": {} }),
        );
        assert!(matches!(result, Err(RpcError { code: -32602, .. })));
    }

    #[test]
    fn document_tools_stop_an_active_recording_before_replacing() {
        use crate::core::{PlaybackAction, PlaybackState};
        use crate::document::ActiveDocument;
        use crate::hardware::SyntheticSource;

        let mut core = crate::core::Core::without_gpu(Some(Box::new(SyntheticSource::new(256))));

        let recording_id = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::Record(recording_id),
        });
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
        ActiveDocument::new().save_to_file(&path).unwrap();

        let recording_id = core.start_recording();
        core.playback_state = Some(PlaybackState {
            r#loop: false,
            action: PlaybackAction::PlayAndRecord(recording_id),
        });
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
}
