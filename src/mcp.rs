//! Minimal MCP server over newline-delimited JSON-RPC 2.0 on stdio.
//!
//! The server intentionally has no async runtime and no MCP SDK dependency:
//! stdio lines map directly to request/response values. It runs on its own
//! thread and talks to the single-owner core through a [`CoreHandle`].

use crate::core::{CoreCommand, CoreError, CoreHandle};
use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PROTOCOL_VERSION: &str = "2024-11-05";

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
    let mut output = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                log::warn!("MCP stdio read error: {error}");
                break;
            }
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

        let id = request.get("id").cloned();
        let Some(id) = id else {
            // Notification (e.g. notifications/initialized): no response.
            continue;
        };
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let params = request.get("params").cloned().unwrap_or(Value::Null);

        let terminating = is_shutdown_request(&method, &params);
        let response = match handle_request(&handle, &method, &params) {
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

fn command_for_tool(name: &str, arguments: &Value) -> Result<CoreCommand, CoreError> {
    let command = match name {
        "app_status" => CoreCommand::AppStatus,
        "app_shutdown" => CoreCommand::AppShutdown,
        "hardware_enumerate" => CoreCommand::HardwareEnumerate,
        "hardware_list" | "hardware_get_state" => CoreCommand::HardwareGetState,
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
        other => {
            return Err(CoreError::invalid(format!("unknown tool {other:?}")));
        }
    };
    Ok(command)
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
