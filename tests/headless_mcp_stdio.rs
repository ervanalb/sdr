//! End-to-end MCP stdio tests for `sdr-headless`.
//!
//! Each test spawns the real binary with `--mcp stdio --source synthetic` and
//! drives it over newline-delimited JSON-RPC. No radio hardware is needed; the
//! PNG render and processor wait steps skip their success assertions when the
//! host has no GPU adapter, but the server must still answer with a structured
//! `unavailable` error rather than hanging.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/testing/fixtures/v1_one_cs8_clip.sdr"
);

/// The full advertised surface. Keep this in sync with `src/mcp.rs::tools` and
/// the checked-in `docs/mcp.md`.
const TOOLS: &[&str] = &[
    "app_status",
    "app_shutdown",
    "ping",
    "hardware_enumerate",
    "hardware_list",
    "hardware_get_state",
    "hardware_configure",
    "hardware_set_active",
    "viewport_get",
    "viewport_set",
    "record_for",
    "play_for",
    "processor_wait_until_idle",
    "job_status",
    "job_cancel",
    "spectrogram_render_png",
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
    "document_get_processors",
    "document_set_processor",
    "preferences_get",
    "preferences_set",
];

const SHORT: Duration = Duration::from_secs(10);
const LONG: Duration = Duration::from_secs(60);

fn unique_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sdr-mcp-stdio-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct Headless {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<Value>,
    config_dir: PathBuf,
}

impl Headless {
    fn spawn() -> Headless {
        // Isolate preferences so interacting with the server does not touch
        // the developer's real configuration.
        let config_dir = unique_dir("config");
        let mut child = Command::new(env!("CARGO_BIN_EXE_sdr-headless"))
            .args(["--mcp", "stdio", "--source", "synthetic"])
            .env("XDG_CONFIG_HOME", &config_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sdr-headless");
        let stdin = child.stdin.take().expect("child stdin");
        let stdout = child.stdout.take().expect("child stdout");
        let (sender, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if let Ok(value) = serde_json::from_str::<Value>(&line) {
                    if sender.send(value).is_err() {
                        break;
                    }
                }
            }
        });
        Headless {
            child,
            stdin,
            lines,
            config_dir,
        }
    }

    fn initialize(&mut self) {
        let response = self.request("initialize", json!({}), SHORT);
        assert!(
            response["result"]["capabilities"]["tools"].is_object(),
            "initialize response: {response}"
        );
        assert_eq!(response["result"]["serverInfo"]["name"], "sdr");
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Value {
        let id = self.next_id();
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        writeln!(self.stdin, "{request}").expect("write request");
        self.stdin.flush().expect("flush request");
        self.await_id(json!(id), timeout)
    }

    /// Return the tool result object (the JSON-RPC `result`), including
    /// `isError` and `structuredContent`.
    fn call(&mut self, name: &str, arguments: Value, timeout: Duration) -> Value {
        self.request(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
            timeout,
        )["result"]
            .clone()
    }

    fn next_id(&mut self) -> u64 {
        // IDs only need to be unique within the session; the reader filters
        // out notifications and earlier responses.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn await_id(&mut self, id: Value, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let exited = self.child.try_wait().unwrap();
                panic!("timed out waiting for response id {id}; child exited: {exited:?}");
            }
            match self.lines.recv_timeout(remaining) {
                Ok(value) if value["id"] == id => return value,
                Ok(_) => continue, // progress notification or unrelated reply
                Err(error) => {
                    let exited = self.child.try_wait().unwrap();
                    panic!("no response id {id} ({error}); child exited: {exited:?}");
                }
            }
        }
    }

    fn shutdown(mut self) {
        let response = self.call("app_shutdown", json!({}), SHORT);
        assert_eq!(response["isError"], false, "shutdown response: {response}");
        let deadline = Instant::now() + SHORT;
        loop {
            match self.child.try_wait().unwrap() {
                Some(status) => {
                    assert!(status.success(), "headless exited with {status}");
                    break;
                }
                None if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                None => {
                    self.child.kill().ok();
                    panic!("headless did not exit after app_shutdown");
                }
            }
        }
    }
}

impl Drop for Headless {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        let _ = std::fs::remove_dir_all(&self.config_dir);
    }
}

fn png_signature(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10])
}

#[test]
fn stdio_lists_the_documented_tools_and_serves_idle_status() {
    let mut headless = Headless::spawn();
    headless.initialize();

    let listing = headless.request("tools/list", json!({}), SHORT);
    let names: Vec<&str> = listing["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .map(|tool| tool["name"].as_str().expect("tool name"))
        .collect();
    for required in TOOLS {
        assert!(names.contains(required), "missing tool {required}");
    }
    assert_eq!(
        names.len(),
        TOOLS.len(),
        "unexpected extra tools: {names:?}"
    );

    let status = headless.call("app_status", json!({}), SHORT);
    let status = &status["structuredContent"];
    assert_eq!(status["mode"], "headless");
    assert_eq!(status["document"]["clip_count"], 0);
    assert_eq!(status["playback"]["state"], "stopped");
    // Initial headless idling has no spectrogram work to report; the analysis
    // state is either running (GPU) or unavailable (no adapter).
    let analysis = status["analysis"]["status"].as_str().unwrap_or_default();
    assert!(
        matches!(analysis, "running" | "unavailable" | "failed"),
        "unexpected analysis status {analysis:?}"
    );

    headless.shutdown();
}

#[test]
fn stdio_opens_fixture_renders_records_and_waits_for_processors() {
    let dir = unique_dir("session");
    let png_path = dir.join("fixture.png");
    let saved_path = dir.join("capture.sdr");

    let mut headless = Headless::spawn();
    headless.initialize();

    let status = headless.call("app_status", json!({}), SHORT);
    let status = &status["structuredContent"];
    let gpu = status["analysis"]["status"] == "running";
    if !gpu {
        eprintln!(
            "no GPU adapter: render/wait assertions will expect structured \
             unavailable errors ({})",
            status["analysis"]["error"]
        );
    }

    // Open the v1 fixture document (one 16-sample CS8 clip, id 0).
    let opened = headless.call("document_open", json!({ "path": FIXTURE }), SHORT);
    assert_eq!(opened["isError"], false, "open response: {opened}");
    let state = &opened["structuredContent"];
    let clip = state["clips"]
        .as_array()
        .expect("clips")
        .iter()
        .find(|clip| clip["clip_id"] == 0)
        .expect("fixture clip 0");
    assert_eq!(clip["name"], "Clip 1");
    assert_eq!(clip["sample_rate"], 2_400_000.0);
    assert_eq!(clip["fft_size"], 8192);
    assert_eq!(clip["averaging_count"], 3);
    assert_eq!(clip["chunk_count"], 1);

    // Render the fixture clip. This is the 0081/0017 offscreen path: no window
    // and no eframe, only the headless wgpu device.
    let rendered = headless.call(
        "spectrogram_render_png",
        json!({
            "clip_id": 0,
            "output": png_path,
            "width": 320,
            "height": 240,
        }),
        LONG,
    );
    if gpu {
        assert_eq!(rendered["isError"], false, "render response: {rendered}");
        let metadata = &rendered["structuredContent"];
        assert_eq!(metadata["clip_id"], 0);
        assert_eq!(metadata["width"], 320);
        assert_eq!(metadata["height"], 240);
        assert_eq!(metadata["sample_rate"], 2_400_000.0);
        assert!(
            png_signature(&png_path),
            "render did not write a PNG at {}",
            png_path.display()
        );
    } else {
        assert_eq!(rendered["isError"], true);
        assert_eq!(
            rendered["structuredContent"]["error"]["code"], "unavailable",
            "render without a GPU must fail structurally: {rendered}"
        );
    }

    // Add a processor and wait for its analysis cursors to reach the target.
    let added = headless.call(
        "document_set_processor",
        json!({ "name": "Stdio FM", "associated_clip": 0 }),
        SHORT,
    );
    assert_eq!(added["isError"], false, "add processor: {added}");
    let processor_id = added["structuredContent"]["processor_id"]
        .as_u64()
        .expect("processor id");
    let current = added["structuredContent"]["generation"]
        .as_u64()
        .expect("generation after add");

    let waited = headless.call(
        "processor_wait_until_idle",
        json!({
            "processor_id": processor_id,
            "target_revision": current,
            "timeout_s": 15,
        }),
        LONG,
    );
    let job = &waited["structuredContent"]["job"];
    if gpu {
        assert_eq!(job["state"], "completed", "wait job: {job}");
        assert_eq!(job["result"]["idle"], true, "wait result: {job}");
        assert_eq!(job["result"]["target_revision"], current);
    } else {
        assert_eq!(job["state"], "failed", "wait job: {job}");
        assert_eq!(job["error"]["code"], "unavailable", "wait job: {job}");
    }

    // Record a short synthetic capture and save the document. `record_for` is
    // a long job through the stdio server, so the result is nested under
    // `structuredContent.job`.
    let recorded = headless.call(
        "record_for",
        json!({
            "seconds": 0.25,
            "name": "Stdio Capture",
            "output": saved_path,
        }),
        LONG,
    );
    let job = &recorded["structuredContent"]["job"];
    assert_eq!(job["state"], "completed", "record job: {job}");
    let clips = job["result"]["clips"].as_array().expect("recorded clips");
    assert!(!clips.is_empty(), "record job returned no clips: {job}");
    assert!(
        saved_path.is_file(),
        "record did not save {}",
        saved_path.display()
    );
    assert_eq!(job["result"]["saved"], saved_path.display().to_string());

    let after = headless.call("document_get_state", json!({}), SHORT);
    assert_eq!(after["isError"], false);
    assert_eq!(
        after["structuredContent"]["clips"]
            .as_array()
            .unwrap()
            .len(),
        2,
        "fixture clip plus the recorded clip"
    );

    headless.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}
