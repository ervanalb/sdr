//! End-to-end tests for the `sdr-cli` command-stream binary.
//!
//! Each invocation is self-contained: it runs commands in argument order and
//! exits. The synthetic source needs no radio hardware, and the tests that
//! only inspect hardware/document state do not require a GPU adapter.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn unique_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sdr-cli-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_cli(args: &[String], config_dir: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sdr-cli"))
        .args(args)
        .env("XDG_CONFIG_HOME", config_dir)
        .output()
        .expect("spawn sdr-cli")
}

fn json_lines(output: &Output) -> Vec<Value> {
    String::from_utf8(output.stdout.clone())
        .expect("stdout is UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("each command prints one JSON line"))
        .collect()
}

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

fn gpu_available(config_dir: &PathBuf) -> bool {
    let output = run_cli(&args(&["--source", "synthetic", "app-status"]), config_dir);
    let Ok(lines) = String::from_utf8(output.stdout.clone()) else {
        return false;
    };
    lines
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .any(|value| value["analysis"]["status"] == "running")
}

#[test]
fn commands_execute_in_argument_order() {
    let config_dir = unique_dir("order");
    let output = run_cli(
        &args(&[
            "--source",
            "synthetic",
            "hardware-list",
            "hardware-configure",
            "--frequency",
            "110000000",
            "--sample-rate",
            "20000000",
            "--dc-block",
            "true",
            "--active",
            "true",
            "--stream-index",
            "0",
            "hardware-list",
        ]),
        &config_dir,
    );
    assert!(
        output.status.success(),
        "sdr-cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines = json_lines(&output);
    assert_eq!(lines.len(), 3);

    let first = &lines[0]["devices"][0]["rx_streams"][0];
    assert_eq!(first["frequency"], 100_000_000.0);
    assert_eq!(first["dc_block"], false);
    let configured = &lines[1]["devices"][0]["rx_streams"][0];
    assert_eq!(configured["frequency"], 110_000_000.0);
    assert_eq!(configured["sample_rate"], 20_000_000.0);
    assert_eq!(configured["dc_block"], true);
    assert_eq!(configured["active"], true);
    let last = &lines[2]["devices"][0]["rx_streams"][0];
    assert_eq!(last["frequency"], 110_000_000.0);
    assert_eq!(last["sample_rate"], 20_000_000.0);
    assert_eq!(last["dc_block"], true);
    assert_eq!(last["active"], true);

    let _ = std::fs::remove_dir_all(&config_dir);
}

#[test]
fn hardware_commands_address_transmit_streams_by_direction() {
    let config_dir = unique_dir("tx");
    let output = run_cli(
        &args(&[
            "--source",
            "synthetic",
            "hardware-list",
            "hardware-configure",
            "--direction",
            "tx",
            "--stream-index",
            "0",
            "--frequency",
            "104900000",
            "--active",
            "true",
            "hardware-list",
        ]),
        &config_dir,
    );
    assert!(
        output.status.success(),
        "sdr-cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines = json_lines(&output);
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["devices"][0]["tx_streams"][0]["active"], false);
    assert_eq!(
        lines[1]["devices"][0]["tx_streams"][0]["frequency"],
        104_900_000.0
    );
    let last = &lines[2]["devices"][0]["tx_streams"][0];
    assert_eq!(last["frequency"], 104_900_000.0);
    assert_eq!(last["active"], true);
    assert_eq!(lines[2]["devices"][0]["rx_streams"][0]["active"], true);

    let _ = std::fs::remove_dir_all(&config_dir);
}

#[test]
fn records_saves_and_lists_clips_in_order() {
    let config_dir = unique_dir("record");
    if !gpu_available(&config_dir) {
        eprintln!("no GPU adapter, skipping sdr-cli record test");
        let _ = std::fs::remove_dir_all(&config_dir);
        return;
    }
    let document_path = config_dir.join("capture.sdr");
    let output = run_cli(
        &args(&[
            "--source",
            "synthetic",
            "record-for",
            "--seconds",
            "0.1",
            "--name",
            "Capture",
            "--output",
            document_path.to_str().unwrap(),
            "document-list-clips",
        ]),
        &config_dir,
    );
    assert!(
        output.status.success(),
        "sdr-cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines = json_lines(&output);
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["clips"].as_array().unwrap().len(), 1);
    assert_eq!(lines[0]["clips"][0]["name"], "Capture");
    assert_eq!(lines[0]["saved"], document_path.display().to_string());
    assert_eq!(lines[1]["clips"].as_array().unwrap().len(), 1);
    assert!(document_path.is_file());

    let _ = std::fs::remove_dir_all(&config_dir);
}

#[test]
fn startup_options_are_not_position_independent() {
    let config_dir = unique_dir("order-error");
    let output = run_cli(
        &args(&["hardware-list", "--source", "synthetic"]),
        &config_dir,
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unknown option --source"),
        "unexpected error: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&config_dir);
}
