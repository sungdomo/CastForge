//! End-to-end integration tests for `castforge serve` and the KServe v2 HTTP/1.1 server
//! (`--features serving`).

#![cfg(all(feature = "cli", feature = "serving"))]

use castforge::codegen::sidecar_path_for_lib;
use castforge::ffi::CastForgeSession;
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

const ADD_MLIR: &str = r#"
module {
  func.func @add_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "castforge_serve_test_{prefix}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct DirCleanup(PathBuf);
impl Drop for DirCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Option<Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn compile_add_artifact(dir: &Path) -> PathBuf {
    let mlir_path = dir.join("add.mlir");
    let so_path = dir.join("libadd_vec.so");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let out = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("run castforge codegen -t lib");
    assert!(
        out.status.success(),
        "codegen -t lib failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(so_path.is_file(), "expected compiled .so at {so_path:?}");
    assert!(
        sidecar_path_for_lib(&so_path).is_file(),
        "expected sidecar .castforge.json"
    );
    so_path
}

fn parse_bound_addr(line: &str) -> SocketAddr {
    let marker = "http://";
    let start = line
        .find(marker)
        .unwrap_or_else(|| panic!("expected `{marker}` in startup line: {line}"));
    let rest = &line[start + marker.len()..];
    let addr_str = rest
        .split_whitespace()
        .next()
        .expect("host:port token after http://");
    addr_str
        .parse()
        .unwrap_or_else(|e| panic!("invalid SocketAddr `{addr_str}`: {e}"))
}

fn send_http(addr: SocketAddr, raw_request: &[u8]) -> (u16, Value) {
    let mut stream = TcpStream::connect(addr).expect("connect to castforge serve");
    stream.write_all(raw_request).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read HTTP response");
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let head = std::str::from_utf8(&buf[..sep]).expect("UTF-8 HTTP response headers");
    let status: u16 = head
        .lines()
        .next()
        .expect("HTTP status line")
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse HTTP status code");
    let body: Value = serde_json::from_slice(&buf[sep + 4..]).expect("JSON HTTP response body");
    (status, body)
}

fn post_infer(addr: SocketAddr, model: &str, payload: &str) -> (u16, Value) {
    let req = format!(
        "POST /v2/models/{model}/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    send_http(addr, req.as_bytes())
}

#[test]
fn test_castforge_serve_e2e_concurrent_errors_and_sigterm() {
    let dir = fresh_temp_dir("e2e");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);

    let direct_session = Arc::new(
        CastForgeSession::from_precompiled_lib(&so_path, None).expect("load direct session"),
    );

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "4",
            "--max-body-bytes",
            "1024",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve");

    let stdout = child.stdout.take().expect("capture child stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read server startup line");
    let addr = parse_bound_addr(&startup_line);

    let mut guard = ChildGuard(Some(child));

    // 1. Health endpoints
    let (st, body) = send_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(body["status"], "ok");

    let (st, body) = send_http(
        addr,
        b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(body["live"], true);

    let (st, body) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(body["ready"], true);

    let (st, body) = send_http(
        addr,
        b"GET /v2/models/add_vec/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(body["ready"], true);

    // 2. Model metadata endpoint
    let (st, meta) = send_http(
        addr,
        b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(meta["name"], direct_session.function_name());
    assert_eq!(meta["platform"], "castforge");
    let input_specs = direct_session.input_specs_summary();
    assert_eq!(
        meta["inputs"].as_array().map(Vec::len),
        Some(input_specs.len())
    );
    assert_eq!(meta["inputs"][0]["name"], input_specs[0].0);
    assert_eq!(meta["inputs"][0]["datatype"], "FP32");
    assert_eq!(meta["inputs"][0]["shape"], json!([4]));
    assert_eq!(meta["outputs"][0]["datatype"], "FP32");
    assert_eq!(meta["outputs"][0]["shape"], json!([4]));

    // 3. Concurrent inference matches direct CastForgeSession::run_f32
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let sess = Arc::clone(&direct_session);
        let in0_name = input_specs[0].0.clone();
        let in1_name = input_specs[1].0.clone();
        handles.push(thread::spawn(move || {
            for iter in 0..4usize {
                let base = (tid * 10 + iter) as f32;
                let a = vec![base + 1.0, base + 2.0, base + 3.0, base + 4.0];
                let b = vec![0.5, 1.5, 2.5, 3.5];
                let expected = sess
                    .run_f32(&[a.clone(), b.clone()])
                    .expect("direct run_f32");

                let payload = serde_json::to_string(&json!({
                    "id": format!("req-{tid}-{iter}"),
                    "inputs": [
                        {"name": in0_name, "shape": [4], "datatype": "FP32", "data": a},
                        {"name": in1_name, "shape": [4], "datatype": "FP32", "data": b}
                    ]
                }))
                .expect("serialize infer request");

                let (status, resp) = post_infer(addr, "add_vec", &payload);
                assert_eq!(status, 200, "unexpected error response: {resp}");
                assert_eq!(resp["model_name"], "add_vec");
                assert_eq!(resp["id"], format!("req-{tid}-{iter}"));
                let got: Vec<f32> = resp["outputs"][0]["data"]
                    .as_array()
                    .expect("output data array")
                    .iter()
                    .map(|v| v.as_f64().expect("float") as f32)
                    .collect();
                assert_eq!(got, expected);
            }
        }));
    }
    for h in handles {
        h.join().expect("concurrent worker thread");
    }

    // 4. Error handling: invalid JSON (400), wrong shape/len (400), unknown model (404),
    //    oversized payload (413)
    let (st, err) = post_infer(addr, "add_vec", "{not-valid-json");
    assert_eq!(st, 400);
    assert!(err["error"].as_str().is_some());

    let bad_shape = serde_json::to_string(&json!({
        "inputs": [
            {
                "name": input_specs[0].0,
                "shape": [2],
                "datatype": "FP32",
                "data": [1.0, 2.0]
            },
            {
                "name": input_specs[1].0,
                "shape": [4],
                "datatype": "FP32",
                "data": [1.0, 2.0, 3.0, 4.0]
            }
        ]
    }))
    .expect("serialize bad shape");
    let (st, err) = post_infer(addr, "add_vec", &bad_shape);
    assert_eq!(st, 400);
    assert!(err["error"].as_str().is_some());

    let (st, err) = post_infer(addr, "does_not_exist", &bad_shape);
    assert_eq!(st, 404);
    assert!(err["error"].as_str().is_some());

    let oversized = " ".repeat(2048);
    let (st, err) = post_infer(addr, "add_vec", &oversized);
    assert_eq!(st, 413);
    assert!(err["error"].as_str().is_some());

    // Server remains healthy after error responses
    let (st, body) = send_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(body["status"], "ok");

    // 5. Clean SIGTERM shutdown (Unix)
    #[cfg(unix)]
    {
        let mut child = guard.0.take().expect("child process");
        let pid = child.id().to_string();
        let kill_status = Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .expect("send SIGTERM");
        assert!(kill_status.success(), "kill -TERM failed");
        let exit_status = child.wait().expect("wait for graceful exit");
        assert!(
            exit_status.success(),
            "expected clean exit code 0 after SIGTERM, got {exit_status:?}"
        );
    }
}

#[test]
fn test_castforge_serve_rejects_tampered_so_and_supports_explicit_metadata() {
    let dir = fresh_temp_dir("integrity_and_meta");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);
    let orig_sidecar = sidecar_path_for_lib(&so_path);

    // Move sidecar to custom path and verify `--metadata` works (we just check startup & SIGTERM)
    let custom_meta = dir.join("custom_meta.json");
    fs::rename(&orig_sidecar, &custom_meta).expect("move sidecar");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 so"),
            "--metadata",
            custom_meta.to_str().expect("utf8 meta"),
            "--port",
            "0",
            "--workers",
            "1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve with custom metadata");
    let stdout = child.stdout.take().expect("stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read startup line");
    let addr = parse_bound_addr(&line);
    let (st, _) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    #[cfg(unix)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("kill").args(["-TERM", &pid]).status();
        let status = child.wait().expect("wait");
        assert!(status.success());
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
        let _ = child.wait();
    }

    // Tamper with `.so` bytes and verify startup fails with SHA-256 integrity mismatch
    let mut bytes = fs::read(&so_path).expect("read so");
    bytes.push(0xAA);
    fs::write(&so_path, &bytes).expect("write tampered so");

    let out = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 so"),
            "--metadata",
            custom_meta.to_str().expect("utf8 meta"),
            "--port",
            "0",
        ])
        .output()
        .expect("run serve on tampered so");
    assert!(
        !out.status.success(),
        "tampered .so must be rejected before starting server"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("integrity mismatch"),
        "expected integrity mismatch diagnostic, got: {stderr}"
    );
}

#[test]
fn test_castforge_serve_multi_output_and_typed_models() {
    let dir = fresh_temp_dir("multi_typed");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Multi-output i32 model
    let i32_mlir = dir.join("multi_i32.mlir");
    let i32_so = dir.join("libmulti_i32.so");
    fs::write(
        &i32_mlir,
        r#"
module {
  func.func @i32_add_sub(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %s = stablehlo.add %a, %b : tensor<4xi32>
    %d = stablehlo.subtract %a, %b : tensor<4xi32>
    func.return %s, %d : tensor<4xi32>, tensor<4xi32>
  }
}
"#,
    )
    .expect("write multi_i32 mlir");
    let cg = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&i32_so)
        .arg(&i32_mlir)
        .output()
        .expect("codegen multi_i32");
    assert!(
        cg.status.success(),
        "{}",
        String::from_utf8_lossy(&cg.stderr)
    );

    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model",
            i32_so.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve multi_i32");
    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup = String::new();
    reader.read_line(&mut startup).expect("read startup line");
    let addr = parse_bound_addr(&startup);
    let guard = ChildGuard(Some(child));

    let (st, meta) = send_http(
        addr,
        b"GET /v2/models/i32_add_sub HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(meta["inputs"][0]["datatype"], "INT32");
    assert_eq!(meta["inputs"][1]["datatype"], "INT32");
    assert_eq!(meta["outputs"].as_array().map(Vec::len), Some(2));
    assert_eq!(meta["outputs"][0]["datatype"], "INT32");
    assert_eq!(meta["outputs"][1]["datatype"], "INT32");

    let in0 = meta["inputs"][0]["name"].as_str().expect("in0").to_string();
    let in1 = meta["inputs"][1]["name"].as_str().expect("in1").to_string();
    let out1 = meta["outputs"][1]["name"]
        .as_str()
        .expect("out1")
        .to_string();

    let payload = serde_json::to_string(&json!({
        "id": "i32-all",
        "inputs": [
            {"name": in0, "shape": [4], "datatype": "INT32", "data": [10, 20, 30, 40]},
            {"name": in1, "shape": [4], "datatype": "INT32", "data": [1, 2, 3, 4]}
        ]
    }))
    .expect("serialize i32 infer");
    let (st, resp) = post_infer(addr, "i32_add_sub", &payload);
    assert_eq!(st, 200, "unexpected i32 infer response: {resp}");
    assert_eq!(resp["outputs"].as_array().map(Vec::len), Some(2));
    assert_eq!(resp["outputs"][0]["datatype"], "INT32");
    assert_eq!(resp["outputs"][0]["data"], json!([11, 22, 33, 44]));
    assert_eq!(resp["outputs"][1]["datatype"], "INT32");
    assert_eq!(resp["outputs"][1]["data"], json!([9, 18, 27, 36]));

    // Request only the second output
    let filtered = serde_json::to_string(&json!({
        "inputs": [
            {"name": in0, "shape": [4], "datatype": "INT32", "data": [10, 20, 30, 40]},
            {"name": in1, "shape": [4], "datatype": "INT32", "data": [1, 2, 3, 4]}
        ],
        "outputs": [{"name": out1}]
    }))
    .expect("serialize filtered");
    let (st, resp) = post_infer(addr, "i32_add_sub", &filtered);
    assert_eq!(st, 200);
    assert_eq!(resp["outputs"].as_array().map(Vec::len), Some(1));
    assert_eq!(resp["outputs"][0]["name"], out1);
    assert_eq!(resp["outputs"][0]["data"], json!([9, 18, 27, 36]));

    drop(guard);

    // 2. f64 model
    let f64_mlir = dir.join("add_f64.mlir");
    let f64_so = dir.join("libadd_f64.so");
    fs::write(
        &f64_mlir,
        r#"
module {
  func.func @add_f64(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {
    %c = stablehlo.add %a, %b : tensor<2xf64>
    func.return %c : tensor<2xf64>
  }
}
"#,
    )
    .expect("write f64 mlir");
    let cg_f64 = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&f64_so)
        .arg(&f64_mlir)
        .output()
        .expect("codegen f64");
    assert!(
        cg_f64.status.success(),
        "{}",
        String::from_utf8_lossy(&cg_f64.stderr)
    );

    let mut child_f64 = Command::new(bin)
        .args([
            "serve",
            "--model",
            f64_so.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve f64");
    let stdout_f64 = child_f64.stdout.take().expect("capture stdout");
    let mut reader_f64 = BufReader::new(stdout_f64);
    let mut startup_f64 = String::new();
    reader_f64
        .read_line(&mut startup_f64)
        .expect("read startup line");
    let addr_f64 = parse_bound_addr(&startup_f64);
    let _guard_f64 = ChildGuard(Some(child_f64));

    let (st, meta_f64) = send_http(
        addr_f64,
        b"GET /v2/models/add_f64 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(meta_f64["inputs"][0]["datatype"], "FP64");
    assert_eq!(meta_f64["outputs"][0]["datatype"], "FP64");

    let f64_in0 = meta_f64["inputs"][0]["name"]
        .as_str()
        .expect("f64 in0")
        .to_string();
    let f64_in1 = meta_f64["inputs"][1]["name"]
        .as_str()
        .expect("f64 in1")
        .to_string();
    let f64_payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": f64_in0, "shape": [2], "datatype": "FP64", "data": [1.25, -2.5]},
            {"name": f64_in1, "shape": [2], "datatype": "FP64", "data": [0.5, 3.5]}
        ]
    }))
    .expect("serialize f64 infer");
    let (st, resp_f64) = post_infer(addr_f64, "add_f64", &f64_payload);
    assert_eq!(st, 200, "unexpected f64 infer response: {resp_f64}");
    assert_eq!(resp_f64["outputs"][0]["datatype"], "FP64");
    assert_eq!(resp_f64["outputs"][0]["data"], json!([1.75, 1.0]));
}

fn send_http_raw(addr: SocketAddr, raw_request: &[u8]) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).expect("connect to castforge serve");
    stream.write_all(raw_request).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read HTTP response");
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let head = std::str::from_utf8(&buf[..sep]).expect("UTF-8 HTTP response headers");
    let status: u16 = head
        .lines()
        .next()
        .expect("HTTP status line")
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse HTTP status code");
    (status, head.to_string(), buf[sep + 4..].to_vec())
}

fn response_header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

#[test]
fn test_castforge_serve_binary_data_extension_e2e() {
    let dir = fresh_temp_dir("binary_ext");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve");

    let stdout = child.stdout.take().expect("capture child stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read server startup line");
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // 1. GET /v2 advertises `"binary_data"`, `"model_configuration"`, and `"statistics"` extensions
    let (st, v2_meta) = send_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(
        v2_meta["extensions"],
        json!(["binary_data", "model_configuration", "statistics"])
    );

    // Fetch model metadata to get exact input/output tensor names
    let (st, model_meta) = send_http(
        addr,
        b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let in0 = model_meta["inputs"][0]["name"]
        .as_str()
        .expect("in0")
        .to_string();
    let in1 = model_meta["inputs"][1]["name"]
        .as_str()
        .expect("in1")
        .to_string();

    // 2. All-binary FP32 request + binary output (tritonclient.http framing)
    let a_vals = [1.25f32, -2.5, 3.75, 4.0];
    let b_vals = [0.75f32, 2.5, -1.75, 6.0];
    let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let json_hdr = serde_json::to_vec(&json!({
        "id": "triton-bin-1",
        "parameters": {"binary_data_output": true},
        "inputs": [
            {
                "name": in0,
                "shape": [4],
                "datatype": "FP32",
                "parameters": {"binary_data_size": 16}
            },
            {
                "name": in1,
                "shape": [4],
                "datatype": "FP32",
                "parameters": {"binary_data_size": 16}
            }
        ]
    }))
    .expect("serialize header");
    let mut raw_req = format!(
        "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/octet-stream\r\n\
         Inference-Header-Content-Length: {}\r\n\
         Content-Length: {}\r\n\r\n",
        json_hdr.len(),
        json_hdr.len() + a_bytes.len() + b_bytes.len()
    )
    .into_bytes();
    raw_req.extend_from_slice(&json_hdr);
    raw_req.extend_from_slice(&a_bytes);
    raw_req.extend_from_slice(&b_bytes);

    let (st, head, raw_body) = send_http_raw(addr, &raw_req);
    assert_eq!(st, 200);
    assert_eq!(
        response_header(&head, "Content-Type"),
        Some("application/octet-stream")
    );
    let resp_hdr_len: usize = response_header(&head, "Inference-Header-Content-Length")
        .expect("Inference-Header-Content-Length header")
        .parse()
        .expect("parse header len");
    let resp_content_len: usize = response_header(&head, "Content-Length")
        .expect("Content-Length header")
        .parse()
        .expect("parse content len");
    assert_eq!(resp_content_len, raw_body.len());
    assert_eq!(raw_body.len(), resp_hdr_len + 16);

    let resp_json: Value =
        serde_json::from_slice(&raw_body[..resp_hdr_len]).expect("parse response json header");
    assert_eq!(resp_json["id"], "triton-bin-1");
    assert!(resp_json["outputs"][0].get("data").is_none());
    assert_eq!(
        resp_json["outputs"][0]["parameters"]["binary_data_size"],
        16
    );
    let got: Vec<f32> = raw_body[resp_hdr_len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![2.0, 0.0, 2.0, 10.0]);

    // 3. Mixed JSON + binary inputs with JSON output
    let mixed_hdr = serde_json::to_vec(&json!({
        "inputs": [
            {"name": in0, "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
            {
                "name": in1,
                "shape": [4],
                "datatype": "FP32",
                "parameters": {"binary_data_size": 16}
            }
        ]
    }))
    .expect("serialize mixed header");
    let mut mixed_req = format!(
        "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Inference-Header-Content-Length: {}\r\n\
         Content-Length: {}\r\n\r\n",
        mixed_hdr.len(),
        mixed_hdr.len() + b_bytes.len()
    )
    .into_bytes();
    mixed_req.extend_from_slice(&mixed_hdr);
    mixed_req.extend_from_slice(&b_bytes);
    let (st, head, raw_body) = send_http_raw(addr, &mixed_req);
    assert_eq!(st, 200);
    assert_eq!(
        response_header(&head, "Content-Type"),
        Some("application/json")
    );
    assert!(response_header(&head, "Inference-Header-Content-Length").is_none());
    let resp_json: Value = serde_json::from_slice(&raw_body).expect("json response");
    assert_eq!(
        resp_json["outputs"][0]["data"],
        json!([1.75, 4.5, 1.25, 10.0])
    );

    // 4. Invalid binary framing (missing Inference-Header-Content-Length) -> 400
    let missing_hdr_req = format!(
        "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Length: {}\r\n\r\n",
        json_hdr.len()
    );
    let mut missing_hdr_bytes = missing_hdr_req.into_bytes();
    missing_hdr_bytes.extend_from_slice(&json_hdr);
    let (st, err) = send_http(addr, &missing_hdr_bytes);
    assert_eq!(st, 400);
    assert!(err["error"].as_str().is_some());
}

fn send_http_with_headers(addr: SocketAddr, raw_request: &[u8]) -> (u16, String, Value) {
    let mut stream = TcpStream::connect(addr).expect("connect to castforge serve");
    stream.write_all(raw_request).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read HTTP response");
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let head = std::str::from_utf8(&buf[..sep]).expect("UTF-8 HTTP response headers");
    let status: u16 = head
        .lines()
        .next()
        .expect("HTTP status line")
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse HTTP status code");
    let body: Value = serde_json::from_slice(&buf[sep + 4..]).expect("JSON HTTP response body");
    (status, head.to_string(), body)
}

#[test]
fn test_castforge_serve_api_key_auth_env_cli_and_file() {
    let dir = fresh_temp_dir("api_key_auth");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);
    let bin = env!("CARGO_BIN_EXE_castforge");

    let sentinel_key = "castforge-verify-sentinel-key";
    let mut child = Command::new(bin)
        .env("CASTFORGE_API_KEY", sentinel_key)
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve with CASTFORGE_API_KEY");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    assert!(
        startup_line.contains("auth: enabled"),
        "expected auth: enabled in startup line: {startup_line}"
    );
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // Health probes remain reachable without authentication
    for probe in ["/health", "/v2/health/live", "/v2/health/ready"] {
        let req = format!("GET {probe} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (st, _) = send_http(addr, req.as_bytes());
        assert_eq!(st, 200, "probe {probe} must remain 200");
    }

    // Unauthenticated metadata -> 401 with WWW-Authenticate: Bearer
    let (st, head, _) = send_http_with_headers(
        addr,
        b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 401);
    assert!(
        head.contains("WWW-Authenticate: Bearer"),
        "missing WWW-Authenticate header:\n{head}"
    );

    // Unauthenticated infer -> 401
    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "arg0", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
            {"name": "arg1", "shape": [4], "datatype": "FP32", "data": [1.0, 1.0, 1.0, 1.0]}
        ]
    }))
    .expect("serialize payload");
    let (st, _) = post_infer(addr, "add_vec", &payload);
    assert_eq!(st, 401);

    // Valid Authorization: Bearer -> 200 on metadata & infer
    let auth_meta = format!(
        "GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
         Authorization: Bearer {sentinel_key}\r\n\r\n"
    );
    let (st, meta) = send_http(addr, auth_meta.as_bytes());
    assert_eq!(st, 200);
    let in0 = meta["inputs"][0]["name"]
        .as_str()
        .expect("in0 name")
        .to_string();
    let in1 = meta["inputs"][1]["name"]
        .as_str()
        .expect("in1 name")
        .to_string();
    let valid_payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": in0, "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
            {"name": in1, "shape": [4], "datatype": "FP32", "data": [3.0, 3.0, 3.0, 3.0]}
        ]
    }))
    .expect("serialize valid payload");
    let auth_infer = format!(
        "POST /v2/models/add_vec/infer HTTP/1.1\r\nHost: localhost\r\n\
         Authorization: Bearer {sentinel_key}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{valid_payload}",
        valid_payload.len()
    );
    let (st, resp) = send_http(addr, auth_infer.as_bytes());
    assert_eq!(st, 200, "unexpected infer response: {resp}");
    assert_eq!(resp["outputs"][0]["data"], json!([4.0, 5.0, 6.0, 7.0]));

    // Valid X-API-Key -> 200
    let x_api_key_meta = format!(
        "GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\
         X-API-Key: {sentinel_key}\r\n\r\n"
    );
    let (st, _) = send_http(addr, x_api_key_meta.as_bytes());
    assert_eq!(st, 200);

    // Also test --api-key and --api-key-file combined
    let key_file = dir.join("api_keys.txt");
    fs::write(&key_file, "# rotated keys\nsk-file-key\n").expect("write key file");
    let mut child2 = Command::new(bin)
        .env_remove("CASTFORGE_API_KEY")
        .args([
            "serve",
            "--model",
            so_path.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "1",
            "--api-key",
            "sk-cli-key",
            "--api-key-file",
            key_file.to_str().expect("utf8 key file"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve with --api-key and --api-key-file");
    let stdout2 = child2.stdout.take().expect("capture stdout2");
    let mut reader2 = BufReader::new(stdout2);
    let mut startup2 = String::new();
    reader2
        .read_line(&mut startup2)
        .expect("read startup2 line");
    let addr2 = parse_bound_addr(&startup2);
    let _guard2 = ChildGuard(Some(child2));

    let (st, _) = send_http(
        addr2,
        b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 401);

    for key in ["sk-cli-key", "sk-file-key"] {
        let req = format!(
            "GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\nX-API-Key: {key}\r\n\r\n"
        );
        let (st, _) = send_http(addr2, req.as_bytes());
        assert_eq!(st, 200, "expected 200 for key {key}");
    }
}

#[test]
fn test_castforge_serve_rejects_whitespace_keys_and_reports_startup_auth_sources() {
    let dir = fresh_temp_dir("api_key_whitespace_ux");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);
    let bin = env!("CARGO_BIN_EXE_castforge");
    let so_str = so_path.to_str().expect("utf8 path");

    // 1. Padded CASTFORGE_API_KEY fails before binding and names CASTFORGE_API_KEY without secret.
    let env_secret = "sk-env-padded-secret";
    let env_out = Command::new(bin)
        .env("CASTFORGE_API_KEY", format!(" {env_secret} "))
        .args([
            "serve",
            "--model",
            so_str,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ])
        .output()
        .expect("run serve with padded env key");
    assert!(
        !env_out.status.success(),
        "padded CASTFORGE_API_KEY must exit non-zero"
    );
    let env_stderr = String::from_utf8_lossy(&env_out.stderr);
    assert!(
        env_stderr.contains("CASTFORGE_API_KEY") && env_stderr.contains("whitespace"),
        "expected source-aware whitespace error on stderr, got:\n{env_stderr}"
    );
    assert!(!env_stderr.contains("verifier API key") && !env_stderr.contains(env_secret));

    // 2. --api-key-file with internal whitespace fails with file path and 1-based line number.
    let bad_file = dir.join("bad_keys.txt");
    let file_secret = "sk-file-broken-secret";
    fs::write(
        &bad_file,
        format!("# header\n  sk-good-indented  \n{file_secret} tail\n"),
    )
    .expect("write bad key file");
    let file_out = Command::new(bin)
        .env_remove("CASTFORGE_API_KEY")
        .args([
            "serve",
            "--model",
            so_str,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--api-key-file",
            bad_file.to_str().expect("utf8 bad key file"),
        ])
        .output()
        .expect("run serve with bad key file");
    assert!(
        !file_out.status.success(),
        "internal whitespace in --api-key-file must exit non-zero"
    );
    let file_stderr = String::from_utf8_lossy(&file_out.stderr);
    assert!(
        file_stderr.contains("--api-key-file")
            && file_stderr.contains(&bad_file.display().to_string())
            && file_stderr.contains("line 3")
            && file_stderr.contains("whitespace"),
        "expected file path and line 3 on stderr, got:\n{file_stderr}"
    );
    assert!(!file_stderr.contains("verifier API key") && !file_stderr.contains(file_secret));

    // 3. Valid --api-key + --api-key-file logs key count and active sources on stdout, and warns
    // on stderr about --api-key visibility in process listings without printing secrets.
    let good_file = dir.join("good_keys.txt");
    fs::write(&good_file, "# rotated\n  sk-file-valid  \n").expect("write good key file");
    let cli_secret = "sk-cli-inline-secret";
    let mut child = Command::new(bin)
        .env_remove("CASTFORGE_API_KEY")
        .args([
            "serve",
            "--model",
            so_str,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "1",
            "--api-key",
            cli_secret,
            "--api-key-file",
            good_file.to_str().expect("utf8 good key file"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve with valid --api-key and --api-key-file");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut stderr = child.stderr.take().expect("capture stderr");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    assert!(
        startup_line.contains("auth: enabled; 2 keys from --api-key, --api-key-file"),
        "expected key count and active sources in startup banner, got: {startup_line}"
    );
    assert!(!startup_line.contains(cli_secret));
    assert!(!startup_line.contains("sk-file-valid"));

    let _ = child.kill();
    let _ = child.wait();

    let mut stderr_text = String::new();
    Read::read_to_string(&mut stderr, &mut stderr_text).expect("read stderr");
    assert!(
        stderr_text.contains("--api-key")
            && stderr_text.contains("--api-key-file")
            && stderr_text.contains("CASTFORGE_API_KEY"),
        "expected inline --api-key warning on stderr, got:\n{stderr_text}"
    );
    assert!(!stderr_text.contains(cli_secret));
}

const MUL_MLIR: &str = r#"
module {
  func.func @mul_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.multiply %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

const SUB_MLIR: &str = r#"
module {
  func.func @sub_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.subtract %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

fn compile_mlir_artifact(dir: &Path, mlir: &str, lib_filename: &str) -> PathBuf {
    fs::create_dir_all(dir).expect("create artifact dir");
    let mlir_path = dir.join("model.mlir");
    let so_path = dir.join(lib_filename);
    fs::write(&mlir_path, mlir).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let out = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("run castforge codegen -t lib");
    assert!(
        out.status.success(),
        "codegen -t lib failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(so_path.is_file(), "expected compiled .so at {so_path:?}");
    assert!(
        sidecar_path_for_lib(&so_path).is_file(),
        "expected sidecar .castforge.json"
    );
    so_path
}

#[test]
fn test_castforge_serve_model_repository_multi_model_and_versions() {
    let repo = fresh_temp_dir("repo_multi");
    let _cleanup = DirCleanup(repo.clone());

    // Model "arith" has version 1 (add) and version 2 (subtract)
    compile_mlir_artifact(&repo.join("arith/1"), ADD_MLIR, "libarith.so");
    compile_mlir_artifact(&repo.join("arith/2"), SUB_MLIR, "libarith.so");
    // Model "mul_vec" has version 1 (multiply)
    compile_mlir_artifact(&repo.join("mul_vec/1"), MUL_MLIR, "libmul_vec.so");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-version-policy",
            "all",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve --model-repository");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    assert!(
        startup_line.contains("arith[v1,v2]") && startup_line.contains("mul_vec[v1]"),
        "expected loaded models in startup banner, got: {startup_line}"
    );
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // GET /v2 advertises binary_data, model_configuration, statistics, and model_repository
    let (st, v2) = send_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(
        v2["extensions"],
        json!([
            "binary_data",
            "model_configuration",
            "statistics",
            "model_repository"
        ])
    );

    // POST /v2/repository/index lists all loaded models and versions
    let (st, index) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(
        index,
        json!([
            {"name": "arith", "version": "1", "state": "READY"},
            {"name": "arith", "version": "2", "state": "READY"},
            {"name": "mul_vec", "version": "1", "state": "READY"}
        ])
    );

    // GET /v2/models/arith dynamically lists both versions
    let (st, meta) = send_http(
        addr,
        b"GET /v2/models/arith HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(meta["versions"], json!(["1", "2"]));

    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "a", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]},
            {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
        ]
    }))
    .expect("serialize payload");

    // Unversioned infer on arith routes to highest numeric version (2 -> subtract)
    let (st, resp) = post_infer(addr, "arith", &payload);
    assert_eq!(st, 200, "unexpected error: {resp}");
    assert_eq!(resp["model_version"], "2");
    assert_eq!(resp["outputs"][0]["data"], json!([9.0, 18.0, 27.0, 36.0]));

    // Explicit version 1 routes to add
    let req_v1 = format!(
        "POST /v2/models/arith/versions/1/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let (st, resp) = send_http(addr, req_v1.as_bytes());
    assert_eq!(st, 200, "unexpected error: {resp}");
    assert_eq!(resp["model_version"], "1");
    assert_eq!(resp["outputs"][0]["data"], json!([11.0, 22.0, 33.0, 44.0]));

    // Distinct model mul_vec routes to multiply
    let (st, resp) = post_infer(addr, "mul_vec", &payload);
    assert_eq!(st, 200, "unexpected error: {resp}");
    assert_eq!(resp["model_version"], "1");
    assert_eq!(resp["outputs"][0]["data"], json!([10.0, 40.0, 90.0, 160.0]));

    // GET /v2/models/stats aggregates all recorded (model, version) entries
    let (st, all_stats) = send_http(
        addr,
        b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(all_stats["model_stats"].as_array().map(Vec::len), Some(3));

    // Default control mode (none) rejects /unload with 400 Bad Request
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/mul_vec/unload HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 400);
}

#[test]
fn test_castforge_serve_explicit_load_unload_auth_traversal_and_sha256() {
    let repo = fresh_temp_dir("repo_explicit");
    let _cleanup = DirCleanup(repo.clone());

    compile_mlir_artifact(&repo.join("add_vec/1"), ADD_MLIR, "libadd_vec.so");

    let api_key = "sk-repo-e2e-test";
    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "explicit",
            "--api-key",
            api_key,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve --model-repository --model-control-mode explicit");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // 1. Unauthenticated /v2/repository/* returns 401
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 401);

    // 2. Path traversal returns 400 Bad Request
    let traversal_req = format!(
        "POST /v2/repository/models/..%2Fsecret/load HTTP/1.1\r\nHost: {addr}\r\n\
         X-API-Key: {api_key}\r\nContent-Length: 0\r\n\r\n"
    );
    let (st, _) = send_http(addr, traversal_req.as_bytes());
    assert_eq!(st, 400);

    // 3. Add a new model on disk after startup and dynamically load it
    compile_mlir_artifact(&repo.join("sub_vec/1"), SUB_MLIR, "libsub_vec.so");
    let load_req = format!(
        "POST /v2/repository/models/sub_vec/load HTTP/1.1\r\nHost: {addr}\r\n\
         X-API-Key: {api_key}\r\nContent-Length: 0\r\n\r\n"
    );
    let (st, _) = send_http(addr, load_req.as_bytes());
    assert_eq!(st, 200);

    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "a", "shape": [4], "datatype": "FP32", "data": [5.0, 6.0, 7.0, 8.0]},
            {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
        ]
    }))
    .expect("serialize payload");
    let infer_sub = format!(
        "POST /v2/models/sub_vec/infer HTTP/1.1\r\nHost: {addr}\r\n\
         X-API-Key: {api_key}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let (st, resp) = send_http(addr, infer_sub.as_bytes());
    assert_eq!(st, 200, "unexpected error: {resp}");
    assert_eq!(resp["outputs"][0]["data"], json!([4.0, 4.0, 4.0, 4.0]));

    // 4. Unload sub_vec and confirm subsequent inference returns 404
    let unload_req = format!(
        "POST /v2/repository/models/sub_vec/unload HTTP/1.1\r\nHost: {addr}\r\n\
         X-API-Key: {api_key}\r\nContent-Length: 0\r\n\r\n"
    );
    let (st, _) = send_http(addr, unload_req.as_bytes());
    assert_eq!(st, 200);

    let (st, _) = send_http(addr, infer_sub.as_bytes());
    assert_eq!(st, 404);

    // 5. Tampered .so fails SHA-256 verification on /load with 400 Bad Request
    let tampered_so = compile_mlir_artifact(&repo.join("tampered/1"), MUL_MLIR, "libtampered.so");
    let mut bytes = fs::read(&tampered_so).expect("read tampered so");
    bytes.push(0xFF);
    fs::write(&tampered_so, bytes).expect("overwrite tampered so");

    let tampered_load = format!(
        "POST /v2/repository/models/tampered/load HTTP/1.1\r\nHost: {addr}\r\n\
         X-API-Key: {api_key}\r\nContent-Length: 0\r\n\r\n"
    );
    let (st, body) = send_http(addr, tampered_load.as_bytes());
    assert_eq!(st, 400, "expected SHA-256 tamper rejection, got: {body}");
    let repo_str = repo.to_string_lossy();
    assert!(
        body["error"].as_str().is_some_and(
            |m| m.contains("failed to load `tampered` version `1`") && !m.contains(&*repo_str)
        ),
        "expected sanitized load error without host path, got: {body}"
    );
}

fn send_http_text(addr: SocketAddr, raw_request: &[u8]) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to castforge serve");
    stream.write_all(raw_request).expect("write HTTP request");
    stream.flush().expect("flush HTTP request");
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read HTTP response");
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let head = std::str::from_utf8(&buf[..sep])
        .expect("UTF-8 HTTP response headers")
        .to_string();
    let status: u16 = head
        .lines()
        .next()
        .expect("HTTP status line")
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("parse HTTP status code");
    let body = std::str::from_utf8(&buf[sep + 4..])
        .expect("UTF-8 HTTP response body")
        .to_string();
    (status, head, body)
}

#[test]
fn test_castforge_serve_e2e_metrics_and_kserve_stats_toggle() {
    let dir = fresh_temp_dir("metrics_e2e");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);
    let so_str = so_path.to_str().expect("utf8 path");
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Default flags: metrics and KServe v2 statistics are enabled.
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_str,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve with default metrics");
    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let guard = ChildGuard(Some(child));

    let (st, v2_meta) = send_http(addr, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(
        v2_meta["extensions"],
        json!(["binary_data", "model_configuration", "statistics"])
    );

    let (st, model_meta) = send_http(
        addr,
        b"GET /v2/models/add_vec HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let in0 = model_meta["inputs"][0]["name"]
        .as_str()
        .expect("input 0 name");
    let in1 = model_meta["inputs"][1]["name"]
        .as_str()
        .expect("input 1 name");

    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": in0, "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]},
            {"name": in1, "shape": [4], "datatype": "FP32", "data": [0.5, 1.5, 2.5, 3.5]}
        ]
    }))
    .expect("serialize payload");
    let (st, _) = post_infer(addr, "add_vec", &payload);
    assert_eq!(st, 200);

    let (st, head, metrics_text) = send_http_text(
        addr,
        b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert!(
        head.to_ascii_lowercase()
            .contains("content-type: text/plain; version=0.0.4; charset=utf-8"),
        "unexpected Content-Type headers:\n{head}"
    );
    assert!(
        metrics_text.contains(
            "castforge_inference_requests_total{\
             model=\"add_vec\",version=\"1\",status=\"success\"} 1\n"
        ),
        "unexpected metrics:\n{metrics_text}"
    );

    let (st, stats_json) = send_http(
        addr,
        b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(stats_json["model_stats"][0]["name"], "add_vec");
    assert_eq!(stats_json["model_stats"][0]["inference_count"], 1);
    assert_eq!(stats_json["model_stats"][0]["execution_count"], 1);

    drop(guard);

    // 2. --metrics=false disables /metrics, /v2/models/*/stats, and the statistics extension.
    let mut child_off = Command::new(bin)
        .args([
            "serve",
            "--model",
            so_str,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
            "--metrics=false",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve with --metrics=false");
    let stdout_off = child_off.stdout.take().expect("capture stdout");
    let mut reader_off = BufReader::new(stdout_off);
    let mut startup_off = String::new();
    reader_off
        .read_line(&mut startup_off)
        .expect("read startup line");
    let addr_off = parse_bound_addr(&startup_off);
    let _guard_off = ChildGuard(Some(child_off));

    let (st, v2_off) = send_http(addr_off, b"GET /v2 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, 200);
    assert_eq!(
        v2_off["extensions"],
        json!(["binary_data", "model_configuration"])
    );

    let (st, _) = send_http(
        addr_off,
        b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 404);

    let (st, _) = send_http(
        addr_off,
        b"GET /v2/models/add_vec/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 404);
}

#[test]
fn test_castforge_serve_repository_fail_fast_exit_on_error_and_partial_load() {
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Repository where zero models load in `none` control mode exits non-zero before binding.
    let empty_fail_repo = fresh_temp_dir("repo_zero_loaded");
    let _cleanup1 = DirCleanup(empty_fail_repo.clone());
    let broken_dir = empty_fail_repo.join("broken/1");
    fs::create_dir_all(&broken_dir).expect("create broken model dir");
    fs::write(broken_dir.join("libbroken.so"), b"not-a-valid-so").expect("write dummy so");

    let out = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            empty_fail_repo.to_str().expect("utf8 repo"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ])
        .output()
        .expect("run castforge serve on broken repo");
    assert!(
        !out.status.success(),
        "expected non-zero exit when zero models load in none mode"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("no models loaded"),
        "expected clear zero-loaded startup error, got stderr:\n{stderr}"
    );

    // 2. Partial load: 1 valid model + 1 failing model (missing sidecar).
    let partial_repo = fresh_temp_dir("repo_partial_load");
    let _cleanup2 = DirCleanup(partial_repo.clone());
    compile_mlir_artifact(&partial_repo.join("good/1"), ADD_MLIR, "libgood.so");
    let bad_dir = partial_repo.join("missing_meta/1");
    fs::create_dir_all(&bad_dir).expect("create missing_meta dir");
    fs::write(bad_dir.join("libmissing.so"), b"fake-so").expect("write fake so");

    // 2a. With --exit-on-error, startup fails immediately despite `good` being valid.
    let strict_out = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            partial_repo.to_str().expect("utf8 repo"),
            "--exit-on-error",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ])
        .output()
        .expect("run castforge serve --exit-on-error");
    assert!(
        !strict_out.status.success(),
        "expected non-zero exit with --exit-on-error on partial failure"
    );
    let strict_stderr = String::from_utf8_lossy(&strict_out.stderr);
    assert!(
        strict_stderr.contains("--exit-on-error") && strict_stderr.contains("missing_sidecar"),
        "expected --exit-on-error failure reason, got stderr:\n{strict_stderr}"
    );

    // 2b. Without --exit-on-error, server starts with `good` loaded and exposes sanitized reason
    // for `missing_meta` in POST /v2/repository/index.
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            partial_repo.to_str().expect("utf8 repo"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve on partial repo");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    let (st, ready) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(ready["ready"], true);

    let (st, index) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    let entries = index.as_array().expect("index array");
    let bad_entry = entries
        .iter()
        .find(|e| e["name"] == "missing_meta")
        .expect("missing_meta entry in index");
    assert_eq!(bad_entry["state"], "UNAVAILABLE");
    let reason = bad_entry["reason"]
        .as_str()
        .expect("reason for missing_meta");
    let repo_str = partial_repo.to_string_lossy();
    assert!(
        reason.contains("missing_sidecar")
            && reason.contains("missing_meta/1/libmissing.so.castforge.json")
            && !reason.contains(&*repo_str),
        "unexpected sanitized index reason: {reason}"
    );
}

#[test]
fn test_castforge_serve_explicit_empty_readiness_and_structured_load_errors() {
    let repo = fresh_temp_dir("repo_structured_errors");
    let _cleanup = DirCleanup(repo.clone());
    let repo_str = repo.to_string_lossy().into_owned();
    let canon_repo_str = fs::canonicalize(&repo)
        .expect("canonicalize repo")
        .to_string_lossy()
        .into_owned();

    // Start explicit-mode server with an empty repository -> must stay ready.
    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            &repo_str,
            "--model-control-mode",
            "explicit",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn explicit serve on empty repo");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    for (path, key, expected) in [
        ("/health", "status", json!("ok")),
        ("/v2/health/ready", "ready", json!(true)),
        ("/v2/health/live", "live", json!(true)),
    ] {
        let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\n\r\n");
        let (st, body) = send_http(addr, req.as_bytes());
        assert_eq!(st, 200, "expected 200 on {path}, got {st}: {body}");
        assert_eq!(body[key], expected);
    }

    // Prepare 4 failing models in the repository:
    // 1. missing_sidecar
    let missing_dir = repo.join("err_missing/1");
    fs::create_dir_all(&missing_dir).expect("mkdir err_missing");
    fs::write(missing_dir.join("libmissing.so"), b"fake").expect("write missing so");

    // 2. invalid_sidecar (malformed JSON)
    let invalid_dir = repo.join("err_invalid_json/1");
    fs::create_dir_all(&invalid_dir).expect("mkdir err_invalid_json");
    let invalid_so = invalid_dir.join("libinvalid.so");
    fs::write(&invalid_so, b"fake").expect("write invalid so");
    fs::write(sidecar_path_for_lib(&invalid_so), b"{not valid json").expect("write bad json");

    // 3. integrity_mismatch (SHA-256 tamper)
    let tampered_so = compile_mlir_artifact(&repo.join("err_sha/1"), ADD_MLIR, "libsha.so");
    let mut tampered_bytes = fs::read(&tampered_so).expect("read sha so");
    tampered_bytes.push(0xAA);
    fs::write(&tampered_so, tampered_bytes).expect("write tampered so");

    // 4. unsupported_backend_spec (sidecar modified to declare unsupported dtype)
    let dtype_so = compile_mlir_artifact(&repo.join("err_dtype/1"), ADD_MLIR, "libdtype.so");
    let dtype_sidecar_path = sidecar_path_for_lib(&dtype_so);
    let mut sidecar_json: Value =
        serde_json::from_str(&fs::read_to_string(&dtype_sidecar_path).expect("read sidecar"))
            .expect("parse sidecar");
    sidecar_json["inputs"][0]["dtype"] = json!("f8E4M3FN");
    sidecar_json["inputs"][0]["dtype_code"] = json!(10);
    fs::write(
        &dtype_sidecar_path,
        serde_json::to_string_pretty(&sidecar_json).expect("serialize sidecar"),
    )
    .expect("write modified sidecar");

    let cases = [
        ("err_missing", "missing_sidecar"),
        ("err_invalid_json", "invalid_sidecar"),
        ("err_sha", "integrity_mismatch"),
        ("err_dtype", "unsupported_backend_spec"),
    ];

    for (model_name, expected_category) in cases {
        let load_req = format!(
            "POST /v2/repository/models/{model_name}/load HTTP/1.1\r\nHost: {addr}\r\n\
             Content-Length: 0\r\n\r\n"
        );
        let (st, load_body) = send_http(addr, load_req.as_bytes());
        assert_eq!(st, 400, "expected 400 for {model_name}, got: {load_body}");
        let load_err = load_body["error"]
            .as_str()
            .expect("error string in /load response");
        assert!(
            load_err.contains(expected_category),
            "expected category `{expected_category}` in /load error for `{model_name}`, \
             got: {load_err}"
        );
        assert!(
            !load_err.contains(&repo_str) && !load_err.contains(&canon_repo_str),
            "host path leaked in /load error for `{model_name}`: {load_err}"
        );
    }

    // Verify all 4 categories and sanitized reasons appear in POST /v2/repository/index.
    let (st, index) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    let entries = index.as_array().expect("index array");
    for (model_name, expected_category) in cases {
        let entry = entries
            .iter()
            .find(|e| e["name"] == model_name)
            .unwrap_or_else(|| panic!("missing `{model_name}` in repository index: {index}"));
        assert_eq!(entry["state"], "UNAVAILABLE");
        let reason = entry["reason"]
            .as_str()
            .unwrap_or_else(|| panic!("missing reason for `{model_name}` in index: {entry}"));
        assert!(
            reason.contains(expected_category),
            "expected `{expected_category}` in index reason for `{model_name}`, got: {reason}"
        );
        assert!(
            !reason.contains(&repo_str) && !reason.contains(&canon_repo_str),
            "host path leaked in index reason for `{model_name}`: {reason}"
        );
    }
}

const MULTI_OUT_MLIR: &str = r#"
module {
  func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %sum = stablehlo.add %a, %b : tensor<4xf32>
    %prod = stablehlo.multiply %a, %b : tensor<4xf32>
    func.return %sum, %prod : tensor<4xf32>, tensor<4xf32>
  }
}
"#;

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_session_inference_backend_reuses_pooled_workspaces_and_preserves_errors() {
    use castforge::cli::serve::SessionInferenceBackend;
    use castforge_serving::InferenceBackend;

    let dir = fresh_temp_dir("workspace_reuse");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_mlir_artifact(&dir, MULTI_OUT_MLIR, "libadd_mul.so");

    let session = Arc::new(
        CastForgeSession::from_precompiled_lib(&so_path, None).expect("load multi-out session"),
    );
    let backend = SessionInferenceBackend::new(Arc::clone(&session))
        .expect("create SessionInferenceBackend")
        .with_workspace_pool_capacity(2);

    assert_eq!(backend.workspace_pool_capacity(), 2);
    assert_eq!(backend.pooled_workspace_count(), 0);
    assert_eq!(backend.created_workspace_count(), 0);

    for step in 0..16usize {
        let base = step as f32;
        let a = f32_slice_to_le_bytes(&[base + 1.0, base + 2.0, base + 3.0, base + 4.0]);
        let b = f32_slice_to_le_bytes(&[0.5, -1.5, 2.5, 3.5]);
        let inputs = vec![a, b];

        let expected = session
            .run_typed_bytes(&inputs)
            .expect("run_typed_bytes reference");
        let got = backend.infer(&inputs).expect("pooled backend infer");
        assert_eq!(got, expected);
        assert_eq!(backend.created_workspace_count(), 1);
        assert_eq!(backend.pooled_workspace_count(), 1);
    }

    // Error paths must preserve exact run_typed_bytes error messages and return workspace to pool.
    let wrong_arity = vec![f32_slice_to_le_bytes(&[1.0, 2.0, 3.0, 4.0])];
    let expected_arity_err = session
        .run_typed_bytes(&wrong_arity)
        .expect_err("expected arity error from run_typed_bytes");
    let got_arity_err = backend
        .infer(&wrong_arity)
        .expect_err("expected arity error from backend");
    assert_eq!(got_arity_err, expected_arity_err);
    assert_eq!(backend.created_workspace_count(), 1);
    assert_eq!(backend.pooled_workspace_count(), 1);

    let wrong_len = vec![vec![0u8; 4], vec![0u8; 16]];
    let expected_len_err = session
        .run_typed_bytes(&wrong_len)
        .expect_err("expected len error from run_typed_bytes");
    let got_len_err = backend
        .infer(&wrong_len)
        .expect_err("expected len error from backend");
    assert_eq!(got_len_err, expected_len_err);
    assert_eq!(backend.created_workspace_count(), 1);
    assert_eq!(backend.pooled_workspace_count(), 1);

    // Subsequent valid inference still reuses the same workspace cleanly.
    let valid_inputs = vec![
        f32_slice_to_le_bytes(&[2.0, 4.0, 6.0, 8.0]),
        f32_slice_to_le_bytes(&[3.0, 5.0, 7.0, 9.0]),
    ];
    let expected = session
        .run_typed_bytes(&valid_inputs)
        .expect("reference after error");
    let got = backend
        .infer(&valid_inputs)
        .expect("pooled infer after error");
    assert_eq!(got, expected);
    assert_eq!(backend.created_workspace_count(), 1);
    assert_eq!(backend.pooled_workspace_count(), 1);
}

#[test]
fn test_session_inference_backend_concurrent_infer_matches_bytes_and_bounds_pool() {
    use castforge::cli::serve::SessionInferenceBackend;
    use castforge_serving::InferenceBackend;
    use std::sync::Barrier;

    let dir = fresh_temp_dir("workspace_concurrent");
    let _cleanup = DirCleanup(dir.clone());
    let so_path = compile_add_artifact(&dir);

    let session = Arc::new(
        CastForgeSession::from_precompiled_lib(&so_path, None).expect("load add_vec session"),
    );
    let pool_cap = 3usize;
    let num_threads = 8usize;
    let backend = Arc::new(
        SessionInferenceBackend::new(Arc::clone(&session))
            .expect("create SessionInferenceBackend")
            .with_workspace_pool_capacity(pool_cap),
    );
    let barrier = Arc::new(Barrier::new(num_threads));

    let mut handles = Vec::with_capacity(num_threads);
    for tid in 0..num_threads {
        let backend = Arc::clone(&backend);
        let session = Arc::clone(&session);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for iter in 0..20usize {
                let base = (tid * 100 + iter) as f32;
                let inputs = vec![
                    f32_slice_to_le_bytes(&[base + 1.0, base + 2.0, base + 3.0, base + 4.0]),
                    f32_slice_to_le_bytes(&[0.25, 0.5, 0.75, 1.0]),
                ];
                let expected = session
                    .run_typed_bytes(&inputs)
                    .expect("run_typed_bytes concurrent reference");
                let got = backend
                    .infer(&inputs)
                    .expect("concurrent pooled backend infer");
                assert_eq!(got, expected);
            }
        }));
    }

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }

    assert_eq!(backend.workspace_pool_capacity(), pool_cap);
    let retained = backend.pooled_workspace_count();
    assert!(
        (1..=pool_cap).contains(&retained),
        "expected retained pool count in 1..={pool_cap}, got {retained}"
    );

    // Zero-capacity pool drops workspaces instead of retaining them.
    let zero_cap_backend = SessionInferenceBackend::new(Arc::clone(&session))
        .expect("create zero-cap backend")
        .with_workspace_pool_capacity(0);
    let inputs = vec![
        f32_slice_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]),
        f32_slice_to_le_bytes(&[5.0, 6.0, 7.0, 8.0]),
    ];
    let expected = session
        .run_typed_bytes(&inputs)
        .expect("run_typed_bytes reference");
    let got = zero_cap_backend
        .infer(&inputs)
        .expect("zero-cap backend infer");
    assert_eq!(got, expected);
    assert_eq!(zero_cap_backend.pooled_workspace_count(), 0);
}

#[test]
fn test_castforge_serve_poll_cli_validation_errors() {
    let bin = env!("CARGO_BIN_EXE_castforge");
    let repo = fresh_temp_dir("poll_cli_validation");
    let _cleanup = DirCleanup(repo.clone());

    let single_poll = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--model-control-mode",
            "poll",
        ])
        .output()
        .expect("run castforge serve --model --model-control-mode poll");
    assert!(!single_poll.status.success());
    let stderr = String::from_utf8_lossy(&single_poll.stderr);
    assert!(
        stderr.contains("--model-control-mode") && stderr.contains("--model"),
        "unexpected stderr: {stderr}"
    );

    let single_poll_secs = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--repository-poll-secs",
            "5",
        ])
        .output()
        .expect("run castforge serve --model --repository-poll-secs 5");
    assert!(!single_poll_secs.status.success());

    let inactive_poll_secs = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--repository-poll-secs",
            "5",
        ])
        .output()
        .expect("run castforge serve --model-repository --repository-poll-secs 5");
    assert!(!inactive_poll_secs.status.success());
    let inactive_poll_stderr = String::from_utf8_lossy(&inactive_poll_secs.stderr);
    assert!(
        inactive_poll_stderr.contains("--repository-poll-secs")
            && inactive_poll_stderr.contains("--model-control-mode poll"),
        "unexpected stderr: {inactive_poll_stderr}"
    );

    let zero_poll_secs = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "poll",
            "--repository-poll-secs",
            "0",
        ])
        .output()
        .expect("run castforge serve --repository-poll-secs 0");
    assert!(!zero_poll_secs.status.success());

    let inactive_log_format = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--access-log=false",
            "--log-format",
            "json",
        ])
        .output()
        .expect("run castforge serve --access-log=false --log-format json");
    assert!(!inactive_log_format.status.success());
    let log_fmt_stderr = String::from_utf8_lossy(&inactive_log_format.stderr);
    assert!(
        log_fmt_stderr.contains("--log-format") && log_fmt_stderr.contains("--access-log=false"),
        "unexpected stderr: {log_fmt_stderr}"
    );

    let inactive_log_health = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--access-log=false",
            "--access-log-health",
        ])
        .output()
        .expect("run castforge serve --access-log=false --access-log-health");
    assert!(!inactive_log_health.status.success());
    let log_health_stderr = String::from_utf8_lossy(&inactive_log_health.stderr);
    assert!(
        log_health_stderr.contains("--access-log-health")
            && log_health_stderr.contains("--access-log=false"),
        "unexpected stderr: {log_health_stderr}"
    );

    // Empty --host and --metrics-address must fail before emitting any security warnings.
    let empty_host = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--host",
            "",
            "--api-key",
            "secret-key",
        ])
        .output()
        .expect("run castforge serve --host ''");
    assert!(!empty_host.status.success());
    let empty_host_stderr = String::from_utf8_lossy(&empty_host.stderr);
    assert!(
        empty_host_stderr.contains("--host"),
        "unexpected stderr: {empty_host_stderr}"
    );
    assert!(
        !empty_host_stderr.contains("Warning:") && !empty_host_stderr.contains("Notice:"),
        "expected no warnings before validation failure, got: {empty_host_stderr}"
    );

    let empty_metrics_addr = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--metrics-port",
            "8002",
            "--metrics-address",
            "",
        ])
        .output()
        .expect("run castforge serve --metrics-address ''");
    assert!(!empty_metrics_addr.status.success());
    let empty_metrics_stderr = String::from_utf8_lossy(&empty_metrics_addr.stderr);
    assert!(
        empty_metrics_stderr.contains("--metrics-address"),
        "unexpected stderr: {empty_metrics_stderr}"
    );
    assert!(
        !empty_metrics_stderr.contains("Warning:") && !empty_metrics_stderr.contains("Notice:"),
        "expected no warnings before validation failure, got: {empty_metrics_stderr}"
    );

    // CLI validation errors must report CLI flags instead of internal struct field names.
    let disabled_metrics_port = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--metrics=false",
            "--metrics-port",
            "8002",
        ])
        .output()
        .expect("run castforge serve --metrics=false --metrics-port 8002");
    assert!(!disabled_metrics_port.status.success());
    let disabled_metrics_stderr = String::from_utf8_lossy(&disabled_metrics_port.stderr);
    assert!(
        disabled_metrics_stderr.contains("--metrics-port")
            && disabled_metrics_stderr.contains("--metrics=false"),
        "unexpected stderr: {disabled_metrics_stderr}"
    );
    assert!(
        !disabled_metrics_stderr.contains("metrics_port")
            && !disabled_metrics_stderr.contains("metrics_enabled"),
        "unexpected internal field name in stderr: {disabled_metrics_stderr}"
    );

    let bad_preferred_batch = Command::new(bin)
        .args([
            "serve",
            "--model",
            "dummy.so",
            "--max-batch-size",
            "4",
            "--preferred-batch-size",
            "8",
        ])
        .output()
        .expect("run castforge serve --max-batch-size 4 --preferred-batch-size 8");
    assert!(!bad_preferred_batch.status.success());
    let bad_pref_stderr = String::from_utf8_lossy(&bad_preferred_batch.stderr);
    assert!(
        bad_pref_stderr.contains("--preferred-batch-size")
            && bad_pref_stderr.contains("--max-batch-size"),
        "unexpected stderr: {bad_pref_stderr}"
    );
    assert!(
        !bad_pref_stderr.contains("preferred_batch_size")
            && !bad_pref_stderr.contains("max_batch_size"),
        "unexpected internal field name in stderr: {bad_pref_stderr}"
    );
}

#[test]
fn test_castforge_serve_poll_mode_e2e_lifecycle_failure_recovery_and_sigterm() {
    let repo = fresh_temp_dir("repo_poll_e2e");
    let _cleanup = DirCleanup(repo.clone());
    let staging = fresh_temp_dir("repo_poll_staging");
    let _staging_cleanup = DirCleanup(staging.clone());

    // Precompile add and sub artifacts outside the watched repository so we can drop them in
    // atomically during polling.
    let add_src = compile_mlir_artifact(&staging.join("add"), ADD_MLIR, "libmodel.so");
    let add_sidecar = sidecar_path_for_lib(&add_src);
    let sub_src = compile_mlir_artifact(&staging.join("sub"), SUB_MLIR, "libmodel.so");
    let sub_sidecar = sidecar_path_for_lib(&sub_src);

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "poll",
            "--repository-poll-secs",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve --model-control-mode poll");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    assert!(
        startup_line.contains("control-mode: poll, poll-interval: 1s"),
        "expected poll interval in startup banner, got: {startup_line}"
    );
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // 1. Empty repository starts cleanly and reports ready on /v2/health/ready.
    let (st, ready) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(ready["ready"], true);

    // 2. /load and /unload return 400 Bad Request in poll mode.
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/dyn_model/load HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 400);
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/dyn_model/unload HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 400);

    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "a", "shape": [4], "datatype": "FP32", "data": [5.0, 6.0, 7.0, 8.0]},
            {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
        ]
    }))
    .expect("serialize payload");
    let infer_req = format!(
        "POST /v2/models/dyn_model/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );

    // 3. Drop dyn_model/1 (add) into the repository and wait for poll to load it.
    let v1_dir = repo.join("dyn_model/1");
    fs::create_dir_all(&v1_dir).expect("create v1 dir");
    fs::copy(&add_src, v1_dir.join("libmodel.so")).expect("copy add so");
    fs::copy(&add_sidecar, v1_dir.join("libmodel.so.castforge.json")).expect("copy add sidecar");

    let mut loaded_v1 = false;
    for _ in 0..40 {
        let (st, resp) = send_http(addr, infer_req.as_bytes());
        if st == 200 && resp["outputs"][0]["data"] == json!([6.0, 8.0, 10.0, 12.0]) {
            loaded_v1 = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(150));
    }
    assert!(loaded_v1, "expected poll to load dyn_model v1");

    // 4. Write a corrupt/tampered dyn_model/2 artifact; v1 must remain healthy and serving.
    let v2_dir = repo.join("dyn_model/2");
    fs::create_dir_all(&v2_dir).expect("create v2 dir");
    let mut corrupt_bytes = fs::read(&sub_src).expect("read sub so");
    corrupt_bytes.push(0xFF);
    fs::write(v2_dir.join("libmodel.so"), corrupt_bytes).expect("write corrupt v2 so");
    fs::copy(&sub_sidecar, v2_dir.join("libmodel.so.castforge.json")).expect("copy v2 sidecar");

    thread::sleep(std::time::Duration::from_millis(1500));
    let (st, resp) = send_http(addr, infer_req.as_bytes());
    assert_eq!(st, 200, "healthy v1 must keep serving after corrupt v2");
    assert_eq!(resp["model_version"], "1");
    assert_eq!(resp["outputs"][0]["data"], json!([6.0, 8.0, 10.0, 12.0]));

    // 5. Replace dyn_model/2 with valid sub artifact; poll swaps to v2 automatically.
    fs::copy(&sub_src, v2_dir.join("libmodel.so")).expect("copy valid sub so");
    let mut loaded_v2 = false;
    for _ in 0..40 {
        let (st, resp) = send_http(addr, infer_req.as_bytes());
        if st == 200
            && resp["model_version"] == "2"
            && resp["outputs"][0]["data"] == json!([4.0, 4.0, 4.0, 4.0])
        {
            loaded_v2 = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(150));
    }
    assert!(loaded_v2, "expected poll to recover and load valid v2");

    // 6. Delete dyn_model from disk; poll unloads it and clears /v2/repository/index.
    fs::remove_dir_all(repo.join("dyn_model")).expect("remove dyn_model dir");
    let mut unloaded = false;
    for _ in 0..40 {
        let (st, _) = send_http(addr, infer_req.as_bytes());
        if st == 404 {
            unloaded = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(150));
    }
    assert!(unloaded, "expected poll to unload deleted dyn_model");

    let (st, idx) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(idx, json!([]));

    // 7. Verify SIGTERM stops a long-interval poll server promptly without waiting 60s.
    #[cfg(unix)]
    {
        let mut long_poll_child = Command::new(bin)
            .args([
                "serve",
                "--model-repository",
                repo.to_str().expect("utf8 repo"),
                "--model-control-mode",
                "poll",
                "--repository-poll-secs",
                "60",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--workers",
                "1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn long-poll server");
        let stdout2 = long_poll_child.stdout.take().expect("capture stdout2");
        let mut reader2 = BufReader::new(stdout2);
        let mut line2 = String::new();
        reader2.read_line(&mut line2).expect("read banner2");
        assert!(line2.contains("poll-interval: 60s"));

        let pid = long_poll_child.id();
        let start = std::time::Instant::now();
        let kill_status = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("send SIGTERM");
        assert!(kill_status.success());

        let exit_status = long_poll_child.wait().expect("wait for SIGTERM exit");
        assert!(
            exit_status.success(),
            "expected clean exit on SIGTERM, got: {exit_status}"
        );
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "SIGTERM shutdown waited too long: {:?}",
            start.elapsed()
        );
    }
}

#[test]
fn test_castforge_serve_quiet_suppresses_banner_and_loader_poller_warnings() {
    let repo = fresh_temp_dir("repo_quiet_e2e");
    let _cleanup = DirCleanup(repo.clone());
    let staging = fresh_temp_dir("repo_quiet_staging");
    let _staging_cleanup = DirCleanup(staging.clone());

    // Populate one valid model and one corrupt model to trigger loader/poller warnings.
    let add_src = compile_mlir_artifact(&staging.join("add"), ADD_MLIR, "libmodel.so");
    let add_sidecar = sidecar_path_for_lib(&add_src);
    let add_v1 = repo.join("add_ok/1");
    fs::create_dir_all(&add_v1).expect("create add_ok/1");
    fs::copy(&add_src, add_v1.join("libmodel.so")).expect("copy add .so");
    fs::copy(&add_sidecar, add_v1.join("libmodel.so.castforge.json")).expect("copy add sidecar");

    let broken_v1 = repo.join("broken_model/1");
    fs::create_dir_all(&broken_v1).expect("create broken_model/1");
    fs::write(broken_v1.join("libmodel.so"), b"not-a-valid-elf").expect("write broken .so");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);

    let bin = env!("CARGO_BIN_EXE_castforge");
    let child = Command::new(bin)
        .args([
            "-q",
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "poll",
            "--repository-poll-secs",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            &addr.port().to_string(),
            "--workers",
            "1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn quiet castforge serve");

    let mut guard = ChildGuard(Some(child));

    // Wait until the quiet server responds to /v2/health/ready without needing a stdout banner.
    let mut ready = false;
    for _ in 0..40 {
        if TcpStream::connect(addr).is_ok() {
            let (st, body) = send_http(
                addr,
                b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            if st == 200 && body["ready"] == true {
                ready = true;
                break;
            }
        }
        thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(
        ready,
        "quiet castforge serve did not become ready on {addr}"
    );

    let (st, _) = send_http(
        addr,
        b"GET /v2/models/add_ok/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200, "valid model should still be served under -q");

    // Allow at least one background poll tick so poller warnings would fire if not suppressed.
    thread::sleep(std::time::Duration::from_millis(1200));

    #[cfg(unix)]
    {
        let child = guard.0.take().expect("child process");
        let pid = child.id();
        let kill_status = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("send SIGTERM");
        assert!(kill_status.success());

        let output = child
            .wait_with_output()
            .expect("wait for quiet serve output");
        assert!(
            output.status.success(),
            "expected clean exit on SIGTERM, got: {}",
            output.status
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stdout.is_empty(),
            "expected -q to suppress serve startup banner on stdout, got:\n{stdout}"
        );
        assert!(
            !stderr.contains("Warning: failed to load model"),
            "expected -q to suppress startup model load warnings, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("Warning: poll failed to load model"),
            "expected -q to suppress poller per-model load warnings, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("castforge-serve: poll loaded model"),
            "expected -q to suppress informational poller load messages, got:\n{stderr}"
        );
        assert!(
            stderr.contains("castforge-serve: failed to load `broken_model`"),
            "expected operator-only loader failure cause to remain visible under -q, got:\n{stderr}"
        );
    }
}

#[test]
fn test_castforge_serve_model_version_policy_default_latest_and_poll_unload() {
    let repo = fresh_temp_dir("repo_version_policy");
    let _cleanup = DirCleanup(repo.clone());
    let staging = fresh_temp_dir("repo_version_policy_staging");
    let _staging_cleanup = DirCleanup(staging.clone());

    let add_src = compile_mlir_artifact(&staging.join("add"), ADD_MLIR, "libarith.so");
    let add_sidecar = sidecar_path_for_lib(&add_src);
    let sub_src = compile_mlir_artifact(&staging.join("sub"), SUB_MLIR, "libarith.so");
    let sub_sidecar = sidecar_path_for_lib(&sub_src);

    // Start with both arith/1 (add) and arith/2 (sub) on disk; default policy is latest:1.
    let v1_dir = repo.join("arith/1");
    let v2_dir = repo.join("arith/2");
    fs::create_dir_all(&v1_dir).expect("create v1 dir");
    fs::create_dir_all(&v2_dir).expect("create v2 dir");
    fs::copy(&add_src, v1_dir.join("libarith.so")).expect("copy v1 so");
    fs::copy(&add_sidecar, v1_dir.join("libarith.so.castforge.json")).expect("copy v1 sidecar");
    fs::copy(&sub_src, v2_dir.join("libarith.so")).expect("copy v2 so");
    fs::copy(&sub_sidecar, v2_dir.join("libarith.so.castforge.json")).expect("copy v2 sidecar");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "poll",
            "--repository-poll-secs",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve with default latest:1 policy");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    assert!(
        startup_line.contains("arith[v2]") && !startup_line.contains("arith[v1"),
        "expected only arith[v2] loaded under default latest:1, got: {startup_line}"
    );
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // POST /v2/repository/index lists v1 as UNAVAILABLE and v2 as READY.
    let (st, index) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(
        index,
        json!([
            {"name": "arith", "version": "1", "state": "UNAVAILABLE"},
            {"name": "arith", "version": "2", "state": "READY"}
        ])
    );

    // Explicit v1 returns 404 because it was not loaded.
    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "a", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]},
            {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
        ]
    }))
    .expect("serialize payload");
    let req_v1 = format!(
        "POST /v2/models/arith/versions/1/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let (st, _) = send_http(addr, req_v1.as_bytes());
    assert_eq!(st, 404);

    // Adding arith/3 (add) causes poll to load v3 and unload superseded v2.
    let v3_dir = repo.join("arith/3");
    fs::create_dir_all(&v3_dir).expect("create v3 dir");
    fs::copy(&add_src, v3_dir.join("libarith.so")).expect("copy v3 so");
    fs::copy(&add_sidecar, v3_dir.join("libarith.so.castforge.json")).expect("copy v3 sidecar");

    let mut loaded_v3 = false;
    for _ in 0..40 {
        let (st, resp) = post_infer(addr, "arith", &payload);
        if st == 200
            && resp["model_version"] == "3"
            && resp["outputs"][0]["data"] == json!([11.0, 22.0, 33.0, 44.0])
        {
            loaded_v3 = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(150));
    }
    assert!(loaded_v3, "expected poll to load arith v3");

    // Superseded v2 must now return 404 and appear as UNAVAILABLE in repository index.
    let req_v2 = format!(
        "POST /v2/models/arith/versions/2/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let (st, _) = send_http(addr, req_v2.as_bytes());
    assert_eq!(st, 404);

    let (st, index_after) = send_http(
        addr,
        b"POST /v2/repository/index HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    assert_eq!(
        index_after,
        json!([
            {"name": "arith", "version": "1", "state": "UNAVAILABLE"},
            {"name": "arith", "version": "2", "state": "UNAVAILABLE"},
            {"name": "arith", "version": "3", "state": "READY"}
        ])
    );
}

#[test]
fn test_castforge_serve_stats_multi_version_zero_traffic_and_unload() {
    let repo = fresh_temp_dir("repo_stats_visibility");
    let _cleanup = DirCleanup(repo.clone());

    compile_mlir_artifact(&repo.join("arith/1"), ADD_MLIR, "libarith.so");
    compile_mlir_artifact(&repo.join("arith/2"), SUB_MLIR, "libarith.so");
    compile_mlir_artifact(&repo.join("mul_vec/1"), MUL_MLIR, "libmul_vec.so");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--model-repository",
            repo.to_str().expect("utf8 repo"),
            "--model-control-mode",
            "explicit",
            "--model-version-policy",
            "all",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workers",
            "2",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve for stats visibility test");

    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let _guard = ChildGuard(Some(child));

    // Load both models explicitly, then check /v2/models/stats before any inference traffic.
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/arith/load HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/mul_vec/load HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);

    let (st, startup_stats) = send_http(
        addr,
        b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let entries = startup_stats["model_stats"]
        .as_array()
        .expect("model_stats array");
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0]["name"], "arith");
    assert_eq!(entries[0]["version"], "1");
    assert_eq!(entries[0]["inference_count"], 0);
    assert_eq!(entries[1]["name"], "arith");
    assert_eq!(entries[1]["version"], "2");
    assert_eq!(entries[1]["inference_count"], 0);
    assert_eq!(entries[2]["name"], "mul_vec");
    assert_eq!(entries[2]["version"], "1");
    assert_eq!(entries[2]["inference_count"], 0);

    // Send traffic only to older version 1 of `arith`.
    let payload = serde_json::to_string(&json!({
        "inputs": [
            {"name": "a", "shape": [4], "datatype": "FP32", "data": [10.0, 20.0, 30.0, 40.0]},
            {"name": "b", "shape": [4], "datatype": "FP32", "data": [1.0, 2.0, 3.0, 4.0]}
        ]
    }))
    .expect("serialize payload");
    let req_v1 = format!(
        "POST /v2/models/arith/versions/1/infer HTTP/1.1\r\nHost: {addr}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let (st, _) = send_http(addr, req_v1.as_bytes());
    assert_eq!(st, 200);

    // Unversioned GET /v2/models/arith/stats returns both version 1 (with traffic) and version 2
    // (zero traffic) in deterministic order.
    let (st, arith_stats) = send_http(
        addr,
        b"GET /v2/models/arith/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let arith_entries = arith_stats["model_stats"]
        .as_array()
        .expect("arith model_stats array");
    assert_eq!(arith_entries.len(), 2);
    assert_eq!(arith_entries[0]["version"], "1");
    assert_eq!(arith_entries[0]["inference_count"], 1);
    assert_eq!(arith_entries[1]["version"], "2");
    assert_eq!(arith_entries[1]["inference_count"], 0);

    // Unload `mul_vec` and verify GET /v2/models/stats excludes the unloaded model.
    let (st, _) = send_http(
        addr,
        b"POST /v2/repository/models/mul_vec/unload HTTP/1.1\r\nHost: localhost\r\n\
          Content-Length: 0\r\n\r\n",
    );
    assert_eq!(st, 200);

    let (st, after_unload) = send_http(
        addr,
        b"GET /v2/models/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    let remaining = after_unload["model_stats"]
        .as_array()
        .expect("remaining model_stats array");
    assert_eq!(remaining.len(), 2);
    assert!(remaining.iter().all(|e| e["name"] == "arith"));
}

#[test]
fn test_castforge_serve_zero_flag_from_castforge_toml_and_cli_overrides() {
    let root = fresh_temp_dir("serve_toml_e2e");
    let _cleanup = DirCleanup(root.clone());
    let nested = root.join("sub").join("work");
    fs::create_dir_all(&nested).expect("create nested cwd");

    // Compile a standalone artifact and a multi-model repository under `root`.
    let single_so = compile_mlir_artifact(&root.join("single"), ADD_MLIR, "libsingle.so");
    compile_mlir_artifact(&root.join("repo/arith/1"), ADD_MLIR, "libarith.so");

    let key_file = root.join("secrets/api_keys.txt");
    fs::create_dir_all(key_file.parent().expect("parent")).expect("create secrets dir");
    fs::write(&key_file, "toml-secret-key\n").expect("write api key file");

    let cfg_path = root.join("castforge.toml");
    fs::write(
        &cfg_path,
        r#"
threads = 2

[serve]
model_repository = "repo"
model_control_mode = "none"
model_version_policy = "latest:1"
exit_on_error = true
host = "127.0.0.1"
port = 0
api_key_file = "secrets/api_keys.txt"
log_format = "json"
"#,
    )
    .expect("write repo castforge.toml");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let cfg_str = cfg_path.to_str().expect("utf8 cfg path");

    // 0. Auto-discovered castforge.toml with `[serve]` is refused for security with an actionable
    // error pointing to `--config` and `--no-config`.
    let discovered_out = Command::new(bin)
        .current_dir(&nested)
        .args(["serve"])
        .output()
        .expect("run castforge serve with auto-discovered [serve]");
    assert!(
        !discovered_out.status.success(),
        "auto-discovered [serve] must be rejected"
    );
    let discovered_err = String::from_utf8_lossy(&discovered_out.stderr);
    assert!(
        discovered_err.contains("[serve]")
            && discovered_err.contains("--config")
            && discovered_err.contains("--no-config"),
        "expected actionable --config/--no-config error, got:\n{discovered_err}"
    );

    // 0b. `--no-config` ignores the auto-discovered `[serve]` config cleanly.
    let mut no_cfg_child = Command::new(bin)
        .current_dir(&nested)
        .args([
            "--no-config",
            "serve",
            "--model",
            single_so.to_str().expect("utf8 single_so"),
            "--port",
            "0",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge --no-config serve");
    let stdout = no_cfg_child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let no_cfg_guard = ChildGuard(Some(no_cfg_child));
    let (st, _) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    drop(no_cfg_guard);

    // 1. Explicit `--config` multi-model repository startup from nested cwd with relative paths.
    let mut child = Command::new(bin)
        .current_dir(&nested)
        .args(["--config", cfg_str, "serve"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn explicit-config castforge serve (repo)");
    let stdout = child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let guard = ChildGuard(Some(child));

    // Unauthenticated model request is rejected (api_key_file resolved relative to root).
    let (st, _) = send_http(
        addr,
        b"GET /v2/models/arith/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 401);

    // Authenticated request succeeds.
    let (st, _) = send_http(
        addr,
        b"GET /v2/models/arith/ready HTTP/1.1\r\nHost: localhost\r\n\
          Authorization: Bearer toml-secret-key\r\n\r\n",
    );
    assert_eq!(st, 200);
    drop(guard);

    // 1b. Auth precedence: CASTFORGE_API_KEY does not union `[serve].api_key_file`.
    let mut env_auth_child = Command::new(bin)
        .current_dir(&nested)
        .env("CASTFORGE_API_KEY", "env-only-key")
        .args(["--config", cfg_str, "serve"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn explicit-config castforge serve with CASTFORGE_API_KEY");
    let stdout = env_auth_child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let env_auth_guard = ChildGuard(Some(env_auth_child));

    let (st, _) = send_http(
        addr,
        b"GET /v2/models/arith/ready HTTP/1.1\r\nHost: localhost\r\n\
          Authorization: Bearer env-only-key\r\n\r\n",
    );
    assert_eq!(st, 200);
    let (st, _) = send_http(
        addr,
        b"GET /v2/models/arith/ready HTTP/1.1\r\nHost: localhost\r\n\
          Authorization: Bearer toml-secret-key\r\n\r\n",
    );
    assert_eq!(
        st, 401,
        "CASTFORGE_API_KEY must not union [serve].api_key_file"
    );
    drop(env_auth_guard);

    // 2. Explicit CLI `--model` overrides config `model_repository` and ignores repo-only fields.
    let mut override_child = Command::new(bin)
        .current_dir(&nested)
        .args([
            "--config",
            cfg_str,
            "serve",
            "--model",
            single_so.to_str().expect("utf8 single_so"),
            "--port",
            "0",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn castforge serve --model overriding repo castforge.toml");
    let stdout = override_child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let override_guard = ChildGuard(Some(override_child));

    let (st, _) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    drop(override_guard);

    // 3. Explicit `--config` single-model startup from nested cwd with relative `model` path.
    fs::write(
        &cfg_path,
        r#"
[serve]
model = "single/libsingle.so"
host = "127.0.0.1"
port = 0
workers = 2
"#,
    )
    .expect("write single-model castforge.toml");

    let mut single_child = Command::new(bin)
        .current_dir(&nested)
        .args(["--config", cfg_str, "serve"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn explicit-config castforge serve (single model)");
    let stdout = single_child.stdout.take().expect("capture stdout");
    let mut reader = BufReader::new(stdout);
    let mut startup_line = String::new();
    reader
        .read_line(&mut startup_line)
        .expect("read startup line");
    let addr = parse_bound_addr(&startup_line);
    let single_guard = ChildGuard(Some(single_child));

    let (st, _) = send_http(
        addr,
        b"GET /v2/health/ready HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(st, 200);
    drop(single_guard);

    // 4. Invalid merged config (metrics_address without metrics_port) returns a clear error.
    let bad_out = Command::new(bin)
        .current_dir(&nested)
        .args([
            "--config",
            cfg_str,
            "serve",
            "--metrics-address",
            "127.0.0.1",
        ])
        .output()
        .expect("run castforge serve with invalid merged config");
    assert!(!bad_out.status.success());
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        stderr.contains("--metrics-address requires --metrics-port"),
        "expected clear validation error, got:\n{stderr}"
    );
}
