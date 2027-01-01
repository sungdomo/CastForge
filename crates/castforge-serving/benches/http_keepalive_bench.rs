//! Benchmark for HTTP/1.1 keep-alive follow-up latency and idle parker CPU usage.

use castforge_serving::{
    HttpServer, HttpServerConfig, InferenceBackend, KSERVE_DATATYPE_FP32, ModelMetadataResponse,
    TensorMetadata,
};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

struct EchoBackend {
    metadata: ModelMetadataResponse,
}

impl EchoBackend {
    fn new() -> Self {
        Self {
            metadata: ModelMetadataResponse {
                name: "echo".to_string(),
                versions: vec!["1".to_string()],
                platform: "castforge".to_string(),
                inputs: vec![TensorMetadata {
                    name: "x".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![1],
                }],
                outputs: vec![TensorMetadata {
                    name: "y".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: vec![1],
                }],
            },
        }
    }
}

impl InferenceBackend for EchoBackend {
    fn metadata(&self) -> &ModelMetadataResponse {
        &self.metadata
    }

    fn infer(&self, inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
        Ok(inputs.to_vec())
    }
}

fn read_http_response(stream: &mut TcpStream, buf: &mut Vec<u8>) {
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(hdr_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let body_start = hdr_end + 4;
            let header_str = std::str::from_utf8(&buf[..hdr_end]).expect("utf8 headers");
            let content_len = header_str
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    if k.eq_ignore_ascii_case("content-length") {
                        v.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            if buf.len() >= body_start + content_len {
                buf.drain(..body_start + content_len);
                return;
            }
        }
        let n = stream.read(&mut chunk).expect("read response");
        assert!(n > 0, "unexpected EOF while reading response");
        buf.extend_from_slice(&chunk[..n]);
    }
}

#[cfg(target_os = "linux")]
#[derive(Default, Clone, Copy)]
struct IdleThreadStats {
    cpu_ticks: u64,
    voluntary_ctxt_switches: u64,
    nonvoluntary_ctxt_switches: u64,
}

#[cfg(target_os = "linux")]
fn read_idle_thread_stats() -> Option<IdleThreadStats> {
    let tasks = std::fs::read_dir("/proc/self/task").ok()?;
    let mut total = IdleThreadStats::default();
    let mut found = false;
    for entry in tasks.flatten() {
        let tid_path = entry.path();
        let Ok(comm) = std::fs::read_to_string(tid_path.join("comm")) else {
            continue;
        };
        let name = comm.trim();
        // Linux truncates /proc/<pid>/task/<tid>/comm to 15 bytes:
        // "castforge-http-idle", "castforge-http-accept", and "castforge-http-overload"
        // all appear as "castforge-http-". While idle, accept and overload threads sleep
        // indefinitely so any activity delta comes from the idle parker thread.
        if name != "castforge-http-" && name != "castforge-http-idle" {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(tid_path.join("stat")) else {
            continue;
        };
        let Some((_, after_comm)) = stat.rsplit_once(')') else {
            continue;
        };
        let fields: Vec<&str> = after_comm.split_whitespace().collect();
        // Fields after comm: state(0), ppid(1), ..., utime(11), stime(12).
        let utime: u64 = fields.get(11).and_then(|s| s.parse().ok()).unwrap_or(0);
        let stime: u64 = fields.get(12).and_then(|s| s.parse().ok()).unwrap_or(0);

        let Ok(status) = std::fs::read_to_string(tid_path.join("status")) else {
            continue;
        };
        let mut vol = 0u64;
        let mut nonvol = 0u64;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("voluntary_ctxt_switches:") {
                vol = rest.trim().parse().unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("nonvoluntary_ctxt_switches:") {
                nonvol = rest.trim().parse().unwrap_or(0);
            }
        }
        total.cpu_ticks = total.cpu_ticks.saturating_add(utime.saturating_add(stime));
        total.voluntary_ctxt_switches = total.voluntary_ctxt_switches.saturating_add(vol);
        total.nonvoluntary_ctxt_switches = total.nonvoluntary_ctxt_switches.saturating_add(nonvol);
        found = true;
    }
    found.then_some(total)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    println!("============================================================================");
    println!("CastForge HTTP Keep-Alive & Idle Parker Benchmark");
    println!("============================================================================");

    let config = HttpServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        workers: 2,
        keep_alive_timeout: Some(Duration::from_secs(30)),
        max_keep_alive_requests: 1000,
        max_idle_connections: 128,
        ..HttpServerConfig::default()
    };
    let server = HttpServer::bind(config, Arc::new(EchoBackend::new())).expect("bind server");
    let addr = server.local_addr();
    let shutdown = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&shutdown);
    let handle = thread::spawn(move || server.serve(stop));

    // 1. Follow-up request latency on a parked keep-alive socket.
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_nodelay(true).expect("nodelay");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    let req = b"GET /v2/health/live HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let mut rx_buf = Vec::new();

    // Warmup request so the socket is established and parked.
    stream.write_all(req).expect("write warmup");
    read_http_response(&mut stream, &mut rx_buf);

    let iters = 100usize;
    let mut latencies_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        // Pause briefly so the worker hands the socket to the idle parker before next request.
        thread::sleep(Duration::from_millis(5));
        let start = Instant::now();
        stream.write_all(req).expect("write followup");
        read_http_response(&mut stream, &mut rx_buf);
        latencies_us.push(start.elapsed().as_secs_f64() * 1e6);
    }
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let mean_us = latencies_us.iter().sum::<f64>() / (latencies_us.len() as f64);
    println!(
        "1. Parked keep-alive follow-up ({iters} iters): mean={mean_us:.1} us | \
         p50={:.1} us | p95={:.1} us | p99={:.1} us",
        percentile(&latencies_us, 0.50),
        percentile(&latencies_us, 0.95),
        percentile(&latencies_us, 0.99),
    );
    drop(stream);

    // 2. Idle parker overhead with 64 parked keep-alive sockets for 500ms.
    let idle_count = 64usize;
    let mut idle_clients = Vec::with_capacity(idle_count);
    for _ in 0..idle_count {
        let mut s = TcpStream::connect(addr).expect("connect idle");
        s.set_nodelay(true).expect("nodelay");
        s.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        s.write_all(req).expect("write idle warmup");
        let mut buf = Vec::new();
        read_http_response(&mut s, &mut buf);
        idle_clients.push(s);
    }
    // Wait briefly so all 64 sockets are parked in the idle parker.
    thread::sleep(Duration::from_millis(30));

    #[cfg(target_os = "linux")]
    let before_stats = read_idle_thread_stats();
    let idle_window = Duration::from_millis(500);
    thread::sleep(idle_window);
    #[cfg(target_os = "linux")]
    let after_stats = read_idle_thread_stats();

    #[cfg(target_os = "linux")]
    if let (Some(b), Some(a)) = (before_stats, after_stats) {
        let cpu_delta = a.cpu_ticks.saturating_sub(b.cpu_ticks);
        let vol_delta = a
            .voluntary_ctxt_switches
            .saturating_sub(b.voluntary_ctxt_switches);
        let nonvol_delta = a
            .nonvoluntary_ctxt_switches
            .saturating_sub(b.nonvoluntary_ctxt_switches);
        println!(
            "2. Idle parker ({idle_count} sockets, 500ms idle): \
             voluntary_ctxt_switches={vol_delta} | nonvoluntary_ctxt_switches={nonvol_delta} | \
             cpu_ticks={cpu_delta}"
        );
    }

    drop(idle_clients);
    shutdown.store(true, Ordering::Release);
    handle.join().expect("join server").expect("clean exit");
}
