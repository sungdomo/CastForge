//! Zero-dependency latency and heap-allocation benchmark for KServe v2 binary responses
//! (`cargo bench -p castforge-serving --bench binary_response_bench`).

use castforge_serving::{
    CASTFORGE_PLATFORM, HttpServer, HttpServerConfig, InferenceBackend, KSERVE_DATATYPE_FP32,
    ModelMetadataResponse, TensorMetadata,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

struct CountingAllocator;

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

// SAFETY: Delegates directly to `std::alloc::System` while recording allocation counts and sizes.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: Forwarded to `System::alloc` with the caller-provided layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded to `System::dealloc` with the caller-provided pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: Forwarded to `System::realloc` with the caller-provided pointer and layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn alloc_snapshot() -> (u64, u64) {
    (
        ALLOC_COUNT.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

struct BinaryBenchBackend {
    metadata: ModelMetadataResponse,
    per_sample_bytes: usize,
    native_batch: bool,
}

impl BinaryBenchBackend {
    fn new(name: &str, elems_per_sample: usize, batched: bool) -> Self {
        let shape = if batched {
            vec![-1, elems_per_sample as i64]
        } else {
            vec![elems_per_sample as i64]
        };
        Self {
            metadata: ModelMetadataResponse {
                name: name.to_string(),
                versions: vec!["1".to_string()],
                platform: CASTFORGE_PLATFORM.to_string(),
                inputs: vec![TensorMetadata {
                    name: "x".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape: if batched { vec![-1, 1] } else { vec![1] },
                }],
                outputs: vec![TensorMetadata {
                    name: "y".to_string(),
                    datatype: KSERVE_DATATYPE_FP32.to_string(),
                    shape,
                }],
            },
            per_sample_bytes: elems_per_sample * 4,
            native_batch: batched,
        }
    }
}

impl InferenceBackend for BinaryBenchBackend {
    fn metadata(&self) -> &ModelMetadataResponse {
        &self.metadata
    }

    fn infer(&self, _inputs: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
        Ok(vec![vec![0x5Au8; self.per_sample_bytes]])
    }

    fn supports_native_batching(&self) -> bool {
        self.native_batch
    }

    fn infer_batch(&self, _inputs: &[Vec<u8>], batch_size: usize) -> Result<Vec<Vec<u8>>, String> {
        Ok(vec![vec![0x5Au8; self.per_sample_bytes * batch_size]])
    }
}

fn build_binary_request(model: &str, batched: bool, accept_encoding: Option<&str>) -> Vec<u8> {
    let shape = if batched { "[1, 1]" } else { "[1]" };
    let header_json = format!(
        concat!(
            r#"{{"parameters":{{"binary_data_output":true}},"#,
            r#""inputs":[{{"name":"x","shape":{shape},"datatype":"FP32","#,
            r#""parameters":{{"binary_data_size":4}}}}]}}"#,
        ),
        shape = shape
    );
    let input_bytes = 1.0f32.to_le_bytes();
    let total_len = header_json.len() + input_bytes.len();
    let accept_hdr = accept_encoding
        .map(|enc| format!("Accept-Encoding: {enc}\r\n"))
        .unwrap_or_default();
    let mut req = format!(
        "POST /v2/models/{model}/infer HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/octet-stream\r\n\
         {accept_hdr}\
         Inference-Header-Content-Length: {}\r\n\
         Content-Length: {total_len}\r\n\
         Connection: keep-alive\r\n\r\n",
        header_json.len()
    )
    .into_bytes();
    req.extend_from_slice(header_json.as_bytes());
    req.extend_from_slice(&input_bytes);
    req
}

fn read_one_http_response(stream: &mut TcpStream, scratch: &mut Vec<u8>) -> usize {
    scratch.clear();
    let mut buf = [0u8; 64 * 1024];
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        let n = stream.read(&mut buf).expect("read response");
        assert!(n > 0, "unexpected EOF while reading response");
        scratch.extend_from_slice(&buf[..n]);

        if header_end.is_none()
            && let Some(pos) = scratch.windows(4).position(|w| w == b"\r\n\r\n")
        {
            let end = pos + 4;
            let head_str = std::str::from_utf8(&scratch[..end]).expect("utf8 headers");
            for line in head_str.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.eq_ignore_ascii_case("Content-Length")
                {
                    content_length = v.trim().parse::<usize>().expect("parse content-length");
                }
            }
            header_end = Some(end);
        }

        if let Some(end) = header_end
            && scratch.len() >= end + content_length
        {
            return content_length;
        }
    }
}

fn bench_direct(label: &str, elems: usize, iters: usize, accept_encoding: Option<&str>) {
    let backend = Arc::new(BinaryBenchBackend::new("direct_bin", elems, false));
    let config = HttpServerConfig {
        port: 0,
        workers: 2,
        max_body_bytes: 32 * 1024 * 1024,
        max_keep_alive_requests: iters + 16,
        ..HttpServerConfig::default()
    };
    let server = HttpServer::bind(config, backend).expect("bind direct server");
    let addr = server.local_addr();
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_handle = thread::spawn(move || {
        server.serve(srv_shutdown).expect("serve direct");
    });
    let req = build_binary_request("direct_bin", false, accept_encoding);

    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_nodelay(true).expect("nodelay");
    let mut scratch = Vec::with_capacity(elems * 4 + 4096);

    // Warmup
    for _ in 0..3 {
        stream.write_all(&req).expect("write warmup");
        let _ = read_one_http_response(&mut stream, &mut scratch);
    }

    let (c0, b0) = alloc_snapshot();
    let start = Instant::now();
    for _ in 0..iters {
        stream.write_all(&req).expect("write");
        let body_len = read_one_http_response(&mut stream, &mut scratch);
        std::hint::black_box(body_len);
    }
    let elapsed = start.elapsed();
    let (c1, b1) = alloc_snapshot();

    let us_per_iter = elapsed.as_secs_f64() * 1e6 / iters as f64;
    let allocs_per_iter = (c1 - c0) as f64 / iters as f64;
    let kb_per_iter = (b1 - b0) as f64 / 1024.0 / iters as f64;
    println!(
        "{label:<38} | {iters:>4} iters | {us_per_iter:>9.1} us/req | \
         {allocs_per_iter:>6.1} allocs/req | {kb_per_iter:>8.1} KiB/req"
    );

    drop(stream);
    shutdown.store(true, Ordering::Release);
    srv_handle.join().expect("join direct server");
}

fn bench_batched(
    label: &str,
    elems: usize,
    batch_size: usize,
    rounds: usize,
    accept_encoding: Option<&str>,
) {
    let backend = Arc::new(BinaryBenchBackend::new("batched_bin", elems, true));
    let config = HttpServerConfig {
        port: 0,
        workers: batch_size.max(4),
        max_body_bytes: 32 * 1024 * 1024,
        max_keep_alive_requests: rounds + 16,
        max_batch_size: Some(batch_size),
        max_batch_delay: Some(Duration::from_millis(50)),
        ..HttpServerConfig::default()
    };
    let server = HttpServer::bind(config, backend).expect("bind batched server");
    let addr = server.local_addr();
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_handle = thread::spawn(move || {
        server.serve(srv_shutdown).expect("serve batched");
    });
    let req = Arc::new(build_binary_request("batched_bin", true, accept_encoding));

    let mut streams: Vec<TcpStream> = (0..batch_size)
        .map(|_| {
            let s = TcpStream::connect(addr).expect("connect");
            s.set_nodelay(true).expect("nodelay");
            s
        })
        .collect();
    let mut scratches: Vec<Vec<u8>> = (0..batch_size)
        .map(|_| Vec::with_capacity(elems * 4 + 4096))
        .collect();

    // Warmup
    for _ in 0..2 {
        thread::scope(|s| {
            for (stream, scratch) in streams.iter_mut().zip(scratches.iter_mut()) {
                let req = Arc::clone(&req);
                s.spawn(move || {
                    stream.write_all(&req).expect("write warmup");
                    let _ = read_one_http_response(stream, scratch);
                });
            }
        });
    }

    let (c0, b0) = alloc_snapshot();
    let start = Instant::now();
    for _ in 0..rounds {
        thread::scope(|s| {
            for (stream, scratch) in streams.iter_mut().zip(scratches.iter_mut()) {
                let req = Arc::clone(&req);
                s.spawn(move || {
                    stream.write_all(&req).expect("write");
                    let body_len = read_one_http_response(stream, scratch);
                    std::hint::black_box(body_len);
                });
            }
        });
    }
    let elapsed = start.elapsed();
    let (c1, b1) = alloc_snapshot();

    let total_reqs = (rounds * batch_size) as f64;
    let us_per_batch = elapsed.as_secs_f64() * 1e6 / rounds as f64;
    let allocs_per_req = (c1 - c0) as f64 / total_reqs;
    let kb_per_req = (b1 - b0) as f64 / 1024.0 / total_reqs;
    println!(
        "{label:<38} | {rounds:>4} x {batch_size} | {us_per_batch:>9.1} us/bat | \
         {allocs_per_req:>6.1} allocs/req | {kb_per_req:>8.1} KiB/req"
    );

    drop(streams);
    shutdown.store(true, Ordering::Release);
    srv_handle.join().expect("join batched server");
}

fn main() {
    println!("==================================================================================");
    println!("CastForge KServe v2 Binary Response Benchmark (Direct & Dynamic Batching)");
    println!("==================================================================================");
    bench_direct("Direct small (4 KiB binary)", 1024, 200, None);
    bench_direct(
        "Direct small (4 KiB + gzip AE)",
        1024,
        200,
        Some("gzip, deflate"),
    );
    bench_direct("Direct large (4 MiB binary)", 1024 * 1024, 40, None);
    bench_direct(
        "Direct large (4 MiB + gzip AE)",
        1024 * 1024,
        40,
        Some("gzip, deflate"),
    );
    bench_batched("Batched small (4x 4 KiB binary)", 1024, 4, 80, None);
    bench_batched(
        "Batched small (4x 4 KiB + gzip AE)",
        1024,
        4,
        80,
        Some("gzip, deflate"),
    );
    bench_batched("Batched large (4x 2 MiB binary)", 512 * 1024, 4, 25, None);
    bench_batched(
        "Batched large (4x 2 MiB + gzip AE)",
        512 * 1024,
        4,
        25,
        Some("gzip, deflate"),
    );
}
