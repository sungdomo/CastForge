<div align="center">

# CastForge

**Zero-C++ MLIR & StableHLO compiler and model surgery engine in pure Rust.**

[![CI][ci-badge]][ci-url]
[![Rust 2024][rust-badge]][rust-url]
[![License][license-badge]][license-url]
[![Unsafe Forbidden][safety-badge]][safety-url]

[Architecture](#architecture) · [Quick Start](#quick-start) ·
[Passes](#optimization-domains--presets) · [Backends](#formats--codegen-matrix) ·
[Benchmarks](#benchmarks--quality-gates) · [Layout](#repository-structure) ·
[Docs](#documentation)

</div>

---

**CastForge** is a self-contained AI compiler and model surgery engine written in pure Rust for
Linux hosts. It pairs an arena-allocated **MLIR / StableHLO compute graph**
(`Module`) with an on-demand **binary weight store** (`TensorStore`) so you can import models,
compose optimization pipelines, inspect transformations visually, and emit standalone CPU/GPU
kernels—without linking LLVM or C++.

## Why CastForge

- **Zero C++ / LLVM Build Tax**: Pure Rust 4-crate workspace (`castforge`, `castforge-ir`, opt-in
  `castforge-serving`, `castforge-capi`) with fast incremental builds. Optional `--jit` /
  `compile-lib` modes invoke your host `cc` or `rustc` toolchain only when requested.
- **Span-Tracked Dual-Plane IR**: Recursive-descent MLIR/StableHLO parser with source spans
  (`Module`) paired with lazy binary weight storage (`TensorStore`) and `.safetensors` indexing.
- **120 Composable Passes (`4` presets · `20` composites · `96` leaves)**: Organized across 11
  domain packages with explicit `tier` tags (`preset`, `rewrite`, `hint`, `simulation`) in
  [`config/passes.toml`](config/passes.toml) and `castforge list-passes`.
- **Real SIMD Codegen & Arena Reuse**: Multi-dtype (`f32`/`f64`/`f16`/`bf16`/int/`bool`) typed
  `LoopIR` lowering with static `cf_arena` buffer reuse, C99 & Rust AVX2/NEON/AVX-512 SIMD kernels
  (plus optional OpenMP), and `naga`-validated parallel WebGPU WGSL.
- **Symmetric Formats & FFI**: Importers and exporters for MLIR/StableHLO, ONNX (`.onnx` protobuf
  and `.onnx.json`), GGUF v2/v3, SafeTensors, and HF `config.json`, plus a panic-safe C ABI
  ([`include/castforge.h`](include/castforge.h)) and zero-dependency Python SDK
  ([`bindings/python/`](bindings/python/)).

## Architecture

```mermaid
flowchart LR
    In["Formats<br/>MLIR / ONNX / GGUF / ST"] --> IR["Dual-Plane IR<br/>(Module + TensorStore)"]
    IR --> Opt["120 Tiered Passes<br/>(O1 / O2 / O3 / Surgery)"]
    Opt --> Plan["MemoryPlan Arena<br/>+ Typed LoopIR"]
    Plan --> CPU["CPU SIMD<br/>(C99 / Rust / .so)"]
    Plan --> GPU["GPU Kernels<br/>(WGSL + Exp. CUDA/MSL/HIP/CL)"]
    Plan --> Out["Export & Viz<br/>(GGUF / HTML / DOT / Mermaid)"]
```

## Quick Start

```bash
# 1. Optimize a LLaMA Transformer block with preset O3 and verify numerical equivalence
cargo run --bin castforge -- opt examples/llama_block.mlir -p "O3" --verify-numerics

# 2. Compose stages via Unix pipes (stdin -> stdout)
cat examples/llama_block.mlir \
  | cargo run -q --bin castforge -- fuse-norm \
  | cargo run -q --bin castforge -- fuse-attention \
  | cargo run -q --bin castforge -- codegen -t rust

# 3. Run an in-process stage chain (import -> optimize -> lower -> emit code)
cargo run --bin castforge -- chain examples/llama_block.mlir \
  -s "fuse-norm | fuse-attention | schedule-loops(size=16,isa=avx2) | codegen-rust"

# 4. Auto-tune loop schedules against hardware Roofline models (h100 | a100 | m3-max)
cargo run --bin castforge -- autotune examples/llama_block.mlir -p "O3" --arch h100

# 5. Export an optimized model to GGUF v3, SafeTensors, or ONNX (.onnx / .onnx.json)
cargo run --bin castforge -- export examples/llama_block.mlir -p "O2" --format gguf -o model.gguf

# 6. Generate an interactive HTML pass timeline and memory arena debugger
cargo run --bin castforge -- viz examples/weight_surgery.mlir \
  -p "merge-weights(method=slerp,t=0.5),quantize(bits=8)" \
  --format html -o examples/weight_surgery_trace.html

# 7. Browse all 120 passes, tiers, and composite -> leaf hierarchy
cargo run --bin castforge -- list-passes --tree
```

### Shell Completion

Generate tab-completion scripts for `bash`, `zsh`, `fish`, `elvish`, or `powershell` with
`castforge generate-shell-completion <SHELL>` (alias: `castforge completions <SHELL>`):

```bash
# Bash (~/.bashrc)
eval "$(castforge generate-shell-completion bash)"

# Zsh (~/.zshrc)
eval "$(castforge generate-shell-completion zsh)"

# Fish (~/.config/fish/config.fish)
castforge generate-shell-completion fish | source

# Elvish (~/.config/elvish/rc.elv)
eval (castforge generate-shell-completion elvish | slurp)

# PowerShell ($PROFILE)
castforge generate-shell-completion powershell | Out-String | Invoke-Expression
```

### Cargo Features

| Feature Flag | Default | Description |
| :--- | :---: | :--- |
| `cli` | Yes | Enables the `castforge` CLI binary (`clap`-based runner and inspectors). |
| `--no-default-features` | — | Core library only (IR, passes, codegen, C FFI) without `clap`. |
| `serving` | No | Opt-in `castforge-serving` pure-Rust KV-cache codecs & AES-GCM/HKDF helpers. |

<details>
<summary><strong>Python SDK Example</strong></summary>

Install a release wheel with `pip install castforge`, or build locally with
`cargo build -p castforge-capi --release && pip install --no-build-isolation bindings/python`,
using [`bindings/python/`](bindings/python/):

```python
from pathlib import Path
from castforge import CastForge, TargetConfig

cf = CastForge()  # loads bundled libcastforge or CASTFORGE_LIB_PATH
mlir = Path("examples/llama_block.mlir").read_text()

optimized_mlir, telemetry = cf.optimize(mlir, pipeline="O2")
c_code = cf.compile(mlir, target="c", pipeline="O3", arch="x86_64-avx2")
report = cf.inspect(mlir, pipeline="O2")
print(f"ABI v{cf.abi_version()} | ops: {report['total_ops']} | emitted {len(c_code)} bytes")
```

</details>

<details>
<summary><strong>C / C++ Embedding Example (CMake &amp; pkg-config)</strong></summary>

Linux release archives ship a relocatable prefix layout (`bin/castforge`, `include/castforge.h`,
`include/castforge.hpp`, `lib/libcastforge.so`, `lib/libcastforge.a`,
`lib/pkgconfig/castforge.pc`, and `lib/cmake/CastForge/CastForgeConfig*.cmake`). Use
`include/castforge.h` for C99 (`examples/c_embed.c`) or the header-only C++17 RAII wrapper
`include/castforge.hpp` (`examples/cpp_embed.cpp`) for exception-safe resource cleanup. Unpack a
release tarball to any directory `PREFIX`, or stage a local prefix from source:

```bash
# Optional: build and stage a local relocatable prefix from source
cargo build --locked -p castforge-capi --release
./scripts/package-capi-prefix.sh --build-dir target/release --prefix /tmp/castforge
export PREFIX=/tmp/castforge
```

**CMake (`CMAKE_PREFIX_PATH`)**:

```cmake
cmake_minimum_required(VERSION 3.16)
project(my_app C CXX)
find_package(CastForge 1.0 REQUIRED)

add_executable(my_c_app examples/c_embed.c)
# Link shared (`CastForge::castforge`) or static (`CastForge::castforge_static`)
target_link_libraries(my_c_app PRIVATE CastForge::castforge)

add_executable(my_cpp_app examples/cpp_embed.cpp)
target_compile_features(my_cpp_app PRIVATE cxx_std_17)
target_link_libraries(my_cpp_app PRIVATE CastForge::castforge)
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PREFIX"
cmake --build build
./build/my_c_app
./build/my_cpp_app
```

**`pkg-config` (`PKG_CONFIG_PATH`)**:

```bash
PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" pkg-config --validate castforge
cc -std=c99 -Wall -Wextra -Werror examples/c_embed.c \
  $(PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" pkg-config --cflags --libs castforge) \
  -Wl,-rpath,"$PREFIX/lib" -o c_embed_pc
./c_embed_pc

c++ -std=c++17 -Wall -Wextra -Werror examples/cpp_embed.cpp \
  $(PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" pkg-config --cflags --libs castforge) \
  -Wl,-rpath,"$PREFIX/lib" -o cpp_embed_pc
./cpp_embed_pc
```

</details>

## Optimization Domains & Presets

CastForge organizes **120 passes** (`4` presets, `20` composites, `96` leaves) into 11 domain
packages. Each pass carries an explicit tier tag so metadata hints and simulations are clearly
distinguished from semantics-preserving rewrites:

- **`preset`** — Turnkey multi-stage pipelines (`O1`, `O2`, `O3`, `optimize-serving`).
- **`rewrite`** — Direct IR or weight-plane transformations (fusion, folding, lowering, surgery).
- **`hint`** — Metadata/schedule annotations consumed by downstream lowering or planners.
- **`simulation`** — Analytical or fake-quant passes that emulate behavior without native kernels.

| Domain | Key Passes | Purpose |
| :--- | :--- | :--- |
| **`canonicalize`** | `dce`, `cse`, `simplify-algebraic` | Algebraic folding, GVN/CSE, topo-sort |
| **`shapes`** | `fold-views`, `specialize-shapes` | View folding & dynamic shape binding |
| **`weights`** | `merge-weights`, `fold-weights`, `prune-weights` | LoRA, SLERP/TIES, 2:4 pruning |
| **`quantize`** | `quantize`, `lower-mixed-precision` | INT8 PTQ + F32 fake-quant simulations |
| **`fuse`** | `fuse-norm`, `fuse-attention`, `fuse-gemm` | RMSNorm, RoPE, SDPA, SwiGLU, epilogues |
| **`memory`** | `optimize-memory`, `rematerialize` | In-place buffers & checkpointing |
| **`distributed`** | `shard-distributed`, `autodiff` | Sharding hints & VJP autodiff |
| **`loops`** | `schedule-loops`, `lower-conv-to-gemm` | Tiling/unroll/SIMD knobs & conv lowering |
| **`normalize`** | `verify-ir`, `reduce-ir`, `inline-calls` | Verification, bisection, IR reducer |
| **`serving`** | `optimize-serving` | Core KV/layout passes + opt-in codecs |
| **`registry`** | `O1`, `O2`, `O3` | Turnkey optimization pipelines |

See [**`docs/PASSES.md`**](docs/PASSES.md) for the complete catalog, tiers, and CLI options.

## Formats & Codegen Matrix

| Category | Targets & Formats | Validation Status |
| :--- | :--- | :--- |
| **Model Formats** | MLIR, ONNX (`.onnx`/`.onnx.json`), GGUF, SafeTensors, HF | CI-validated |
| **CPU Codegen** | **Rust** (`scalar`/`avx2`/`avx512`/`neon`/`sve`/`rvv`), C99 | CI-validated |
| **WebGPU WGSL** | **WGSL** (O3 shaders + `wgpu` runtime, `--features gpu-wgpu`) | CI-validated |
| **GPU Source Emission** | **CUDA**, **Metal**, **HIP**, **OpenCL** | Experimental (emit-only) |
| **Visualizers** | HTML Timeline, Mermaid, DOT, JSON, Roofline & Arena Reports | CI-validated |

> **Note:** Enable `--features gpu-wgpu` to execute, verify, and benchmark `wgsl` targets via
> `castforge run --target wgsl`, `castforge bench -t wgsl`,
> `castforge autotune --bench-jit -t wgsl`, and `CastForgeSession` (`"execution_mode": "wgpu"`).
> For C and Python callers using the C ABI library, build with
> `cargo build -p castforge-capi --features gpu-wgpu`.
> Experimental GPU backends (`CUDA`, `Metal`, `HIP`, `OpenCL`) remain emit-only source generators
> without vendor SDK runtimes.

## Benchmarks & Quality Gates

Sample micro-benchmark results on `32x64x64` GEMM (x86-64 AVX2, `cargo bench`):

| Kernel Target | Latency | Throughput |
| :--- | :---: | :---: |
| **C99 SIMD** (`cf_arena` + vectorized inner loop) | `1.75 us` | `149.54 GFLOP/s` |
| **Rust SIMD** (`cf_arena` + vectorized inner loop) | `4.33 us` | `60.57 GFLOP/s` |

Reproduce locally:

```bash
cargo bench --bench compiler_bench --locked
```

**Engineering & Safety Guarantees**

- `#![forbid(unsafe_code)]` enforced on both `castforge-ir` and `castforge-serving`.
- Zero `.unwrap()` calls across library code in `src/` and `crates/*/src/`.
- Strict CI gates: `cargo fmt --check`, `cargo clippy --all-targets -D warnings`,
  `RUSTDOCFLAGS="-D warnings" cargo doc`, `cargo test` across default / `--no-default-features` /
  `--all-features`, and a 100-column line-length check across tracked files.
- 4 `libfuzzer-sys` fuzz targets in `fuzz/` covering MLIR, GGUF, ONNX, and SafeTensors parsing.

## Repository Structure

```text
CastForge/
├── src/
│   ├── ir/                # IR re-exports and facade over `castforge-ir`
│   ├── passes/            # 11 pass packages + PassRegistry, PassManager, O1/O2/O3 presets
│   ├── codegen/           # Liveness arena planner, Roofline model, interpreter, 7 backends
│   ├── cli/               # CLI parser, stage chain runner, and inspection commands
│   └── ffi.rs             # Panic-safe C ABI (`extern "C"`)
├── crates/
│   ├── castforge-ir/      # Forbids unsafe; SlotMap SSA IR, parser, TensorStore, formats
│   ├── castforge-serving/ # Forbids unsafe; opt-in KV-cache codecs & AES-GCM/HKDF utils
│   └── castforge-capi/    # Standalone C-ABI shared/static library (`cdylib` / `staticlib`)
├── include/               # C/C++ header (`castforge.h`)
├── bindings/python/       # Installable zero-dependency Python ctypes SDK (`castforge`)
├── config/                # Pass catalog (`passes.toml`) & hardware profiles (`targets.toml`)
├── docs/                  # Architecture (`DESIGN.md`) and pass reference (`PASSES.md`)
├── examples/              # Sample `.mlir` workloads and pipeline configs
├── fuzz/                  # 4 `libfuzzer-sys` fuzz targets (MLIR, GGUF, ONNX, SafeTensors)
├── tests/                 # 13 integration, CLI E2E, negative, and scaling test suites
└── benches/               # Compiler micro-benchmark suite (`compiler_bench.rs`)
```

## Documentation

- [**Architecture & Design (`docs/DESIGN.md`)**](docs/DESIGN.md) — Dual-Plane IR, static memory
  planning, polyhedral Loop IR, and backend codegen architecture.
- [**Pass Reference (`docs/PASSES.md`)**](docs/PASSES.md) — Guide to all 120 passes (`4` presets,
  `20` composites, `96` leaves), tier classifications, and options.
- [**Contributing (`CONTRIBUTING.md`)**](CONTRIBUTING.md) &
  [**Security Policy (`SECURITY.md`)**](SECURITY.md) — Development workflow, CI checks, and
  vulnerability reporting.

## License

Dual-licensed under either [**MIT**](LICENSE-MIT) or [**Apache-2.0**](LICENSE-APACHE), at your
option.

[ci-badge]: https://github.com/sungdomo/CastForge/actions/workflows/ci.yml/badge.svg
[ci-url]: https://github.com/sungdomo/CastForge/actions/workflows/ci.yml
[rust-badge]: https://img.shields.io/badge/Rust-2024-DEA584?logo=rust&logoColor=white
[rust-url]: https://www.rust-lang.org
[license-badge]: https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue
[license-url]: LICENSE-MIT
[safety-badge]: https://img.shields.io/badge/unsafe-forbidden%20(IR)-brightgreen
[safety-url]: crates/castforge-ir/src/lib.rs
