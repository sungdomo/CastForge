# CastForge

> **Zero-C++ MLIR & StableHLO compiler in pure Rust: 120 graph optimization, fusion, quantization,
> and weight-surgery passes with standalone CPU/GPU codegen.**

**CastForge** is a self-contained AI compiler and model surgery engine written in pure Rust. It
combines an arena-allocated **MLIR / StableHLO compute graph** (`Module`) with an on-demand
**binary weight store** (`TensorStore`), allowing you to import models, run composable
optimization pipelines, inspect transformations visually, and generate dependency-free CPU and GPU
kernels.

## Highlights

- **Zero C++ / LLVM Build Tax**: Pure Rust 4-crate workspace (`castforge`, `castforge-ir`,
  optional `castforge-serving` KV/crypto codecs via `--features serving`, `castforge-capi`) with
  fast builds; optional `--jit` / `compile-lib` invoke the host `cc`/`rustc` toolchain.
- **Span-Tracked Dual-Plane IR**: Recursive-descent MLIR/StableHLO parser with source spans
  (`Module`) paired with an on-demand binary weight store (`TensorStore`) and `.safetensors` index.
- **120 Composable Passes (`4` presets, `20` composites, `96` leaves)**: 11 domain packages
  covering algebraic simplification, shape specialization, weight merging/pruning, quantization,
  operator fusion, arena memory planning, distributed sharding hints, loop scheduling, IR
  verification, and KV-cache optimization. Passes are tagged by `tier` (`rewrite`, `hint`,
  `simulation`, `preset`) in `config/passes.toml` and `castforge list-passes`.
- **Multi-Format Importers & Exporters**: Symmetric support for **MLIR / StableHLO**, **ONNX-JSON**,
  **GGUF v2/v3**, **SafeTensors**, and **HuggingFace `config.json`**.
- **7 Unified Codegen Backends**: Multi-dtype (`f32`/`f64`/`f16`/`bf16`/integers/`bool`) typed
  `LoopIR` lowering & emission targeting **Rust**, **C99**, and experimental GPU backends
  (**WebGPU WGSL**, **NVIDIA CUDA**, **Apple Metal**, **AMD ROCm HIP**, **OpenCL**), plus C headers
  (`.h`) and shared libraries (`.so` / `.dylib`).
- **Embeddable C ABI & Python SDK**: Link directly via [`include/castforge.h`](include/castforge.h)
  or call from Python via [`bindings/python/castforge.py`](bindings/python/castforge.py).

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

# 5. Export an optimized model to GGUF v3, SafeTensors, or ONNX-JSON
cargo run --bin castforge -- export examples/llama_block.mlir -p "O2" --format gguf -o model.gguf

# 6. Generate an interactive HTML pass timeline and memory arena debugger
cargo run --bin castforge -- viz examples/weight_surgery.mlir \
  -p "merge-weights(method=slerp,t=0.5),quantize(bits=8)" \
  --format html -o examples/weight_surgery_trace.html

# 7. Browse all 120 passes, tiers, and their composite -> leaf hierarchy
cargo run --bin castforge -- list-passes --tree
```

## Optimization Domains & Presets

CastForge organizes its 120 passes into 11 domain packages plus 4 presets (`O1`, `O2`, `O3`,
`optimize-serving`). See [**`docs/PASSES.md`**](docs/PASSES.md) for the complete pass catalog,
tiers, and CLI options.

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

## Supported Formats & Codegen Targets

| Category | Supported Formats & Targets |
| :--- | :--- |
| **Model Formats** | MLIR / StableHLO, ONNX-JSON, GGUF v2/v3, SafeTensors, HF `config.json` |
| **CPU Codegen** | **Rust** (`scalar`/`avx2`/`avx512`/`neon`/`sve`/`rvv`), **C99**, `.so` |
| **GPU Codegen** | **WGSL** *(naga in CI)*; **CUDA**, **Metal**, **HIP**, **OpenCL** *(exp.)* |
| **Visualizers** | HTML Timeline Debugger, Mermaid, Graphviz DOT, JSON, Roofline & Arena Reports |

## Repository Structure

```text
CastForge/
├── src/
│   ├── ir/             # MLIR/StableHLO AST, parser/printer, TensorStore, LoopModule
│   ├── passes/         # 11 pass packages + PassRegistry, PassManager, O1/O2/O3 presets
│   ├── codegen/        # Liveness arena planner, Roofline model, interpreter, 7 backends
│   ├── cli/            # CLI parser, stage chain runner, and inspection commands
│   └── ffi.rs          # Panic-safe C ABI (`extern "C"`)
├── include/            # C/C++ header (`castforge.h`)
├── bindings/python/    # Zero-dependency Python ctypes SDK (`castforge.py`)
├── config/             # Pass catalog (`passes.toml`) & hardware profiles (`targets.toml`)
├── docs/               # Architecture (`DESIGN.md`) and pass reference (`PASSES.md`)
├── examples/           # Sample `.mlir` workloads and pipeline configs
├── crates/
│   └── castforge-capi/ # Standalone C-ABI shared/static library (`cdylib` / `staticlib`)
├── tests/              # 19 integration, CLI E2E, fuzz, negative, and scaling test suites
└── benches/            # Compiler micro-benchmark suite (`compiler_bench.rs`)
```

## Documentation

- [**Architecture & Design (`docs/DESIGN.md`)**](docs/DESIGN.md): Dual-Plane IR, static memory
  planning, polyhedral Loop IR, and backend codegen architecture.
- [**Pass Reference (`docs/PASSES.md`)**](docs/PASSES.md): Detailed guide to all 116 composite and
  leaf optimization passes.
- [**Contributing (`CONTRIBUTING.md`)**](CONTRIBUTING.md) &
  [**Security Policy (`SECURITY.md`)**](SECURITY.md).
