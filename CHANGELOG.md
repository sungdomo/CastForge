# Changelog

All notable changes to **CastForge** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `cli` and `serving` Cargo feature gates, `rust-toolchain.toml` (`stable`), `rust-version`
  (`1.88`), and Linux + macOS smoke verification in `.github/workflows/ci.yml`.
- End-to-end CLI Quick Start and negative test suite (`tests/cli_e2e_tests.rs`), plus catalog /
  registry / `docs/PASSES.md` parity checks and compiled C/Rust numerical verification tests.
- `Module::build_use_map`, `Module::batch_replace_uses`, `Module::audit_orphans`, and duplicate
  block/op verification checks in `Module::verify`.
- `castforge_abi_version()` in C FFI, strict `CodegenTarget::try_parse`, and atomic CLI file
  writes (`atomic_write_bytes`).
- Standard RustCrypto (`aes-gcm`, `hkdf`, `sha2`, `subtle`) authenticated encryption, per-tenant
  key derivation, and constant-time HMAC-authenticated session API-key checks.

### Changed
- Dropped MSVC / Windows support; CI and release packaging target Linux and macOS.
- Marked GPU/WGSL backends (`wgsl`, `cuda`, `msl`, `hip`, `opencl`) as `[experimental]` in backend
  descriptions and documentation, and aligned README/docs pass counts (`116`) and feature claims.
- Deduplicated serving CRC32 IEEE helpers (`compute_ieee_crc32` delegates to `compute_crc32_ieee`)
  and eliminated raw `module.ops.remove` calls in `src/passes/serving/` in favor of
  `remove_op_unlinked`.

### Fixed
- Fixed IR purity/terminator modeling (`Operation::is_terminator`, `Module::is_op_pure`),
  multi-block parser/printer round-trips, cross-block GVN isolation, and `stablehlo.while` LICM.
- Fixed NaN/Inf mismatch detection in `compare_output_tensors` and autotuner ranking,
  masked `castforge.fused_attention` and `fused_qmatmul` epilogues across C/Rust/WGSL, 4D conv
  batch evaluation, `RotateHadamardPass` paired activation rotation, and OpenMP `collapse(2)`.
- Replaced raw byte-width `TensorStore::decode_raw_bytes_to_f32` guesses with explicit dtype
  dispatch and strict SafeTensors dtype validation.
- Escaped and validated untrusted IR attributes (`profile_label`, `fused_loop_chain` step specs,
  codegen/LoopIR comments, and `</script>` in HTML visualization frames).
- Hardened JIT/shared-library compilation with private secure temp directories (`0700`) and
  process timeouts.

## [1.0.0] - 2026-10-31

### Added
- **Zero-C++ MLIR & StableHLO Arena Engine (`src/ir/`)**:
  - SlotMap-backed IR (`Module`, `Region`, `Block`, `Operation`, `Value`) with generic MLIR and
    StableHLO pretty-syntax parsing and deterministic round-trip printing.
  - Binary Weight Plane (`TensorStore`) supporting `F32`, `F16`, `BF16`, `I8`/`U8`, uniform
    quantized types (`!quant.uniform`), and lazy `ExternalFile` `.safetensors` indexing.
  - Symmetric model importers and exporters for **ONNX-JSON**, **GGUF v2/v3**, **SafeTensors**,
    and **HuggingFace `config.json`** (`Llama`, `Mistral`, `Qwen2`, `Gemma`, `GPT-2`).
- **97 Composable Optimization & Surgery Passes (`src/passes/`)**:
  - Organized into 9 domain packages (`canonicalize`, `shapes`, `weights`, `quantize`, `fuse`,
    `memory`, `distributed`, `loops`, `normalize`) plus declarative `config/passes.toml` catalog.
  - Built-in optimization presets (`O1`, `O2`, `O3`, `llm-opt`) and structured per-pass JSON
    telemetry (`PassManager::run_with_telemetry`).
- **Polyhedral Loop IR & 6 Code Generation Backends (`src/codegen/`)**:
  - Liveness-based greedy interval coloring arena planner and in-place bufferizer.
  - Standalone code generation for **Rust** (scalar + AVX2/NEON/AVX-512), **C99**, **WGSL**,
    **CUDA**, **Metal**, and **NVIDIA PTX**, plus native JIT compilation (`rustc`/`cc`) and an
    in-memory StableHLO + Loop IR reference interpreter.
- **C Foreign Function Interface (`src/ffi.rs`, `include/castforge.h`) & Python SDK**:
  - Panic-safe `extern "C"` ABI (`castforge_optimize_mlir`, `castforge_compile_mlir`) and
    zero-dependency Python `ctypes` wrapper (`bindings/python/castforge.py`).
