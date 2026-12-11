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
- Workspace crate split: extracted `crates/castforge-capi` (`cdylib`/`staticlib`, zero `clap`/
  `serving` dependencies) while keeping the root `castforge` crate as an `rlib` + optional `cli`
  binary.
- Configurable tensor element limit (`TensorType::max_tensor_elements` /
  `set_max_tensor_elements`), strict semantic IR verifier (`Module::verify_strict`), and
  per-pass `(pass_name, key)` option validation in `PassManager`.
- Heap-backed arena fallback (`calloc`/`free` in C, `vec!` in Rust when `arena_elems > 65_536`),
  per-op `TargetConfig` schedule isolation, and expanded N-D `Reduce`, `Scatter` update
  computation, 4D `Convolution` (strides, padding, dilation, groups), `DotGeneral`
  (`lhs_contracting_dimensions`), and N-D `reverse` lowering.
- Split monolithic `commercial_readiness_tests.rs` into domain-focused suites
  (`ffi_security_io_tests.rs`, `serving_kv_cache_tests.rs`, `serving_compiler_passes_tests.rs`),
  added per-module unit tests, live multi-shape DAG fuzzing, `deny.toml`, and `cargo-deny` CI.
- Guarded giant splat constants (`MAX_INLINE_CONST_ELEMS`) and unresolved `dense_resource<...>`
  weights across C/Rust/WGSL codegen and evaluation, added evaluator recursion depth &
  `stablehlo.while` iteration bounds, and added `parent_block`/`erase_op`, multi-block CFG
  dominance, call/op arity, and no-implicit-broadcast checks to `Module`/`verify_strict`.
- Upgraded CUDA/HIP/MSL/OpenCL/LoopIR-WGSL multi-op lowering to emit separate global-buffer
  stages with host/buffer orchestration, plus WGSL helper functions and exact `f32` literals.
- Extracted pure-IR crate `crates/castforge-ir` (`Module::strip_debug_info`, `kv_layout`, FNV-1a
  hashing) and serving runtime crate `crates/castforge-serving` with typed `ServingError` /
  `ServingResult<T>`.
- Added typed LoopIR AST (`IndexExpr`, `LoopExpr`, `LoopCond`, `ConstFillValues`, `ConstFill`,
  `LetScalar`, `SetScalar`, `If`, `Call`, `LoopKernel.is_private`), semantic
  `try_lower_to_loop_ir`, unified multi-target emitter `src/codegen/targets/loop_emit.rs`, and
  compiled LoopIR C99/Rust parity tests.
- Added `[workspace.lints]` across workspace crates, N-D `stablehlo.pad` parity across `eval`,
  C99, and Rust codegen, C-header <-> `castforge-capi` symbol drift check, structural WGSL
  checks, and deterministic mutation fuzzing for MLIR/ONNX/GGUF/SafeTensors parsers.
- Added native multi-dtype codegen (`f32`, `f64`, `f16`, `bf16`, `i8..i64`, `u8..u64`, `bool`) via
  `LoopDType` and `LoopKernel.buffer_dtypes`, strict-aliasing-safe IEEE `f16`/`bf16` helpers,
  typed C headers, and compiled `f64`/`i32`/`i64`/`f16`/`bf16`/cross-dtype `convert` parity tests.
- Enforced `#![forbid(unsafe_code)]` on `castforge-ir` and `castforge-serving`, added standalone
  `fuzz/` package (`exclude = ["fuzz"]`) with `libfuzzer-sys` targets (`parse_mlir`,
  `import_onnx`, `import_gguf`, `import_safetensors`), and added `wgsl-validate` (`naga-cli`) and
  `coverage` (`cargo-llvm-cov`) CI jobs.

### Changed
- Dropped MSVC / Windows support; CI and release packaging target Linux and macOS.
- Marked GPU/WGSL backends (`wgsl`, `cuda`, `msl`, `hip`, `opencl`) as `[experimental]` in backend
  descriptions and documentation, and aligned README/docs pass counts (`116`) and feature claims.
- Deduplicated serving CRC32 IEEE helpers (`compute_ieee_crc32` delegates to `compute_crc32_ieee`)
  and eliminated raw `module.ops.remove` calls in `src/passes/serving/` in favor of
  `remove_op_unlinked`.
- Replaced `Result<_, String>` across `castforge-serving` with typed `ServingError`, removed legacy
  `#[doc(hidden)]` pass re-exports from `castforge::ir`, and migrated serving LoopIR passes from
  string scanning to typed AST queries/rewrites.
- Replaced the line-oriented MLIR parser with a span-tracked lexer (`parser/lexer.rs`) and
  recursive-descent parser (`parser/mod.rs`), and replaced string-based `translate_c_loop_expr`
  across C99, Rust, WGSL, and GPU codegen with `loop_emit`.
- Consolidated multi-boolean fusion traversal signatures into `NormFusionOptions` /
  `GemmFusionOptions` and removed pure 1-line wrapper duplicates (`compute_ieee_crc32`,
  `rolling_hash_windows_u64`, `validate_multi_serde_group_size`) in `castforge-serving`.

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
- Fixed quote-escape handling across MLIR parser utilities (`find_top_level_colon`,
  `find_matching_delim`, `split_top_level`, `strip_line_comment`), compact single-line MLIR,
  `#loc` aliases, `{jax.arg_info = ...}` attribute stripping, and `unescape_mlir_string`.
- Fixed SafeTensors `TensorBacking::InMemory` dtype header serialization (F16/BF16/I8/F32 instead
  of hardcoding `U8`), codegen SSA/loop variable collisions, `Gather`/`Scatter` indentation under
  `-Wall -Werror`, `im2col` `x` shadowing and shape fallback, and Rust 1D conv bounds.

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
