# CastForge Fuzzing & Miri Verification

The `fuzz/` package is excluded from the main stable workspace (`exclude = ["fuzz"]`) so
standard stable `cargo test --workspace --locked` builds stay dependency-minimal.

## Continuous Fuzzing (`cargo-fuzz`, requires nightly)

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run parse_mlir
cargo +nightly fuzz run import_onnx
cargo +nightly fuzz run import_gguf
cargo +nightly fuzz run import_safetensors
```

## Miri Checks on FFI Boundaries

`castforge-ir` and `castforge-serving` enforce `#![forbid(unsafe_code)]`. All `unsafe` blocks in
the runtime live in `src/ffi.rs` and `crates/castforge-capi/src/lib.rs`, which can be audited
with Miri:

```bash
cargo +nightly miri test --lib ffi::tests
```
