# CastForge Agent & Contributor Guide

## Workspace Crates

Defined in `Cargo.toml` (Rust edition 2024, MSRV 1.88):

- `.` (`castforge`): Core compiler library, pass registry/manager, codegen backends, C FFI, and
  optional `cli` binary (default feature) plus opt-in `serving` feature.
- `crates/castforge-ir` (`castforge-ir`): SlotMap SSA IR, parser, `TensorStore`, and format I/O
  (`#![forbid(unsafe_code)]`).
- `crates/castforge-serving` (`castforge-serving`): Opt-in KV-cache codecs and AES-GCM/HKDF
  utilities (`#![forbid(unsafe_code)]`).
- `crates/castforge-capi` (`castforge-capi`): Standalone C-ABI shared/static library (`cdylib` /
  `staticlib`).
- Excluded from workspace: `fuzz/` (separate `libfuzzer-sys` targets).

## Local Verification Commands

Run the shared check script (also invoked by `.githooks/` and `.github/workflows/ci.yml`):

```sh
# Fast pre-commit gates: fmt, 100-column line limit, zero .unwrap() in workspace src/
./scripts/check.sh --fast

# Full pre-push / CI gates: all --fast checks plus --no-default-features tests,
# Clippy (-D warnings), Rustdoc (-D warnings), full workspace tests, and cargo-deny
./scripts/check.sh --full
```

Enable the tracked Git hooks once per clone:

```sh
git config core.hooksPath .githooks
```

- `.githooks/pre-commit` runs `./scripts/check.sh --fast`.
- `.githooks/pre-push` runs `./scripts/check.sh --full`.

### Dependency & License Policy (`cargo-deny`)

CI runs `cargo deny check --all-features --locked` against `deny.toml` in the `deny` job.
`./scripts/check.sh --full` runs it automatically when `cargo-deny` is installed, and prints a
warning if it is missing. To run it directly:

```sh
cargo deny check --all-features --locked
```

## Repository Coding Rules

- **100-Column Line Limit**: Every tracked file (Rust, Markdown, YAML, TOML, shell, etc.) must
  have lines `<= 100` characters (`rustfmt.toml` sets `max_width = 100`).
- **Zero `.unwrap()` in Library Code**: Do not use `.unwrap()` anywhere under `src/`,
  `crates/castforge-ir/src/`, `crates/castforge-serving/src/`, or `crates/castforge-capi/src/`.
- **Module Hygiene (`mod.rs` Export-Only)**: All `mod.rs` files must contain only module
  declarations (`pub mod ...;`) and re-exports (`pub use ...;`), with no inline implementation
  logic.
- **Workspace Lints**: `unsafe_op_in_unsafe_fn`, `clippy::dbg_macro`, `clippy::redundant_clone`,
  `clippy::todo`, and `clippy::unimplemented` are enabled at workspace level and treated as errors
  under Clippy (`-D warnings`).

## MSRV Verification (Rust 1.88.0)

All workspace crates declare `rust-version = "1.88"`. Install Rust `1.88.0` once and run both
MSRV check commands locally before opening a pull request:

```sh
rustup toolchain install 1.88.0 --profile minimal
cargo +1.88.0 check --locked --no-default-features
cargo +1.88.0 check --workspace --all-features --all-targets --locked
```
