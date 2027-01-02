# CastForge Agent & Contributor Guide

## Workspace Crates

Defined in `Cargo.toml` (Rust edition 2024):

- `.` (`castforge`): Core compiler library, pass registry/manager, codegen backends, C FFI, and
  optional `cli` binary (default feature) plus opt-in `serving` and `gpu-wgpu` features.
- `crates/castforge-ir` (`castforge-ir`): SlotMap SSA IR, parser, `TensorStore`, and format I/O
  (`#![forbid(unsafe_code)]`).
- `crates/castforge-serving` (`castforge-serving`): Opt-in KV-cache codecs and AES-GCM/HKDF
  utilities (`#![forbid(unsafe_code)]`).
- `crates/castforge-capi` (`castforge-capi`): Standalone C-ABI shared/static library (`cdylib` /
  `staticlib`).
- Excluded from workspace: `fuzz/` (standalone `libfuzzer-sys` workspace with its own
  `fuzz/Cargo.lock`; formatted in `--fast` and compile-checked on stable Rust via
  `./scripts/check.sh --full`).

## Local Verification Commands

Run the shared check script (also invoked by `.githooks/` and `.github/workflows/ci.yml`):

```sh
# Fast pre-commit gates: root + fuzz/ fmt, 100-column line limit, zero .unwrap() in workspace
# src/, mod.rs hygiene, GitHub Actions SHA pinning, POSIX shell syntax (sh -n), workspace and
# Python version consistency (scripts/verify-release-version.sh), and optional ruff
./scripts/check.sh --fast

# Full pre-push / CI gates: all --fast checks plus --no-default-features and --default-features
# tests and Clippy (-D warnings), workspace --all-features Clippy (-D warnings), Rustdoc
# (-D warnings), workspace tests, fuzz/Cargo.toml Clippy (-D warnings), showcase HTML trace
# freshness, embedded trace JS syntax check, C99 header lint, C FFI build (shared/static +
# pkg-config), Python SDK tests, and optional node, cargo-deny, pkg-config, mypy,
# shellcheck/actionlint, and naga WGSL validation
./scripts/check.sh --full

# Fail if optional tools (node, cargo-deny, pkg-config, ruff, mypy, shellcheck, actionlint, naga)
# are missing (also works with --fast for ruff)
./scripts/check.sh --full --strict

# Run only the four WGSL shader emission and naga validation checks (requires naga)
./scripts/check.sh --wgsl-only

# Run individual CI lanes locally (matching the parallel jobs in .github/workflows/ci.yml):
# - static-checks job (includes scripts/verify-release-version.sh):
./scripts/check.sh --fast
# - rust-workspace job (Clippy, Rustdoc, --all-features tests, showcase trace HTML/JS):
./scripts/check.sh --rust-workspace --strict
# - rust-no-default-features job:
./scripts/check.sh --no-default-features
# - rust-default-features job:
./scripts/check.sh --default-features
# - fuzz-check job:
./scripts/check.sh --fuzz-only
# - capi-python job (pass --skip-python-tests when verify_python_wheel.sh runs next):
./scripts/check.sh --capi-python --strict --skip-python-tests
CASTFORGE_LIB_PATH=target/debug/libcastforge.so ./scripts/verify_python_wheel.sh --with-numpy

# Build C-ABI library and verify Python wheel packaging in a clean venv (+ strict NumPy pass)
# Pass --auditwheel (requires auditwheel==6.8.2 & patchelf==0.19.3.0) to match CI & release repair
cargo build --locked -p castforge-capi
CASTFORGE_LIB_PATH=target/debug/libcastforge.so ./scripts/verify_python_wheel.sh --with-numpy
CASTFORGE_LIB_PATH=target/debug/libcastforge.so \
  ./scripts/verify_python_wheel.sh --auditwheel --with-numpy --wheel-dir wheelhouse

# Direct local tests/Clippy for default features, --no-default-features, and fuzz targets
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --no-default-features --locked --all-targets -- -D warnings
cargo clippy --manifest-path fuzz/Cargo.toml --all-targets --locked -- -D warnings
```

Enable the tracked Git hooks once per clone:

```sh
git config core.hooksPath .githooks
```

- `.githooks/pre-commit` runs `./scripts/check.sh --fast`.
- `.githooks/pre-push` runs `./scripts/check.sh --full`.

**Vulkan Prerequisite (`gpu-wgpu`)**: `--all-features` checks (including
`./scripts/check.sh --full`) enable the `gpu-wgpu` feature and require a Vulkan adapter. Any
Vulkan driver works; on headless Linux without a hardware GPU, Mesa Lavapipe satisfies the
requirement (Debian/Ubuntu):

```sh
sudo apt-get update && sudo apt-get install -y --no-install-recommends mesa-vulkan-drivers
```

### Optional Tools & Separate CI Jobs (`node`, `cargo-deny`, `naga`)

- **`node` (`rust-workspace` job)**: `./scripts/check.sh --full` and `--rust-workspace` extract the
  single embedded `<script>` block from the generated `examples/weight_surgery_trace.html` and run
  `node --check` when `node` is installed, warn if it is missing, and fail when `--strict` is set.
  CI passes `--strict` to the `rust-workspace` job using the runner's preinstalled `node` binary.
- **`cargo-deny` (`deny` job)**: CI runs `cargo deny --all-features --locked check` against
  `deny.toml`. `./scripts/check.sh --full` runs it automatically when `cargo-deny` is installed,
  warns if it is missing, and fails when `--strict` is set.
- **`naga` (`wgsl-validate` job)**: CI installs `naga-cli` via
  `cargo install --locked --version =31.0.1 naga-cli` and runs `./scripts/check.sh --wgsl-only`.
  `./scripts/check.sh --full` runs the four WGSL validation checks when `naga` is installed,
  warns if it is missing, and fails when `--strict` or `--wgsl-only` is set.

### Python Static Analysis (`ruff` & `mypy`)

CI runs Python linting, formatting, and strict typechecking in the `python-lint` job against
`bindings/python/pyproject.toml`. `./scripts/check.sh --fast` (and `--full`) runs `ruff check` and
`ruff format --check` automatically when `ruff` is installed, while `./scripts/check.sh --full`
also runs `mypy` when installed. Both warn if missing (or fail when `--strict` is set) and are
skipped in both modes when `--skip-python` is passed.

Install the pinned tools:

```sh
python3 -m pip install ruff==0.17.6 mypy==2.4.1
```

To run the exact CI commands directly:

```sh
ruff check bindings/python/
ruff format --check bindings/python/
mypy --config-file bindings/python/pyproject.toml --strict bindings/python/
```

### Workflow & Shell Static Analysis (`sh -n`, `shellcheck`, `actionlint`)

CI runs POSIX shell syntax checks, `shellcheck`, and `actionlint` (with `shellcheck` on `PATH` to
lint inline `run:` blocks) in the `workflow-shell-lint` job. `./scripts/check.sh --fast` always
runs `sh -n` across `scripts/*.sh` and `.githooks/*`. `./scripts/check.sh --full` runs `shellcheck`
and `actionlint` automatically when installed, warns if either is missing (or fails with
`--strict`), and skips them when `--skip-workflow-shell` is passed.

Install the tools locally (see upstream guides for other package managers):

```sh
# Debian/Ubuntu: sudo apt-get install -y shellcheck
# Go (actionlint): go install github.com/rhysd/actionlint/cmd/actionlint@latest
```

To run the exact CI commands directly:

```sh
for script in scripts/*.sh .githooks/*; do sh -n "$script"; done
shellcheck -S style scripts/*.sh .githooks/*
actionlint
```

### Workspace Coverage (`cargo-llvm-cov`)

CI enforces a `75%` minimum workspace line coverage threshold across all features in the
`Workspace Coverage Summary` job and uploads `lcov.info` as an artifact. Because coverage runs
with `--all-features` (enabling `gpu-wgpu`), ensure a Vulkan adapter or Mesa Lavapipe is
available (see the Vulkan prerequisite above). Install the Rust coverage prerequisites once:

```sh
rustup component add llvm-tools-preview
cargo install --locked cargo-llvm-cov
```

To run the matching local coverage check with the threshold gate:

```sh
cargo llvm-cov --workspace --all-features --locked --summary-only --fail-under-lines 75
```

To also export `lcov.info` from the same instrumented test run without running tests twice:

```sh
cargo llvm-cov --no-report --workspace --all-features --locked
cargo llvm-cov report --workspace --lcov --output-path lcov.info
cargo llvm-cov report --workspace --summary-only --fail-under-lines 75
```

### Release Preflight & Dry-Run Checks

`./scripts/check.sh --fast` (also run by `.githooks/pre-commit`, `--full`, and CI's `static-checks`
job) automatically verifies workspace and Python version alignment
(`./scripts/verify-release-version.sh "v<version>"`), and CI (`.github/workflows/ci.yml`) also
verifies `manylinux` wheel repair (`./scripts/verify_python_wheel.sh --auditwheel` with pinned
`auditwheel==6.8.2` and `patchelf==0.19.3.0`) on every `main` run.

Before pushing a release tag (`vX.Y.Z`), you can also run the preflight checks locally or trigger
a read-only dry-run of `.github/workflows/release.yml`:

```sh
# Verify release tag against all workspace manifests and Python package metadata
./scripts/verify-release-version.sh v1.0.0

# Run the full workspace test suite in release mode
cargo test --locked --release --workspace --all-features

# Trigger a dry-run release workflow (runs preflight, build-release, and verify-release;
# skips publish-release and publish-pypi)
gh workflow run release.yml --ref main
# Optionally validate an explicit tag in dry-run mode (defaults to v<workspace.package.version>)
gh workflow run release.yml --ref main -f tag=v1.0.0
```

On headless Linux without a hardware GPU, ensure the Vulkan prerequisite above is satisfied first.

## Repository Coding Rules

- **100-Column Line Limit**: Every tracked file (Rust, Markdown, YAML, TOML, shell, etc.) must
  have lines `<= 100` characters (`rustfmt.toml` sets `max_width = 100`), except the generated
  `examples/weight_surgery_trace.html` snapshot (embeds raw JSON literal; excluded in
  `scripts/check.sh`).
- **Zero `.unwrap()` in Library Code**: Do not use `.unwrap()` anywhere under `src/`,
  `crates/castforge-ir/src/`, `crates/castforge-serving/src/`, or `crates/castforge-capi/src/`.
- **Module Hygiene (`mod.rs` Export-Only)**: All `mod.rs` files must contain only module
  declarations (`pub mod ...;`) and re-exports (`pub use ...;`), with no inline implementation
  logic.
- **Workflow Action SHA Pinning**: Every external `uses:` reference in `.github/workflows/*.yml`
  must be pinned to a full 40-character commit SHA with a concise inline version comment (keeping
  each line `<= 100` characters). Enforced by `./scripts/check.sh --fast` and kept current via
  `.github/dependabot.yml`.
- **Workspace & Fuzz Lints**: `redundant_imports`, `unsafe_op_in_unsafe_fn`,
  `unused_qualifications`, `clippy::allow_attributes`, `clippy::as_ptr_cast_mut`,
  `clippy::assigning_clones`, `clippy::borrow_as_ptr`, `clippy::cast_lossless`,
  `clippy::dbg_macro`, `clippy::explicit_iter_loop`, `clippy::format_push_string`,
  `clippy::if_then_some_else_none`, `clippy::manual_let_else`, `clippy::manual_midpoint`,
  `clippy::needless_continue`, `clippy::needless_pass_by_ref_mut`, `clippy::or_fun_call`,
  `clippy::ptr_as_ptr`, `clippy::ptr_cast_constness`, `clippy::redundant_clone`,
  `clippy::redundant_else`, `clippy::todo`, `clippy::unimplemented`,
  `clippy::uninlined_format_args`, `clippy::unnecessary_wraps`, `clippy::unnested_or_patterns`,
  `clippy::unused_self`, `clippy::use_self`, and `clippy::used_underscore_binding` are enabled in
  root `Cargo.toml` and `fuzz/Cargo.toml`, and treated as errors under Clippy (`-D warnings`) for
  `--no-default-features`, default features, `--all-features`, and `fuzz/`.
