# Contributing to CastForge

Thank you for your interest in contributing to **CastForge**!

## Code Quality & CI Requirements

### Local Git Hooks & Check Script

Enable the tracked Git hooks once after cloning:

```sh
git config core.hooksPath .githooks
```

- `.githooks/pre-commit` runs `./scripts/check.sh --fast` on every commit.
- `.githooks/pre-push` runs `./scripts/check.sh --full` before pushing.

You can also run the shared check script manually at any time:

```sh
./scripts/check.sh --fast      # root + fuzz fmt, 100-col limit, zero .unwrap(), mod.rs,
                               # SHA pin, sh -n, version consistency, and optional ruff
./scripts/check.sh --full      # all --fast + tests, Clippy, Rustdoc, fuzz Clippy, HTML/JS trace,
                               # C99/FFI/Python SDK, and optional node, deny, pkg-config,
                               # mypy, shellcheck/actionlint, naga
./scripts/check.sh --wgsl-only # emit and validate all four WGSL shaders (requires naga)
./scripts/check.sh --full --strict  # fail if optional tools are missing (also works with --fast)
# Run individual CI lanes locally:
./scripts/check.sh --rust-workspace --strict
./scripts/check.sh --no-default-features
./scripts/check.sh --default-features
./scripts/check.sh --fuzz-only
./scripts/check.sh --capi-python --strict --skip-python-tests
# Pass --auditwheel (requires auditwheel & patchelf) and --with-numpy for full CI parity
CASTFORGE_LIB_PATH=target/debug/libcastforge.so \
  ./scripts/verify_python_wheel.sh --auditwheel --with-numpy
```

**Vulkan Prerequisite (`gpu-wgpu`)**: `./scripts/check.sh --full` and other `--all-features`
commands enable the `gpu-wgpu` feature and require a Vulkan adapter. Any Vulkan driver works; on
headless Linux systems without a hardware GPU, Mesa Lavapipe satisfies the requirement
(Debian/Ubuntu):

```sh
sudo apt-get update && sudo apt-get install -y --no-install-recommends mesa-vulkan-drivers
```

### Required Quality Gates

Every pull request is validated against strict repository checks:

1. **Formatting**: `cargo fmt --all -- --check` must pass with zero diffs.
2. **100-Column Line Limit**: Every tracked file must have a maximum line length of `<= 100`
   characters, except the generated `examples/weight_surgery_trace.html` snapshot (reports all
   violations in one pass):
   ```sh
   git ls-files -z -- . ':(exclude)examples/weight_surgery_trace.html' | xargs -0 awk '
     BEGIN { bad = 0 }
     {
       sub(/\r$/, "")
       if (length($0) > 100) {
         print FILENAME ":" FNR ":" length($0) ":" $0
         bad = 1
       }
     }
     END { exit bad }
   '
   ```
3. **Zero `.unwrap()` in Workspace `src/`**: No `.unwrap()` calls are permitted in `src/`,
   `crates/castforge-ir/src/`, `crates/castforge-serving/src/`, or `crates/castforge-capi/src/`.
4. **Module Hygiene**: All `mod.rs` files must contain only module declarations (`pub mod ...;`)
   and re-exports (`pub use ...;`), with no inline implementation logic.
5. **GitHub Actions SHA Pinning**: Every external `uses:` reference in `.github/workflows/*.yml`
   and `.github/workflows/*.yaml` must be pinned to a full 40-character hexadecimal commit SHA
   (local `./` actions are allowed).
6. **No-Default-Features Tests & Clippy**: `cargo test --locked --no-default-features` and
   `cargo clippy --no-default-features --locked --all-targets -- -D warnings` must pass.
7. **Default-Features Tests & Clippy**: `cargo test --locked` and
   `cargo clippy --locked --all-targets -- -D warnings` must pass (enforced in the CI
   `rust-default-features` job via `./scripts/check.sh --default-features`).
8. **Zero Clippy Warnings**:
   `cargo clippy --workspace --all-features --locked --all-targets -- -D warnings` must pass.
9. **Zero Rustdoc Warnings**:
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps` must pass.
10. **Workspace Test Suite**: `cargo test --workspace --all-features --locked` must pass across all
    unit, integration, negative, and scaling suites (enables `gpu-wgpu`, which requires a Vulkan
    adapter or Mesa Lavapipe on systems without a hardware GPU).
11. **Fuzz Target Formatting & Clippy Checks**: `fuzz/Cargo.toml` (a standalone excluded workspace
    mirroring root `[workspace.lints]`) must pass
    `cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check` (run in `--fast` and `--full`) and
    `cargo clippy --manifest-path fuzz/Cargo.toml --all-targets --locked -- -D warnings` (run in
    `--full` and `--fuzz-only`).
12. **Showcase HTML Trace Freshness & Embedded JS Syntax**: Regenerating
    `examples/weight_surgery_trace.html` from `examples/weight_surgery.mlir` must match the tracked
    file with zero `diff -u` output, and its single embedded `<script>` block must pass
    `node --check` (warns locally if `node` is missing; enforced via `--strict` in CI).
13. **C99 Header Lint, C FFI (Shared/Static + `pkg-config` + CMake), C99 Example & Python SDK**:
    `cc -fsyntax-only -Wall -Wextra -Werror -std=c99` on `include/castforge.h`,
    `cargo build --locked -p castforge-capi`, compiling and running `examples/c_embed.c` linked
    dynamically (`-lcastforge`) and statically (`libcastforge.a -lpthread -ldl -lm`), staging and
    relocating a prefix via `scripts/package-capi-prefix.sh` to verify `pkg-config` and CMake
    (`CastForge::castforge` and `CastForge::castforge_static`) consumers (warns locally if missing;
    fails under `--strict` or `CI`), the Python FFI smoke test, and
    `python3 -m unittest discover -s bindings/python/tests -v` must pass.
14. **Python Wheel Packaging Verification**:
    `CASTFORGE_LIB_PATH=target/debug/libcastforge.so ./scripts/verify_python_wheel.sh` with
    `--auditwheel --with-numpy` must build, repair (manylinux via `auditwheel` & `patchelf`),
    install, and test the Python wheel in a clean `--no-deps` virtual environment followed by a
    strict NumPy pass with zero skipped tests (enforced in the CI `capi-python` job after
    `./scripts/check.sh --capi-python --strict --skip-python-tests`; omit `--auditwheel` locally
    if `auditwheel`/`patchelf` are not installed).
15. **Advisories & License Policy (`cargo-deny`)**: `cargo deny --all-features --locked check`
    must pass against `deny.toml` (enforced in the CI `deny` job; runs in `--full` when
    `cargo-deny` is installed, warns if missing unless `--strict` is set).
16. **Python Lint, Format & Typecheck (`ruff` & `mypy`)**: Install with
    `python3 -m pip install ruff==0.17.6 mypy==2.4.1`, then run `ruff check bindings/python/`,
    `ruff format --check bindings/python/`, and
    `mypy --config-file bindings/python/pyproject.toml --strict bindings/python/` (enforced in the
    CI `python-lint` job; `ruff` runs in `--fast` and `--full` while `mypy` runs in `--full` when
    installed, warning if missing unless `--strict` is set, and skipped in both modes via
    `--skip-python`).
17. **WGSL Shader Validation (`naga`)**: Install with
    `cargo install --locked --version =31.0.1 naga-cli`; all four emitted WGSL shaders must
    validate cleanly with `naga` (enforced in the CI `wgsl-validate` job via
    `./scripts/check.sh --wgsl-only`; runs in `--full` when `naga` is installed, warns if missing
    unless `--strict` is set).
18. **Workflow & Shell Linting (`sh -n`, `shellcheck`, `actionlint`)**: All tracked POSIX scripts
    (`scripts/*.sh` and `.githooks/*`) must pass `sh -n` (run unconditionally in `--fast`) and
    `shellcheck -S style scripts/*.sh .githooks/*`, and all `.github/workflows/*.yml` files must
    pass `actionlint` with `shellcheck` on `PATH` (enforced in the CI `workflow-shell-lint` job;
    runs in `--full` when installed, warns if missing unless `--strict` is set, and skipped via
    `--skip-workflow-shell`). Install on Debian/Ubuntu with `sudo apt-get install -y shellcheck`
    and `go install github.com/rhysd/actionlint/cmd/actionlint@latest`.
19. **Workspace & Python Version Consistency**: `./scripts/verify-release-version.sh "v<version>"`
    must pass so root `Cargo.toml` (`[workspace.package].version`), all workspace member crates,
    internal workspace dependency pins, and `bindings/python/pyproject.toml` (`[project].version`)
    stay aligned (requires Python 3.11+ stdlib `tomllib`; runs unconditionally in `--fast`,
    `--full`, Git hooks, and CI's `static-checks` job, even when `--skip-python` is passed).

CI also runs a separate `coverage` job (not part of `scripts/check.sh`). Because it runs with
`--all-features` (enabling `gpu-wgpu`), it also requires a Vulkan adapter or Mesa Lavapipe on
systems without a hardware GPU (see the Vulkan prerequisite above). To run it locally when
`cargo-llvm-cov` and `llvm-tools-preview` are installed:

```sh
cargo llvm-cov --workspace --all-features --locked --summary-only --fail-under-lines 75
```

## Adding a New Optimization Pass

1. Implement the [`Pass`](src/passes/registry/manager.rs) trait in the appropriate domain package
   under `src/passes/<package>/`.
2. Register the pass in [`config/passes.toml`](config/passes.toml) and wire its constructor in
   `src/passes/registry/leaf.rs` or `src/passes/registry/families.rs`.
3. Add numerical equivalence and round-trip tests in `tests/`.
