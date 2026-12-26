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
./scripts/check.sh --fast      # fmt, 100-column limit, zero .unwrap(), mod.rs, SHA pinning
./scripts/check.sh --full      # all --fast + tests, Clippy, Rustdoc, fuzz, HTML trace,
                               # C99/FFI/Python SDK, and optional deny, ruff/mypy, naga
./scripts/check.sh --wgsl-only # emit and validate all four WGSL shaders (requires naga)
./scripts/check.sh --full --strict                               # fail if optional tools missing
./scripts/check.sh --full --skip-deny --skip-wgsl --skip-python  # matches the CI `check` job
```

### Required Quality Gates

Every pull request is validated against strict repository checks:

1. **Formatting**: `cargo fmt --all -- --check` must pass with zero diffs.
2. **100-Column Line Limit**: Every tracked file must have a maximum line length of `<= 100`
   characters (reports all violations in one pass):
   ```sh
   git ls-files -z | xargs -0 awk '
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
5. **No-Default-Features Tests**: `cargo test --locked --no-default-features` must pass.
6. **Zero Clippy Warnings**:
   `cargo clippy --workspace --all-features --locked --all-targets -- -D warnings` must pass.
7. **Zero Rustdoc Warnings**:
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps` must pass.
8. **Workspace Test Suite**: `cargo test --workspace --all-features --locked` must pass across all
   unit, integration, negative, and scaling suites.
9. **Showcase HTML Trace Freshness**: Regenerating `examples/weight_surgery_trace.html` from
   `examples/weight_surgery.mlir` must match the tracked file with zero `diff -u` output.
10. **C99 Header Lint, C FFI & Python SDK**: `cc -fsyntax-only -Wall -Wextra -Werror -std=c99`
    on `include/castforge.h`, `cargo build --locked -p castforge-capi`, the Python FFI smoke test,
    and `python3 -m unittest discover -s bindings/python/tests -v` must pass.
11. **Advisories & License Policy (`cargo-deny`)**: `cargo deny check --all-features --locked`
    must pass against `deny.toml` (enforced in the CI `deny` job; runs in `--full` when
    `cargo-deny` is installed, warns if missing unless `--strict` is set).
12. **Python Lint, Format & Typecheck (`ruff` & `mypy`)**: Install with
    `python3 -m pip install ruff==0.17.6 mypy==2.4.1`, then run `ruff check bindings/python/`,
    `ruff format --check bindings/python/`, and
    `mypy --config-file bindings/python/pyproject.toml --strict bindings/python/` (enforced in the
    CI `python-lint` job; runs in `--full` when installed, warns if missing unless `--strict`).
13. **WGSL Shader Validation (`naga`)**: All four emitted WGSL shaders must validate cleanly with
    `naga` (enforced in the CI `wgsl-validate` job via `./scripts/check.sh --wgsl-only`; runs in
    `--full` when `naga` is installed, warns if missing unless `--strict` is set).

CI also runs a separate `coverage` job (not part of `scripts/check.sh`). To run it locally when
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
