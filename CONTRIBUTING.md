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
./scripts/check.sh --fast   # fmt, 100-column limit, zero .unwrap()
./scripts/check.sh --full   # all --fast checks + tests, Clippy, Rustdoc, cargo-deny, ruff/mypy
```

### Required Quality Gates

Every pull request is validated against strict repository checks:

1. **Formatting**: `cargo fmt --all -- --check` must pass with zero diffs.
2. **100-Column Line Limit**: Every tracked file must have a maximum line length of `<= 100`
   characters:
   ```sh
   git ls-files -z | xargs -0 awk 'length($0) > 100 {
     print FILENAME ":" FNR ":" length($0) ":" $0; exit 1
   }'
   ```
3. **Zero `.unwrap()` in Workspace `src/`**: No `.unwrap()` calls are permitted in `src/`,
   `crates/castforge-ir/src/`, `crates/castforge-serving/src/`, or `crates/castforge-capi/src/`.
4. **No-Default-Features Tests**: `cargo test --locked --no-default-features` must pass.
5. **Zero Clippy Warnings**:
   `cargo clippy --workspace --all-features --locked --all-targets -- -D warnings` must pass.
6. **Zero Rustdoc Warnings**:
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps` must pass.
7. **Workspace Test Suite**: `cargo test --workspace --all-features --locked` must pass across all
   unit, integration, negative, and scaling suites.
8. **Advisories & License Policy** (when `cargo-deny` is installed, and enforced in CI):
   `cargo deny check --all-features --locked` must pass against `deny.toml`.
9. **Module Hygiene**: All `mod.rs` files must contain only module declarations (`pub mod ...;`)
   and re-exports (`pub use ...;`), with no inline implementation logic.
10. **Python Lint, Format & Typecheck** (when `ruff` and `mypy` are installed, and enforced in CI):
    Install with `python3 -m pip install ruff==0.17.6 mypy==2.4.1`, then run:
    ```sh
    ruff check bindings/python/
    ruff format --check bindings/python/
    mypy --config-file bindings/python/pyproject.toml --strict bindings/python/
    ```

## Adding a New Optimization Pass

1. Implement the [`Pass`](src/passes/registry/manager.rs) trait in the appropriate domain package
   under `src/passes/<package>/`.
2. Register the pass in [`config/passes.toml`](config/passes.toml) and wire its constructor in
   `src/passes/registry/leaf.rs` or `src/passes/registry/families.rs`.
3. Add numerical equivalence and round-trip tests in `tests/`.
