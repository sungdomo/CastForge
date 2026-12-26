#!/bin/sh
set -eu

usage() {
  cat <<'EOF' >&2
Usage: scripts/check.sh [--fast | --full] [--skip-deny] [--skip-python]

Modes:
  --fast         Run formatting, 100-column line limit, zero-.unwrap(), mod.rs
                 hygiene, and GitHub Actions SHA-pinning checks.
  --full         Run all --fast checks plus workspace tests, Clippy, Rustdoc,
                 fuzz target checks, cargo-deny, and Python lint/format/typecheck
                 when installed (default).
  --skip-deny    Skip the cargo-deny check (e.g., when CI runs it in a separate job).
  --skip-python  Skip Python ruff/mypy checks (e.g., when CI runs them in a separate job).
EOF
}

mode="full"
skip_deny=0
skip_python=0
for arg in "$@"; do
  case "$arg" in
    --fast)
      mode="fast"
      ;;
    --full)
      mode="full"
      ;;
    --skip-deny)
      skip_deny=1
      ;;
    --skip-python)
      skip_python=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      usage
      exit 2
      ;;
  esac
done

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"

echo "==> Checking formatting (cargo fmt)"
cargo fmt --all -- --check

echo "==> Checking 100-column line length limit"
git ls-files -z | xargs -0 awk '{
  sub(/\r$/, "")
  if (length($0) > 100) {
    print FILENAME ":" FNR ":" length($0) ":" $0
    exit 1
  }
}'

echo "==> Checking zero .unwrap() in workspace src/"
unwrap_status=0
grep -rn '\.unwrap()' \
  src/ \
  crates/castforge-ir/src/ \
  crates/castforge-serving/src/ \
  crates/castforge-capi/src/ || unwrap_status=$?
if [ "$unwrap_status" -eq 0 ]; then
  echo "Found forbidden .unwrap() in workspace src/" >&2
  exit 1
elif [ "$unwrap_status" -ne 1 ]; then
  exit "$unwrap_status"
fi

echo "==> Checking mod.rs hygiene"
git ls-files -z ':(glob)**/mod.rs' | xargs -0 awk '
  BEGIN { bad = 0 }
  {
    line = $0
    sub(/\r$/, "", line)
    sub(/^[[:space:]]+/, "", line)
    if (line ~ /^\/\//) next
    sub(/^pub(\([^)]*\))?[[:space:]]+/, "", line)
    while (sub(/^(unsafe|async)[[:space:]]+/, "", line)) {}
    if (line ~ /^(fn|struct|enum|trait|const|static|type)[[:space:]]/ ||
        line ~ /^impl([[:space:]]|<)/ ||
        line ~ /^macro_rules!/ ||
        line ~ /^mod[[:space:]]+[A-Za-z0-9_]+[[:space:]]*\{/) {
      print FILENAME ":" FNR ":" $0
      bad = 1
    }
  }
  END { exit bad }
'

echo "==> Checking GitHub Actions SHA pinning"
git ls-files -z '.github/workflows/*.yml' '.github/workflows/*.yaml' | xargs -0 awk '
  BEGIN { bad = 0 }
  {
    line = $0
    sub(/\r$/, "", line)
    if (line ~ /^[[:space:]]*#/) next
    if (line ~ /^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*/) {
      val = line
      sub(/^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*/, "", val)
      sub(/[[:space:]]+#.*$/, "", val)
      sub(/[[:space:]]+$/, "", val)
      gsub(/^["'\'']|["'\'']$/, "", val)
      if (val ~ /^\.\//) next
      at = index(val, "@")
      ref = (at > 0) ? substr(val, at + 1) : ""
      if (length(ref) != 40 || ref !~ /^[0-9a-fA-F]+$/) {
        print FILENAME ":" FNR ":" $0
        bad = 1
      }
    }
  }
  END { exit bad }
'

if [ "$mode" = "fast" ]; then
  exit 0
fi

echo "==> Running tests with --no-default-features"
cargo test --locked --no-default-features

echo "==> Running Clippy"
cargo clippy --workspace --all-features --locked --all-targets -- -D warnings

echo "==> Checking Rustdoc"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps

echo "==> Running workspace test suite"
cargo test --workspace --all-features --locked

echo "==> Checking fuzz target formatting"
cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check

echo "==> Checking fuzz targets compile"
cargo check --manifest-path fuzz/Cargo.toml --all-targets --locked

if [ "$skip_deny" -eq 0 ]; then
  if command -v cargo-deny >/dev/null 2>&1; then
    echo "==> Running cargo deny check"
    cargo deny check --all-features --locked
  else
    echo "WARNING: cargo-deny is not installed; skipping cargo deny check." >&2
    echo "Install with: cargo install --locked cargo-deny" >&2
  fi
fi

if [ "$skip_python" -eq 0 ]; then
  if command -v ruff >/dev/null 2>&1; then
    echo "==> Running ruff check"
    ruff check bindings/python/
    echo "==> Checking Python formatting (ruff)"
    ruff format --check bindings/python/
  else
    echo "WARNING: ruff is not installed; skipping Python lint and format checks." >&2
    echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
  fi

  if command -v mypy >/dev/null 2>&1; then
    echo "==> Running mypy typecheck"
    mypy --config-file bindings/python/pyproject.toml --strict bindings/python/
  else
    echo "WARNING: mypy is not installed; skipping Python typecheck." >&2
    echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
  fi
fi
