#!/bin/sh
set -eu

usage() {
  cat <<'EOF' >&2
Usage: scripts/verify_python_wheel.sh [--auditwheel] [--with-numpy] [--numpy-spec SPEC]
                                      [--wheel-dir DIR | DIR]

Build the CastForge Python wheel via bindings/python/_build_backend.py, optionally
repair it with auditwheel, install it into a clean temporary virtual environment,
verify bundled libcastforge.so loading with CASTFORGE_LIB_PATH unset from outside
the repository, run a smoke check, and execute bindings/python/tests.

Options:
      --auditwheel       Repair the built wheel with `auditwheel repair` first.
      --with-numpy       Run a second test pass with NumPy installed (0 skips allowed).
      --numpy-spec SPEC  Pip requirement for --with-numpy (default: numpy==2.2.4).
  -w, --wheel-dir DIR    Copy the verified .whl file into DIR (created if needed).
      --output-dir DIR   Alias for --wheel-dir.
  -h, --help             Show this help message.

Environment:
  CASTFORGE_LIB_PATH         Optional path to libcastforge.so to bundle.
  CASTFORGE_WHEEL_PLAT_NAME  Optional platform tag override (e.g. linux_x86_64).
EOF
}

wheel_dir=""
use_auditwheel=0
with_numpy=0
numpy_spec="numpy==2.2.4"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --auditwheel)
      use_auditwheel=1
      shift
      ;;
    --with-numpy)
      with_numpy=1
      shift
      ;;
    --numpy-spec)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "Missing value for $1" >&2
        usage
        exit 2
      fi
      numpy_spec="$2"
      shift 2
      ;;
    -w|--wheel-dir|--output-dir)
      if [ "$#" -lt 2 ]; then
        echo "Missing value for $1" >&2
        usage
        exit 2
      fi
      wheel_dir="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
    *)
      if [ -n "$wheel_dir" ]; then
        echo "Unexpected extra argument: $1" >&2
        usage
        exit 2
      fi
      wheel_dir="$1"
      shift
      ;;
  esac
done

orig_pwd=$(pwd)
repo_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)

resolve_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$orig_pwd" "$1" ;;
  esac
}

if [ -n "${CASTFORGE_LIB_PATH:-}" ]; then
  lib_path=$(resolve_path "$CASTFORGE_LIB_PATH")
  if [ ! -f "$lib_path" ]; then
    echo "CASTFORGE_LIB_PATH does not exist: $lib_path" >&2
    exit 1
  fi
  export CASTFORGE_LIB_PATH="$lib_path"
fi

if [ -n "$wheel_dir" ]; then
  wheel_dir=$(resolve_path "$wheel_dir")
fi

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/castforge-wheel-verify.XXXXXX")
cleanup() {
  rm -rf "$tmp_dir"
}
trap cleanup EXIT INT TERM

build_dir="$tmp_dir/wheelhouse"
venv_dir="$tmp_dir/venv"
mkdir -p "$build_dir"

echo "==> Building Python wheel from bindings/python"
python3 -m pip wheel --no-build-isolation --no-deps \
  "$repo_root/bindings/python" -w "$build_dir"

wheel_path=""
wheel_count=0
for whl in "$build_dir"/*.whl; do
  if [ -f "$whl" ]; then
    wheel_path="$whl"
    wheel_count=$((wheel_count + 1))
  fi
done

if [ "$wheel_count" -ne 1 ]; then
  echo "Expected exactly 1 wheel in $build_dir, found $wheel_count" >&2
  exit 1
fi

if [ "$use_auditwheel" -eq 1 ]; then
  if ! command -v auditwheel >/dev/null 2>&1; then
    echo "auditwheel is required when --auditwheel is set" >&2
    exit 1
  fi
  repair_dir="$tmp_dir/repaired"
  mkdir -p "$repair_dir"
  echo "==> Repairing $(basename "$wheel_path") with auditwheel"
  auditwheel repair -w "$repair_dir" "$wheel_path"

  repaired_path=""
  repaired_count=0
  for whl in "$repair_dir"/*.whl; do
    if [ -f "$whl" ]; then
      repaired_path="$whl"
      repaired_count=$((repaired_count + 1))
    fi
  done

  if [ "$repaired_count" -ne 1 ]; then
    echo "Expected exactly 1 repaired wheel in $repair_dir, found $repaired_count" >&2
    exit 1
  fi

  repaired_name=$(basename "$repaired_path")
  case "$repaired_name" in
    *-linux_*.whl)
      echo "auditwheel produced a non-manylinux wheel: $repaired_name" >&2
      exit 1
      ;;
    *manylinux*.whl)
      ;;
    *)
      echo "Expected a manylinux wheel from auditwheel, got: $repaired_name" >&2
      exit 1
      ;;
  esac
  wheel_path="$repaired_path"
fi

echo "==> Installing $(basename "$wheel_path") into a clean virtual environment"
python3 -m venv "$venv_dir"
"$venv_dir/bin/pip" install --no-deps "$wheel_path"

echo "==> Verifying bundled libcastforge.so and Python SDK tests outside checkout"
(
  cd "$tmp_dir"
  unset CASTFORGE_LIB_PATH
  "$venv_dir/bin/python" - "$venv_dir" <<'PY'
from pathlib import Path
import sys
import castforge
from castforge import CastForge

venv_root = Path(sys.argv[1]).resolve()
pkg_file = Path(castforge.__file__).resolve()
if not pkg_file.is_relative_to(venv_root):
    raise AssertionError(f"castforge.__file__ ({pkg_file}) is outside venv ({venv_root})")

bundled_lib = pkg_file.parent / "libcastforge.so"
if not bundled_lib.is_file():
    raise AssertionError(f"Bundled native library missing from wheel: {bundled_lib}")

cf = CastForge()
loaded_lib = Path(cf._lib_path).resolve()
if loaded_lib != bundled_lib.resolve():
    raise AssertionError(
        f"Expected CastForge to load bundled {bundled_lib}, got {loaded_lib}"
    )

assert cf.abi_version() == 1, f"Unexpected ABI version: {cf.abi_version()}"
ver = cf.version()
assert ver, "CastForge version must be non-empty"

src = (
    "module @m {\n"
    "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n"
    "    func.return %x : tensor<4xf32>\n"
    "  }\n"
    "}\n"
)
opt_mlir, _ = cf.optimize(src, "O1")
assert "func.func @f" in opt_mlir
assert "void f(" in cf.compile(src, "c", "O1")
print(f"Verified wheel castforge {ver} ({loaded_lib})")
PY

  "$venv_dir/bin/python" -m unittest discover -s "$repo_root/bindings/python/tests" -v
)

if [ "$with_numpy" -eq 1 ]; then
  echo "==> Installing $numpy_spec into test virtual environment"
  "$venv_dir/bin/pip" install "$numpy_spec"

  echo "==> Running strict Python SDK tests with NumPy (0 skips allowed)"
  (
    cd "$tmp_dir"
    unset CASTFORGE_LIB_PATH
    "$venv_dir/bin/python" - "$venv_dir" "$repo_root/bindings/python/tests" <<'PY'
from pathlib import Path
import sys
import unittest
import numpy
import castforge

venv_root = Path(sys.argv[1]).resolve()
tests_dir = sys.argv[2]
pkg_file = Path(castforge.__file__).resolve()
if not pkg_file.is_relative_to(venv_root):
    raise AssertionError(
        f"castforge.__file__ ({pkg_file}) is outside venv ({venv_root})"
    )
print(f"Verified NumPy {numpy.__version__} in {venv_root}")

loader = unittest.TestLoader()
suite = loader.discover(start_dir=tests_dir)
if suite.countTestCases() == 0:
    raise SystemExit(f"ERROR: No tests discovered in {tests_dir}")

runner = unittest.TextTestRunner(verbosity=2)
result = runner.run(suite)
if result.skipped:
    skipped_desc = ", ".join(
        f"{test}: {reason}" for test, reason in result.skipped
    )
    raise SystemExit(
        "ERROR: Expected 0 skipped tests with NumPy installed, "
        f"got {len(result.skipped)}: {skipped_desc}"
    )
if not result.wasSuccessful():
    raise SystemExit(1)
PY
  )
fi

if [ -n "$wheel_dir" ]; then
  mkdir -p "$wheel_dir"
  cp "$wheel_path" "$wheel_dir/"
  echo "==> Wrote verified wheel to $wheel_dir/$(basename "$wheel_path")"
fi
