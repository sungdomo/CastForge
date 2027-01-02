#!/bin/sh
set -eu

usage() {
  cat <<'EOF' >&2
Usage: scripts/check.sh [--fast | --full | --rust-workspace | --default-features |
                         --no-default-features | --fuzz-only | --capi-python | --wgsl-only]
                        [--skip-deny] [--skip-wgsl] [--skip-python]
                        [--skip-python-tests] [--skip-workflow-shell] [--strict]

Modes:
  --fast                 Run root and fuzz/ formatting, 100-column line limit,
                         zero-.unwrap(), mod.rs hygiene, GitHub Actions
                         SHA-pinning, POSIX shell syntax (sh -n), workspace and
                         Python version consistency, and optional Python ruff
                         lint/format checks.
  --full                 Run all --fast checks plus --no-default-features,
                         --default-features, --rust-workspace, --fuzz-only
                         (Clippy), --capi-python, and optional cargo-deny, mypy,
                         shellcheck, actionlint, and naga WGSL validation
                         (default).
  --rust-workspace       Run Clippy (--all-features), Rustdoc, --all-features
                         workspace tests, showcase HTML trace freshness, and
                         embedded trace JS syntax check (node --check).
  --default-features     Run tests and Clippy with default features (cli).
  --no-default-features  Run workspace tests and Clippy with
                         --no-default-features.
  --fuzz-only            Run fuzz/Cargo.toml formatting and Clippy checks.
  --capi-python          Run C99/C++17 header lint, castforge-capi build, C/C++
                         FFI (shared/static, relocated pkg-config + CMake), and
                         Python SDK checks.
  --wgsl-only            Emit and validate all four WGSL shaders with naga (fails
                         if naga is missing).

Options:
  --skip-deny            Skip the cargo-deny check (e.g., in CI).
  --skip-wgsl            Skip the naga WGSL shader validation check.
  --skip-python          Skip Python ruff (in --fast/--full) and mypy (in
                         --full) checks.
  --skip-python-tests    Skip bindings/python/tests unittest discovery (e.g., when
                         verify_python_wheel.sh runs them immediately afterward).
  --skip-workflow-shell  Skip shellcheck and actionlint checks in --full mode.
  --strict               Fail instead of warning when optional tools (node,
                         cargo-deny, pkg-config, cmake, ruff, mypy, shellcheck,
                         actionlint, naga) are not installed.
EOF
}

mode="full"
skip_deny=0
skip_python=0
skip_python_tests=0
skip_wgsl=0
skip_workflow_shell=0
strict=0
for arg in "$@"; do
  case "$arg" in
    --fast)
      mode="fast"
      ;;
    --full)
      mode="full"
      ;;
    --rust-workspace)
      mode="rust-workspace"
      ;;
    --default-features)
      mode="default-features"
      ;;
    --no-default-features)
      mode="no-default-features"
      ;;
    --fuzz-only)
      mode="fuzz-only"
      ;;
    --capi-python)
      mode="capi-python"
      ;;
    --wgsl-only)
      mode="wgsl-only"
      ;;
    --skip-deny)
      skip_deny=1
      ;;
    --skip-python)
      skip_python=1
      ;;
    --skip-python-tests)
      skip_python_tests=1
      ;;
    --skip-wgsl)
      skip_wgsl=1
      ;;
    --skip-workflow-shell)
      skip_workflow_shell=1
      ;;
    --strict)
      strict=1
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

repo_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"

tmp_dir=""
cleanup() {
  if [ -n "$tmp_dir" ] && [ -d "$tmp_dir" ]; then
    rm -rf "$tmp_dir"
  fi
}
trap cleanup EXIT HUP INT TERM

ensure_tmp_dir() {
  if [ -z "$tmp_dir" ]; then
    tmp_base="${TMPDIR:-/tmp}"
    tmp_dir=$(mktemp -d "${tmp_base%/}/castforge-check.XXXXXX")
  fi
}

read_workspace_version() {
  ws_version=$(awk '
    /^\[workspace\.package\]/ { in_ws_pkg = 1; next }
    /^\[/ { in_ws_pkg = 0 }
    in_ws_pkg && /^version[[:space:]]*=/ {
      gsub(/^version[[:space:]]*=[[:space:]]*"|".*$/, "")
      print
      exit
    }
  ' Cargo.toml)
  if [ -z "$ws_version" ]; then
    echo "ERROR: Could not determine workspace version from Cargo.toml." >&2
    exit 1
  fi
  printf '%s\n' "$ws_version"
}

run_wgsl_validation() {
  if ! command -v naga >/dev/null 2>&1; then
    if [ "$mode" = "wgsl-only" ] || [ "$strict" -eq 1 ]; then
      echo "ERROR: naga is not installed; WGSL shader validation is required." >&2
      echo "Install with: cargo install --locked --version =31.0.1 naga-cli" >&2
      exit 1
    fi
    echo "WARNING: naga is not installed; skipping WGSL shader validation." >&2
    echo "Install with: cargo install --locked --version =31.0.1 naga-cli" >&2
    return 0
  fi

  ensure_tmp_dir
  echo "==> Emitting and validating WGSL shaders (naga)"
  cargo run --locked --bin castforge -- \
    codegen examples/llama_block.mlir -t wgsl -o "$tmp_dir/llama.wgsl"
  naga "$tmp_dir/llama.wgsl"

  cargo run --locked --bin castforge -- \
    opt examples/llama_block.mlir -p O3 -o "$tmp_dir/llama_o3.mlir"
  cargo run --locked --bin castforge -- \
    codegen "$tmp_dir/llama_o3.mlir" -t wgsl -o "$tmp_dir/llama_o3.wgsl"
  naga "$tmp_dir/llama_o3.wgsl"

  cargo run --locked --bin castforge -- \
    opt examples/transformer_rmsnorm.mlir -p O3 -o "$tmp_dir/rmsnorm_o3.mlir"
  cargo run --locked --bin castforge -- \
    codegen "$tmp_dir/rmsnorm_o3.mlir" -t wgsl -o "$tmp_dir/rmsnorm_o3.wgsl"
  naga "$tmp_dir/rmsnorm_o3.wgsl"

  cat <<'EOF' > "$tmp_dir/i32_add.mlir"
module @i32_add {
  func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.add %a, %b : tensor<4xi32>
    func.return %c : tensor<4xi32>
  }
}
EOF
  cargo run --locked --bin castforge -- \
    codegen "$tmp_dir/i32_add.mlir" -t wgsl -o "$tmp_dir/i32_add.wgsl"
  naga "$tmp_dir/i32_add.wgsl"
}

run_fast_checks() {
  echo "==> Checking formatting (cargo fmt)"
  cargo fmt --all -- --check

  echo "==> Checking fuzz target formatting"
  cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check

  echo "==> Checking 100-column line length limit"
  awk_col_limit=$(cat <<'EOF'
    BEGIN { bad = 0 }
    {
      sub(/\r$/, "")
      if (length($0) > 100) {
        print FILENAME ":" FNR ":" length($0) ":" $0
        bad = 1
      }
    }
    END { exit bad }
EOF
  )
  git ls-files -z -- . ':(exclude)examples/weight_surgery_trace.html' \
    | xargs -0 awk "$awk_col_limit"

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
  awk_mod_hygiene=$(cat <<'EOF'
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
EOF
  )
  git ls-files -z ':(glob)**/mod.rs' | xargs -0 awk "$awk_mod_hygiene"

  echo "==> Checking GitHub Actions SHA pinning"
  awk_sha_pin=$(cat <<'EOF'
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
        gsub(/^["']|["']$/, "", val)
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
EOF
  )
  git ls-files -z '.github/workflows/*.yml' '.github/workflows/*.yaml' \
    | xargs -0 awk "$awk_sha_pin"

  echo "==> Checking POSIX shell syntax (sh -n)"
  for script in scripts/*.sh .githooks/*; do
    sh -n "$script"
  done

  echo "==> Verifying workspace and Python version consistency"
  ws_version=$(read_workspace_version)
  ./scripts/verify-release-version.sh "v${ws_version}"

  if [ "$skip_python" -eq 0 ]; then
    if command -v ruff >/dev/null 2>&1; then
      echo "==> Running ruff check"
      ruff check bindings/python/
      echo "==> Checking Python formatting (ruff)"
      ruff format --check bindings/python/
    elif [ "$strict" -eq 1 ]; then
      echo "ERROR: ruff is not installed; Python lint and format checks are required." >&2
      echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
      exit 1
    else
      echo "WARNING: ruff is not installed; skipping Python lint and format checks." >&2
      echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
    fi
  fi
}

run_no_default_features() {
  echo "==> Running tests with --no-default-features"
  cargo test --locked --no-default-features

  echo "==> Running Clippy (--no-default-features)"
  cargo clippy --no-default-features --locked --all-targets -- -D warnings
}

run_default_features() {
  echo "==> Running tests with default features"
  cargo test --locked

  echo "==> Running Clippy (default features)"
  cargo clippy --locked --all-targets -- -D warnings
}

run_rust_workspace() {
  echo "==> Running Clippy (--all-features)"
  cargo clippy --workspace --all-features --locked --all-targets -- -D warnings

  echo "==> Checking Rustdoc"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps

  echo "==> Running workspace test suite"
  cargo test --workspace --all-features --locked

  echo "==> Checking showcase HTML trace freshness"
  ensure_tmp_dir
  trace_html="$tmp_dir/weight_surgery_trace.html"
  cargo run --locked --all-features --bin castforge -- viz examples/weight_surgery.mlir \
    -p "merge-weights(method=slerp,t=0.5),quantize(bits=8)" \
    --format html -o "$trace_html"
  diff -u examples/weight_surgery_trace.html "$trace_html"

  trace_js="$tmp_dir/weight_surgery_trace.js"
  python3 - "$trace_html" "$trace_js" <<'EOF'
from html.parser import HTMLParser
import sys


class ScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.in_script = False
        self.buf: list[str] = []
        self.blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "script":
            self.in_script = True
            self.buf = []

    def handle_data(self, data: str) -> None:
        if self.in_script:
            self.buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script":
            if not self.in_script:
                sys.exit("ERROR: unexpected closing </script> tag in trace HTML.")
            self.blocks.append("".join(self.buf))
            self.in_script = False


src, dst = sys.argv[1], sys.argv[2]
parser = ScriptExtractor()
with open(src, encoding="utf-8") as fh:
    parser.feed(fh.read())
parser.close()

if parser.in_script:
    sys.exit("ERROR: unclosed <script> block in trace HTML.")
if len(parser.blocks) != 1:
    sys.exit(f"ERROR: expected 1 <script> block in trace HTML, found {len(parser.blocks)}.")
script = parser.blocks[0]
if not script.strip():
    sys.exit("ERROR: extracted <script> block in trace HTML is empty.")
with open(dst, "w", encoding="utf-8") as fh:
    fh.write(script)
EOF

  if command -v node >/dev/null 2>&1; then
    echo "==> Checking embedded debugger JavaScript syntax (node)"
    node --check "$trace_js"
  elif [ "$strict" -eq 1 ]; then
    echo "ERROR: node is not installed; embedded trace JavaScript check is required." >&2
    echo "Install Node.js (https://nodejs.org/) and ensure 'node' is on PATH." >&2
    exit 1
  else
    echo "WARNING: node is not installed; skipping embedded trace JavaScript check." >&2
    echo "Install Node.js (https://nodejs.org/) and ensure 'node' is on PATH." >&2
  fi
}

run_fuzz_checks() {
  if [ "$mode" != "full" ]; then
    echo "==> Checking fuzz target formatting"
    cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check
  fi

  echo "==> Running Clippy on fuzz targets"
  cargo clippy --manifest-path fuzz/Cargo.toml --all-targets --locked -- -D warnings
}

run_capi_python() {
  echo "==> Checking C99/C++17 headers, C/C++ FFI (shared/static, pkg-config, CMake), & Python"
  cc -fsyntax-only -Wall -Wextra -Werror -std=c99 include/castforge.h
  c++ -x c++-header -fsyntax-only -Wall -Wextra -Werror -std=c++17 include/castforge.hpp
  cargo build --locked -p castforge-capi
  lib_dir="${CARGO_TARGET_DIR:-target}/debug"
  abs_lib_dir=$(CDPATH='' cd -- "$lib_dir" && pwd)
  lib_path="$lib_dir/libcastforge.so"
  ensure_tmp_dir
  cc -Wall -Wextra -Werror -std=c99 -Iinclude examples/c_embed.c \
    -L"$abs_lib_dir" -Wl,-rpath,"$abs_lib_dir" -lcastforge -o "$tmp_dir/c_embed"
  "$tmp_dir/c_embed"
  cc -Wall -Wextra -Werror -std=c99 -Iinclude examples/c_embed.c \
    "$abs_lib_dir/libcastforge.a" -lpthread -ldl -lm -o "$tmp_dir/c_embed_static"
  "$tmp_dir/c_embed_static"
  c++ -Wall -Wextra -Werror -std=c++17 -Iinclude examples/cpp_embed.cpp \
    -L"$abs_lib_dir" -Wl,-rpath,"$abs_lib_dir" -lcastforge -o "$tmp_dir/cpp_embed"
  "$tmp_dir/cpp_embed"
  c++ -Wall -Wextra -Werror -std=c++17 -Iinclude examples/cpp_embed.cpp \
    "$abs_lib_dir/libcastforge.a" -lpthread -ldl -lm -o "$tmp_dir/cpp_embed_static"
  "$tmp_dir/cpp_embed_static"
  staged_prefix="$tmp_dir/staged-prefix"
  relocated_prefix="$tmp_dir/relocated-prefix"
  ./scripts/package-capi-prefix.sh \
    --build-dir "$abs_lib_dir" \
    --prefix "$staged_prefix"
  mv "$staged_prefix" "$relocated_prefix"
  pc_dir="$relocated_prefix/lib/pkgconfig"
  if command -v pkg-config >/dev/null 2>&1; then
    PKG_CONFIG_PATH="$pc_dir" pkg-config --validate castforge
    pc_flags=$(PKG_CONFIG_PATH="$pc_dir" pkg-config --cflags --libs castforge)
    # shellcheck disable=SC2086
    cc -Wall -Wextra -Werror -std=c99 examples/c_embed.c \
      $pc_flags -Wl,-rpath,"$relocated_prefix/lib" -o "$tmp_dir/c_embed_pc"
    "$tmp_dir/c_embed_pc"
    # shellcheck disable=SC2086
    c++ -Wall -Wextra -Werror -std=c++17 examples/cpp_embed.cpp \
      $pc_flags -Wl,-rpath,"$relocated_prefix/lib" -o "$tmp_dir/cpp_embed_pc"
    "$tmp_dir/cpp_embed_pc"
  elif [ "$strict" -eq 1 ] || [ -n "${CI:-}" ]; then
    echo "ERROR: pkg-config is not installed; castforge.pc validation is required." >&2
    exit 1
  else
    echo "WARNING: pkg-config is not installed; skipping castforge.pc validation." >&2
  fi
  if command -v cmake >/dev/null 2>&1; then
    crate_version=$(read_workspace_version)
    major_ver="${crate_version%%.*}"
    cmake_src="$tmp_dir/cmake-consumer"
    cmake_build="$tmp_dir/cmake-build"
    mkdir -p "$cmake_src"
    cat <<'EOF' > "$cmake_src/CMakeLists.txt"
cmake_minimum_required(VERSION 3.16)
project(castforge_consumer C CXX)
find_package(CastForge ${CASTFORGE_REQ_VERSION} REQUIRED)

add_executable(c_embed_shared "${CASTFORGE_EXAMPLE_SRC}")
target_compile_options(c_embed_shared PRIVATE -std=c99 -Wall -Wextra -Werror)
target_link_libraries(c_embed_shared PRIVATE CastForge::castforge)

add_executable(c_embed_static "${CASTFORGE_EXAMPLE_SRC}")
target_compile_options(c_embed_static PRIVATE -std=c99 -Wall -Wextra -Werror)
target_link_libraries(c_embed_static PRIVATE CastForge::castforge_static)

add_executable(cpp_embed_shared "${CASTFORGE_CPP_EXAMPLE_SRC}")
target_compile_options(cpp_embed_shared PRIVATE -std=c++17 -Wall -Wextra -Werror)
target_link_libraries(cpp_embed_shared PRIVATE CastForge::castforge)

add_executable(cpp_embed_static "${CASTFORGE_CPP_EXAMPLE_SRC}")
target_compile_options(cpp_embed_static PRIVATE -std=c++17 -Wall -Wextra -Werror)
target_link_libraries(cpp_embed_static PRIVATE CastForge::castforge_static)
EOF
    cmake -S "$cmake_src" -B "$cmake_build" \
      -DCMAKE_PREFIX_PATH="$relocated_prefix" \
      -DCASTFORGE_REQ_VERSION="${major_ver}.0" \
      -DCASTFORGE_EXAMPLE_SRC="$repo_root/examples/c_embed.c" \
      -DCASTFORGE_CPP_EXAMPLE_SRC="$repo_root/examples/cpp_embed.cpp"
    cmake --build "$cmake_build"
    "$cmake_build/c_embed_shared"
    "$cmake_build/c_embed_static"
    "$cmake_build/cpp_embed_shared"
    "$cmake_build/cpp_embed_static"
  elif [ "$strict" -eq 1 ] || [ -n "${CI:-}" ]; then
    echo "ERROR: cmake is not installed; CMake package validation is required." >&2
    exit 1
  else
    echo "WARNING: cmake is not installed; skipping CMake package validation." >&2
  fi
  CASTFORGE_LIB_PATH="$lib_path" python3 - <<'EOF'
import sys
sys.path.insert(0, "bindings/python")
from castforge import CastForge
cf = CastForge()
assert cf.abi_version() == 1
src = (
    "module @m {\n"
    "  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n"
    "    func.return %x : tensor<4xf32>\n"
    "  }\n"
    "}\n"
)
opt_mlir, tel = cf.optimize(src, "O1")
assert "func.func @f" in opt_mlir
assert "void f(" in cf.compile(src, "c", "O1")
EOF
  if [ "$skip_python_tests" -eq 0 ]; then
    CASTFORGE_LIB_PATH="$lib_path" \
      python3 -m unittest discover -s bindings/python/tests -v
  fi
}

case "$mode" in
  wgsl-only)
    run_wgsl_validation
    exit 0
    ;;
  fast)
    run_fast_checks
    exit 0
    ;;
  no-default-features)
    run_no_default_features
    exit 0
    ;;
  default-features)
    run_default_features
    exit 0
    ;;
  rust-workspace)
    run_rust_workspace
    exit 0
    ;;
  fuzz-only)
    run_fuzz_checks
    exit 0
    ;;
  capi-python)
    run_capi_python
    exit 0
    ;;
  full)
    run_fast_checks
    run_no_default_features
    run_default_features
    run_rust_workspace
    run_fuzz_checks
    run_capi_python
    ;;
esac

if [ "$skip_deny" -eq 0 ]; then
  if command -v cargo-deny >/dev/null 2>&1; then
    echo "==> Running cargo deny check"
    cargo deny --all-features --locked check
  elif [ "$strict" -eq 1 ]; then
    echo "ERROR: cargo-deny is not installed; cargo deny check is required." >&2
    echo "Install with: cargo install --locked cargo-deny" >&2
    exit 1
  else
    echo "WARNING: cargo-deny is not installed; skipping cargo deny check." >&2
    echo "Install with: cargo install --locked cargo-deny" >&2
  fi
fi

if [ "$skip_python" -eq 0 ]; then
  if command -v mypy >/dev/null 2>&1; then
    echo "==> Running mypy typecheck"
    mypy --config-file bindings/python/pyproject.toml --strict bindings/python/
  elif [ "$strict" -eq 1 ]; then
    echo "ERROR: mypy is not installed; Python typecheck is required." >&2
    echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
    exit 1
  else
    echo "WARNING: mypy is not installed; skipping Python typecheck." >&2
    echo "Install with: python3 -m pip install ruff==0.17.6 mypy==2.4.1" >&2
  fi
fi

if [ "$skip_workflow_shell" -eq 0 ]; then
  if command -v shellcheck >/dev/null 2>&1; then
    echo "==> Linting POSIX shell scripts (shellcheck)"
    shellcheck -S style scripts/*.sh .githooks/*
  elif [ "$strict" -eq 1 ]; then
    echo "ERROR: shellcheck is not installed; POSIX shell linting is required." >&2
    echo "Install from: https://github.com/koalaman/shellcheck#installing" >&2
    exit 1
  else
    echo "WARNING: shellcheck is not installed; skipping POSIX shell linting." >&2
    echo "Install from: https://github.com/koalaman/shellcheck#installing" >&2
  fi

  if command -v actionlint >/dev/null 2>&1; then
    echo "==> Linting GitHub Actions workflows (actionlint)"
    actionlint
  elif [ "$strict" -eq 1 ]; then
    echo "ERROR: actionlint is not installed; workflow linting is required." >&2
    echo "Install from: https://github.com/rhysd/actionlint/blob/main/docs/install.md" >&2
    exit 1
  else
    echo "WARNING: actionlint is not installed; skipping workflow linting." >&2
    echo "Install from: https://github.com/rhysd/actionlint/blob/main/docs/install.md" >&2
  fi
fi

if [ "$skip_wgsl" -eq 0 ]; then
  run_wgsl_validation
fi
