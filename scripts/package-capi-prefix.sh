#!/bin/sh
set -eu

usage() {
  cat <<'EOF' >&2
Usage: scripts/package-capi-prefix.sh --build-dir <dir> --prefix <dir>
                                      [--version <ver>] [--require-bin]

Stages a relocatable CastForge prefix directory containing:
  bin/castforge                                    (when present or --require-bin)
  include/castforge.h
  include/castforge.hpp
  lib/libcastforge.so
  lib/libcastforge.a
  lib/pkgconfig/castforge.pc
  lib/cmake/CastForge/CastForgeConfig.cmake
  lib/cmake/CastForge/CastForgeConfigVersion.cmake
EOF
}

build_dir=""
prefix=""
version=""
require_bin=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --build-dir)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --build-dir requires a value." >&2
        usage
        exit 2
      fi
      build_dir="$2"
      shift 2
      ;;
    --prefix)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --prefix requires a value." >&2
        usage
        exit 2
      fi
      prefix="$2"
      shift 2
      ;;
    --version)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --version requires a value." >&2
        usage
        exit 2
      fi
      version="$2"
      shift 2
      ;;
    --require-bin)
      require_bin=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [ -z "$build_dir" ] || [ -z "$prefix" ]; then
  echo "ERROR: --build-dir and --prefix are required." >&2
  usage
  exit 2
fi

repo_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)

if [ -z "$version" ]; then
  version=$(awk '
    /^\[workspace\.package\]/ { in_ws_pkg = 1; next }
    /^\[/ { in_ws_pkg = 0 }
    in_ws_pkg && /^version[[:space:]]*=/ {
      gsub(/^version[[:space:]]*=[[:space:]]*"|".*$/, "")
      print
      exit
    }
  ' "$repo_root/Cargo.toml")
  if [ -z "$version" ]; then
    echo "ERROR: Could not determine workspace version from Cargo.toml." >&2
    exit 1
  fi
fi

case "$version" in
  *[!0-9A-Za-z._+-]*)
    echo "ERROR: Invalid version string: $version" >&2
    exit 1
    ;;
esac

if [ ! -f "$build_dir/libcastforge.so" ]; then
  echo "ERROR: Missing shared library: $build_dir/libcastforge.so" >&2
  exit 1
fi
if [ ! -f "$build_dir/libcastforge.a" ]; then
  echo "ERROR: Missing static library: $build_dir/libcastforge.a" >&2
  exit 1
fi
if [ "$require_bin" -eq 1 ] && [ ! -f "$build_dir/castforge" ]; then
  echo "ERROR: Missing CLI binary: $build_dir/castforge" >&2
  exit 1
fi

mkdir -p \
  "$prefix/include" \
  "$prefix/lib/pkgconfig" \
  "$prefix/lib/cmake/CastForge"

if [ -f "$build_dir/castforge" ]; then
  mkdir -p "$prefix/bin"
  cp "$build_dir/castforge" "$prefix/bin/castforge"
fi

cp "$repo_root/include/castforge.h" "$prefix/include/castforge.h"
cp "$repo_root/include/castforge.hpp" "$prefix/include/castforge.hpp"
cp "$build_dir/libcastforge.so" "$prefix/lib/libcastforge.so"
cp "$build_dir/libcastforge.a" "$prefix/lib/libcastforge.a"

render_template() {
  src="$1"
  dst="$2"
  sed "s|@VERSION@|$version|g" "$src" > "$dst"
  if grep -E '@(PREFIX|LIBDIR|INCLUDEDIR|VERSION)@' "$dst" >/dev/null 2>&1; then
    echo "ERROR: Unsubstituted placeholder token found in $dst" >&2
    exit 1
  fi
}

render_template \
  "$repo_root/crates/castforge-capi/castforge.pc.in" \
  "$prefix/lib/pkgconfig/castforge.pc"
render_template \
  "$repo_root/crates/castforge-capi/cmake/CastForgeConfig.cmake.in" \
  "$prefix/lib/cmake/CastForge/CastForgeConfig.cmake"
render_template \
  "$repo_root/crates/castforge-capi/cmake/CastForgeConfigVersion.cmake.in" \
  "$prefix/lib/cmake/CastForge/CastForgeConfigVersion.cmake"
