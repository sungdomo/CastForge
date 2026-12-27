#!/bin/sh
set -eu

usage() {
  cat <<'EOF' >&2
Usage: scripts/verify-release-version.sh <tag>

Verifies that the Git release tag (e.g. v1.0.0) matches:
  - [workspace.package].version in Cargo.toml
  - Every workspace member crate's resolved package version
  - Every internal workspace dependency version pin
  - [project].version in bindings/python/pyproject.toml
EOF
}

if [ "$#" -ne 1 ]; then
  usage
  exit 2
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
esac

tag="$1"
repo_root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"

python3 - "$tag" <<'PY'
import pathlib
import sys
import tomllib

tag = sys.argv[1]
if not tag.startswith("v") or len(tag) < 2:
    print(f"ERROR: Release tag must start with 'v' (e.g. v1.0.0), got: {tag!r}", file=sys.stderr)
    sys.exit(1)

expected = tag[1:]
errors = []


def load_toml(path: pathlib.Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


root_path = pathlib.Path("Cargo.toml")
root_data = load_toml(root_path)
ws = root_data.get("workspace", {})
ws_pkg = ws.get("package", {})
ws_ver = ws_pkg.get("version")

if ws_ver != expected:
    errors.append(
        f"Cargo.toml: [workspace.package].version is {ws_ver!r}, expected {expected!r}"
    )

members = ws.get("members", [])
if not members:
    errors.append("Cargo.toml: [workspace].members is empty")

member_manifests = []
workspace_crates = set()
for member in members:
    rel = pathlib.Path("Cargo.toml") if member == "." else pathlib.Path(member) / "Cargo.toml"
    data = load_toml(rel)
    pkg = data.get("package", {})
    name = pkg.get("name")
    if name:
        workspace_crates.add(name)
    member_manifests.append((rel, data))


def resolve_pkg_version(rel: pathlib.Path, pkg: dict):
    ver = pkg.get("version")
    if isinstance(ver, dict) and ver.get("workspace") is True:
        return ws_ver
    return ver


for rel, data in member_manifests:
    pkg = data.get("package", {})
    actual = resolve_pkg_version(rel, pkg)
    if actual != expected:
        errors.append(
            f"{rel}: [package].version resolves to {actual!r}, expected {expected!r}"
        )


def check_dep_table(rel: pathlib.Path, table_name: str, deps: dict, ws_deps: dict):
    for dep_key, spec in deps.items():
        pkg_name = spec.get("package", dep_key) if isinstance(spec, dict) else dep_key
        if pkg_name not in workspace_crates:
            continue
        if isinstance(spec, str):
            dep_ver = spec
        elif isinstance(spec, dict):
            if spec.get("workspace") is True:
                ws_spec = ws_deps.get(dep_key)
                dep_ver = ws_spec.get("version") if isinstance(ws_spec, dict) else ws_spec
            else:
                dep_ver = spec.get("version")
        else:
            dep_ver = None
        if dep_ver != expected:
            errors.append(
                f"{rel}: [{table_name}].{dep_key} version is {dep_ver!r}, expected {expected!r}"
            )


ws_deps = ws.get("dependencies", {})
check_dep_table(root_path, "workspace.dependencies", ws_deps, ws_deps)

for rel, data in member_manifests:
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        check_dep_table(rel, section, data.get(section, {}), ws_deps)
    for target_cfg, target_tbl in data.get("target", {}).items():
        if not isinstance(target_tbl, dict):
            continue
        for section in ("dependencies", "dev-dependencies", "build-dependencies"):
            check_dep_table(
                rel,
                f"target.{target_cfg}.{section}",
                target_tbl.get(section, {}),
                ws_deps,
            )

pyproject_path = pathlib.Path("bindings/python/pyproject.toml")
pyproject_data = load_toml(pyproject_path)
py_ver = pyproject_data.get("project", {}).get("version")
if py_ver != expected:
    errors.append(
        f"{pyproject_path}: [project].version is {py_ver!r}, expected {expected!r}"
    )

if errors:
    print(f"Release version verification failed for tag {tag}:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print(
    f"Verified release tag {tag}: workspace, {len(member_manifests)} crates, "
    f"internal dependency pins, and {pyproject_path} all match {expected}."
)
PY
