"""Zero-dependency PEP 517 build backend for CastForge platform wheels."""

from __future__ import annotations

import base64
import hashlib
import os
import platform
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PKG_ROOT = Path(__file__).resolve().parent
PKG_NAME = "castforge"


def _read_project_meta() -> Dict[str, str]:
    text = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        project = tomllib.loads(text).get("project", {})
        return {
            key: str(project[key])
            for key in ("name", "version", "description", "requires-python")
            if key in project
        }
    except ModuleNotFoundError:
        proj_match = re.search(r"^\[project\]\s*(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
        section = proj_match.group(1) if proj_match else text
        meta: Dict[str, str] = {}
        for key in ("name", "version", "description", "requires-python"):
            match = re.search(rf'^{key}\s*=\s*"([^"]+)"', section, re.MULTILINE)
            if match:
                meta[key] = match.group(1)
        return meta


def _default_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        raise RuntimeError(
            "Windows/MSVC wheels are not supported; CastForge supports Unix hosts only"
        )
    if sys_name == "darwin":
        return "libcastforge.dylib"
    return "libcastforge.so"


def _default_platform_tag() -> str:
    override = os.environ.get("CASTFORGE_WHEEL_PLAT_NAME", "").strip()
    if override:
        return override
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macosx_11_0_arm64"
        return f"macosx_10_15_{machine}"
    if sys_name == "linux":
        if machine in ("amd64", "x86_64"):
            return "linux_x86_64"
        if machine in ("arm64", "aarch64"):
            return "linux_aarch64"
        return f"linux_{machine}"
    raise RuntimeError(
        f"Unsupported wheel build host `{sys_name}`; CastForge supports Linux and macOS only"
    )


def _find_native_library() -> Optional[Path]:
    env_path = os.environ.get("CASTFORGE_LIB_PATH", "").strip()
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if not candidate.is_file():
            raise RuntimeError(f"CASTFORGE_LIB_PATH does not exist: {candidate}")
        return candidate

    lib_name = _default_lib_name()
    candidates = [PKG_ROOT / PKG_NAME / lib_name]
    if len(PKG_ROOT.parents) >= 2:
        repo_root = PKG_ROOT.parents[1]
        candidates.append(repo_root / "target" / "release" / lib_name)
        candidates.append(repo_root / "target" / "debug" / lib_name)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _render_metadata(meta: Dict[str, str]) -> str:
    readme_path = PKG_ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
        f"Summary: {meta.get('description', '')}",
        "License: MIT OR Apache-2.0",
        f"Requires-Python: {meta.get('requires-python', '>=3.9')}",
        "Description-Content-Type: text/markdown",
        "",
        readme,
    ]
    return "\n".join(lines)


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _write_zip_bytes(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    mode: int = 0o644,
) -> str:
    info = zipfile.ZipInfo(arcname)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(info, data)
    return _record_entry(arcname, data)


def get_requires_for_build_wheel(
    config_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    del config_settings
    return []


def get_requires_for_build_sdist(
    config_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    del config_settings
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
) -> str:
    del config_settings
    meta = _read_project_meta()
    dist_info_name = f"{meta['name']}-{meta['version']}.dist-info"
    dist_info = Path(metadata_directory) / dist_info_name
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(_render_metadata(meta), encoding="utf-8")
    allow_pure = os.environ.get("CASTFORGE_ALLOW_PURE_WHEEL") == "1"
    is_pure = _find_native_library() is None and allow_pure
    plat_tag = "any" if is_pure else _default_platform_tag()
    root_is_pure = "true" if is_pure else "false"
    wheel_txt = (
        "Wheel-Version: 1.0\n"
        "Generator: castforge-build-backend\n"
        f"Root-Is-Purelib: {root_is_pure}\n"
        f"Tag: py3-none-{plat_tag}\n"
    )
    (dist_info / "WHEEL").write_text(wheel_txt, encoding="utf-8")
    return dist_info_name


def get_requires_for_build_editable(
    config_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    del config_settings
    return []


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
) -> str:
    del config_settings
    meta = _read_project_meta()
    dist_info_name = f"{meta['name']}-{meta['version']}.dist-info"
    dist_info = Path(metadata_directory) / dist_info_name
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(_render_metadata(meta), encoding="utf-8")
    wheel_txt = (
        "Wheel-Version: 1.0\n"
        "Generator: castforge-build-backend\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    (dist_info / "WHEEL").write_text(wheel_txt, encoding="utf-8")
    return dist_info_name


def build_editable(
    wheel_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    del config_settings, metadata_directory
    meta = _read_project_meta()
    name = meta["name"]
    version = meta["version"]
    wheel_name = f"{name}-{version}-py3-none-any.whl"
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = f"{name}-{version}.dist-info"
    records: List[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        pth_bytes = (str(PKG_ROOT) + "\n").encode("utf-8")
        records.append(_write_zip_bytes(zf, f"{PKG_NAME}_editable.pth", pth_bytes))
        metadata_bytes = _render_metadata(meta).encode("utf-8")
        records.append(_write_zip_bytes(zf, f"{dist_info}/METADATA", metadata_bytes))
        wheel_txt = (
            "Wheel-Version: 1.0\n"
            "Generator: castforge-build-backend\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8")
        records.append(_write_zip_bytes(zf, f"{dist_info}/WHEEL", wheel_txt))
        record_arc = f"{dist_info}/RECORD"
        records.append(f"{record_arc},,")
        _write_zip_bytes(zf, record_arc, ("\n".join(records) + "\n").encode("utf-8"))
    return wheel_name


def build_wheel(
    wheel_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    del config_settings, metadata_directory
    meta = _read_project_meta()
    name = meta["name"]
    version = meta["version"]
    native_lib = _find_native_library()
    allow_pure = os.environ.get("CASTFORGE_ALLOW_PURE_WHEEL") == "1"
    if native_lib is None and not allow_pure:
        raise RuntimeError(
            "Could not find libcastforge shared library to bundle in wheel. "
            "Build it with `cargo build -p castforge-capi --release` or set "
            "CASTFORGE_LIB_PATH=/path/to/libcastforge.{so,dylib}."
        )

    plat_tag = "any" if native_lib is None else _default_platform_tag()
    is_pure = "true" if native_lib is None else "false"
    wheel_name = f"{name}-{version}-py3-none-{plat_tag}.whl"
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = f"{name}-{version}.dist-info"

    pkg_files: List[Tuple[str, Path, int]] = [
        (f"{PKG_NAME}/__init__.py", PKG_ROOT / PKG_NAME / "__init__.py", 0o644),
        (f"{PKG_NAME}/py.typed", PKG_ROOT / PKG_NAME / "py.typed", 0o644),
    ]
    if native_lib is not None:
        pkg_files.append((f"{PKG_NAME}/{native_lib.name}", native_lib, 0o755))

    records: List[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, src_path, mode in pkg_files:
            records.append(_write_zip_bytes(zf, arcname, src_path.read_bytes(), mode=mode))

        metadata_bytes = _render_metadata(meta).encode("utf-8")
        records.append(_write_zip_bytes(zf, f"{dist_info}/METADATA", metadata_bytes))

        wheel_txt = (
            "Wheel-Version: 1.0\n"
            "Generator: castforge-build-backend\n"
            f"Root-Is-Purelib: {is_pure}\n"
            f"Tag: py3-none-{plat_tag}\n"
        ).encode("utf-8")
        records.append(_write_zip_bytes(zf, f"{dist_info}/WHEEL", wheel_txt))

        record_arc = f"{dist_info}/RECORD"
        records.append(f"{record_arc},,")
        record_bytes = ("\n".join(records) + "\n").encode("utf-8")
        _write_zip_bytes(zf, record_arc, record_bytes)

    return wheel_name


def build_sdist(
    sdist_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
) -> str:
    del config_settings
    meta = _read_project_meta()
    sdist_stem = f"{meta['name']}-{meta['version']}"
    sdist_name = f"{sdist_stem}.tar.gz"
    sdist_path = Path(sdist_directory) / sdist_name
    include_paths = [
        "pyproject.toml",
        "README.md",
        "_build_backend.py",
        f"{PKG_NAME}/__init__.py",
        f"{PKG_NAME}/py.typed",
    ]
    with tarfile.open(sdist_path, "w:gz") as tf:
        for rel in include_paths:
            src = PKG_ROOT / rel
            if src.is_file():
                tf.add(src, arcname=f"{sdist_stem}/{rel}")
    return sdist_name
