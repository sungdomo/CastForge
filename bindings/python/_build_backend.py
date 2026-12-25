"""Zero-dependency PEP 517 / PEP 660 build backend for the CastForge Python SDK."""

from __future__ import annotations

import base64
import hashlib
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None

ROOT = Path(__file__).resolve().parent
MODULE_FILE = "castforge.py"
WHEEL_TAG = "py3-none-any"


def _load_project_meta() -> Dict[str, str]:
    pyproject = ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        project = data.get("project", {})
        lic = project.get("license", {})
        lic_text = lic.get("text", "MIT OR Apache-2.0") if isinstance(lic, dict) else str(lic)
        return {
            "name": str(project.get("name", "castforge")),
            "version": str(project.get("version", "1.0.0")),
            "description": str(project.get("description", "")),
            "requires_python": str(project.get("requires-python", ">=3.9")),
            "license": lic_text,
        }

    def _match(key: str, default: str) -> str:
        m = re.search(rf'^{re.escape(key)}\s*=\s*"([^"]*)"', text, flags=re.MULTILINE)
        return m.group(1) if m else default

    return {
        "name": _match("name", "castforge"),
        "version": _match("version", "1.0.0"),
        "description": _match("description", ""),
        "requires_python": _match("requires-python", ">=3.9"),
        "license": "MIT OR Apache-2.0",
    }


def _dist_info_name(meta: Dict[str, str]) -> str:
    norm = re.sub(r"[-_.]+", "_", meta["name"])
    return f"{norm}-{meta['version']}.dist-info"


def _wheel_filename(meta: Dict[str, str]) -> str:
    norm = re.sub(r"[-_.]+", "_", meta["name"])
    return f"{norm}-{meta['version']}-{WHEEL_TAG}.whl"


def _metadata_bytes(meta: Dict[str, str]) -> bytes:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
    ]
    if meta["description"]:
        lines.append(f"Summary: {meta['description']}")
    if meta["license"]:
        lines.append(f"License: {meta['license']}")
    if meta["requires_python"]:
        lines.append(f"Requires-Python: {meta['requires_python']}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _wheel_file_bytes() -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: castforge-build-backend\n"
        "Root-Is-Purelib: true\n"
        f"Tag: {WHEEL_TAG}\n"
    ).encode("utf-8")


def _record_entry(path: str, payload: bytes) -> str:
    digest = hashlib.sha256(payload).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{path},sha256={b64},{len(payload)}"


def _write_wheel(wheel_directory: str, entries: List[Tuple[str, bytes]]) -> str:
    meta = _load_project_meta()
    dist_info = _dist_info_name(meta)
    whl_name = _wheel_filename(meta)
    whl_path = Path(wheel_directory) / whl_name

    all_entries = list(entries)
    all_entries.append((f"{dist_info}/METADATA", _metadata_bytes(meta)))
    all_entries.append((f"{dist_info}/WHEEL", _wheel_file_bytes()))

    record_lines = [_record_entry(rel, data) for rel, data in all_entries]
    record_path = f"{dist_info}/RECORD"
    record_lines.append(f"{record_path},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in all_entries:
            zf.writestr(rel, data)
        zf.writestr(record_path, record_bytes)
    return whl_name


def get_requires_for_build_wheel(config_settings: Optional[Dict[str, str]] = None) -> List[str]:
    del config_settings
    return []


def get_requires_for_build_editable(config_settings: Optional[Dict[str, str]] = None) -> List[str]:
    del config_settings
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: Optional[Dict[str, str]] = None
) -> str:
    del config_settings
    meta = _load_project_meta()
    dist_info = _dist_info_name(meta)
    out_dir = Path(metadata_directory) / dist_info
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "METADATA").write_bytes(_metadata_bytes(meta))
    (out_dir / "WHEEL").write_bytes(_wheel_file_bytes())
    return dist_info


def prepare_metadata_for_build_editable(
    metadata_directory: str, config_settings: Optional[Dict[str, str]] = None
) -> str:
    return prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_wheel(
    wheel_directory: str,
    config_settings: Optional[Dict[str, str]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    del config_settings, metadata_directory
    src_bytes = (ROOT / MODULE_FILE).read_bytes()
    return _write_wheel(wheel_directory, [(MODULE_FILE, src_bytes)])


def build_editable(
    wheel_directory: str,
    config_settings: Optional[Dict[str, str]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    del config_settings, metadata_directory
    pth_payload = f"{ROOT}\n".encode("utf-8")
    return _write_wheel(wheel_directory, [("castforge.pth", pth_payload)])
