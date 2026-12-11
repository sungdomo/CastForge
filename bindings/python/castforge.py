"""Zero-dependency Python ctypes bindings for libcastforge (`bindings/python/castforge.py`)."""

from __future__ import annotations
import ctypes
import ctypes.util
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _default_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        raise RuntimeError("Windows/MSVC is not supported; CastForge supports Unix hosts only")
    if sys_name == "darwin":
        return "libcastforge.dylib"
    return "libcastforge.so"


def _resolve_lib_path(lib_path: str | os.PathLike[str] | None) -> str:
    if lib_path is not None:
        return str(lib_path)
    env_path = os.environ.get("CASTFORGE_LIB_PATH")
    if env_path:
        return env_path
    lib_name = _default_lib_name()
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / lib_name
    if bundled.exists():
        return str(bundled)
    if len(pkg_dir.parents) >= 2:
        repo_root = pkg_dir.parents[1]
        rel_candidate = repo_root / "target" / "release" / lib_name
        if rel_candidate.exists():
            return str(rel_candidate)
        dbg_candidate = repo_root / "target" / "debug" / lib_name
        if dbg_candidate.exists():
            return str(dbg_candidate)
    found = ctypes.util.find_library("castforge")
    return found if found else lib_name


class CastForgeError(RuntimeError):
    """Raised when a CastForge compilation or optimization call fails."""


class CastForge:
    """High-level Python SDK wrapper around the CastForge C ABI (`libcastforge`)."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        self._lib = ctypes.CDLL(_resolve_lib_path(lib_path))

        self._lib.castforge_abi_version.argtypes = []
        self._lib.castforge_abi_version.restype = ctypes.c_uint32

        self._lib.castforge_version.argtypes = []
        self._lib.castforge_version.restype = ctypes.c_char_p

        self._lib.castforge_free_string.argtypes = [ctypes.c_void_p]
        self._lib.castforge_free_string.restype = None

        self._lib.castforge_optimize_mlir.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.castforge_optimize_mlir.restype = ctypes.c_int32

        self._lib.castforge_compile_mlir.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.castforge_compile_mlir.restype = ctypes.c_int32

    def abi_version(self) -> int:
        return int(self._lib.castforge_abi_version())

    def version(self) -> str:
        raw = self._lib.castforge_version()
        return raw.decode("utf-8") if raw else "unknown"

    @staticmethod
    def _encode_c_str(value: str, field: str) -> bytes:
        if "\x00" in value:
            raise ValueError(f"{field} must not contain NUL bytes")
        return value.encode("utf-8")

    def _free_ptr(self, ptr: ctypes.c_void_p) -> None:
        if ptr.value:
            self._lib.castforge_free_string(ptr)
            ptr.value = None

    def _take_string(self, ptr: ctypes.c_void_p) -> str:
        if not ptr.value:
            return ""
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8") if raw else ""
        finally:
            self._free_ptr(ptr)

    def optimize(
        self, mlir_source: str, pipeline: str = "O2"
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Optimize `mlir_source` with `pipeline` and return `(optimized_mlir, telemetry)`."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline")
        out_mlir = ctypes.c_void_p()
        out_tel = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_optimize_mlir(
                src_bytes,
                pipe_bytes,
                ctypes.byref(out_mlir),
                ctypes.byref(out_tel),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_optimize_mlir failed (rc={rc})")
            opt_text = self._take_string(out_mlir)
            tel_text = self._take_string(out_tel)
            return opt_text, json.loads(tel_text) if tel_text else []
        finally:
            self._free_ptr(out_mlir)
            self._free_ptr(out_tel)
            self._free_ptr(out_err)

    def compile(
        self, mlir_source: str, target: str = "rust", pipeline: str = "O2"
    ) -> str:
        """Optimize `mlir_source` and emit code for `target` (rust/c/wgsl/cuda/msl/hip/opencl)."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline")
        tgt_bytes = self._encode_c_str(target, "target")
        out_code = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_compile_mlir(
                src_bytes,
                pipe_bytes,
                tgt_bytes,
                ctypes.byref(out_code),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_compile_mlir failed (rc={rc})")
            return self._take_string(out_code)
        finally:
            self._free_ptr(out_code)
            self._free_ptr(out_err)
