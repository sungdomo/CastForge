"""Zero-dependency Python ctypes SDK for libcastforge (`castforge`)."""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SUPPORTED_ABI_VERSION: int = 1


class CastForgeError(RuntimeError):
    """Raised when loading libcastforge or executing a CastForge FFI call fails."""


@dataclass
class TargetConfig:
    """Hardware target configuration overrides for CastForge code generation."""

    arch: Optional[str] = None
    tile_m: Optional[int] = None
    tile_n: Optional[int] = None
    tile_k: Optional[int] = None
    simd_width: Optional[int] = None
    wgsl_workgroup_size: Optional[int] = None
    loop_order: Optional[str] = None
    unroll_factor: Optional[int] = None
    vectorize: Optional[bool] = None
    reg_tile_m: Optional[int] = None
    reg_tile_n: Optional[int] = None
    collapse_loops: Optional[bool] = None
    parallel: Optional[bool] = None
    l2_tile_size: Optional[int] = None
    prefetch_distance: Optional[int] = None
    split_k: Optional[int] = None
    loop_skew: Optional[bool] = None
    double_buffer: Optional[bool] = None
    simd_isa: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize only explicitly configured (non-None) fields to a JSON-ready dict."""
        result: Dict[str, Any] = {}
        for field_name in (
            "arch",
            "tile_m",
            "tile_n",
            "tile_k",
            "simd_width",
            "wgsl_workgroup_size",
            "loop_order",
            "unroll_factor",
            "vectorize",
            "reg_tile_m",
            "reg_tile_n",
            "collapse_loops",
            "parallel",
            "l2_tile_size",
            "prefetch_distance",
            "split_k",
            "loop_skew",
            "double_buffer",
            "simd_isa",
        ):
            value = getattr(self, field_name)
            if value is not None:
                result[field_name] = value
        return result


def _default_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        raise CastForgeError(
            "Windows/MSVC is not supported; CastForge supports Unix hosts (Linux/macOS) only."
        )
    if sys_name == "darwin":
        return "libcastforge.dylib"
    return "libcastforge.so"


def _resolve_lib_path(lib_path: str | os.PathLike[str] | None) -> Tuple[str, List[str]]:
    if lib_path is not None:
        explicit = str(lib_path)
        return explicit, [explicit]

    env_path = os.environ.get("CASTFORGE_LIB_PATH")
    if env_path:
        return env_path, [f"CASTFORGE_LIB_PATH={env_path}"]

    lib_name = _default_lib_name()
    pkg_dir = Path(__file__).resolve().parent
    searched: List[str] = []

    bundled = pkg_dir / lib_name
    searched.append(str(bundled))
    if bundled.exists():
        return str(bundled), searched

    for parent_idx in (1, 2):
        if len(pkg_dir.parents) > parent_idx:
            repo_root = pkg_dir.parents[parent_idx]
            for profile in ("release", "debug"):
                candidate = repo_root / "target" / profile / lib_name
                searched.append(str(candidate))
                if candidate.exists():
                    return str(candidate), searched

    found = ctypes.util.find_library("castforge")
    if found:
        searched.append(found)
        return found, searched

    searched.append(lib_name)
    return lib_name, searched


def _format_load_error(resolved: str, searched: List[str], exc: OSError) -> str:
    searched_lines = "\n".join(f"  - {item}" for item in searched)
    return (
        f"Failed to load CastForge native library `{resolved}`: {exc}\n"
        f"Searched locations:\n{searched_lines}\n"
        "Remediation:\n"
        "  1. Install a prebuilt platform wheel: `pip install castforge`\n"
        "  2. Or build from source: `cargo build -p castforge-capi --release`\n"
        "  3. Or point to an existing library: "
        "`export CASTFORGE_LIB_PATH=/path/to/libcastforge.{so,dylib}`"
    )


class CastForge:
    """High-level Python SDK wrapper around the CastForge C ABI (`libcastforge`)."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        resolved, searched = _resolve_lib_path(lib_path)
        try:
            self._lib = ctypes.CDLL(resolved)
        except OSError as exc:
            raise CastForgeError(_format_load_error(resolved, searched, exc)) from exc

        self._lib_path = resolved
        self._bind_symbols()

        abi = self.abi_version()
        if abi != SUPPORTED_ABI_VERSION:
            raise CastForgeError(
                f"Incompatible libcastforge ABI version {abi} at `{resolved}` "
                f"(expected ABI v{SUPPORTED_ABI_VERSION}). "
                "Reinstall `castforge` with `pip install --force-reinstall castforge` "
                "or rebuild with `cargo build -p castforge-capi --release`."
            )

    def _bind_symbols(self) -> None:
        try:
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

            self._lib.castforge_compile_mlir_with_config.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_compile_mlir_with_config.restype = ctypes.c_int32

            self._lib.castforge_import_model.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_import_model.restype = ctypes.c_int32

            self._lib.castforge_export_model.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_export_model.restype = ctypes.c_int32

            self._lib.castforge_inspect_mlir.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_inspect_mlir.restype = ctypes.c_int32

            self._lib.castforge_run_mlir.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_run_mlir.restype = ctypes.c_int32
        except AttributeError as exc:
            raise CastForgeError(
                f"Loaded native library `{self._lib_path}` is missing required CastForge C ABI "
                f"symbols ({exc}). Rebuild with `cargo build -p castforge-capi --release` or "
                "reinstall `castforge`."
            ) from exc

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

    @classmethod
    def _encode_optional_c_str(
        cls, value: str | os.PathLike[str] | None, field: str
    ) -> Optional[bytes]:
        if value is None:
            return None
        return cls._encode_c_str(os.fspath(value), field)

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
        self,
        mlir_source: str,
        target: str = "rust",
        pipeline: str = "O2",
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        weights_path: str | os.PathLike[str] | None = None,
    ) -> str:
        """Optimize `mlir_source` and emit code for `target` with optional target config."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline")
        tgt_bytes = self._encode_c_str(target, "target")
        out_code = ctypes.c_void_p()
        out_err = ctypes.c_void_p()

        if config is None and arch is None and weights_path is None:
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
                    raise CastForgeError(
                        err_msg or f"castforge_compile_mlir failed (rc={rc})"
                    )
                return self._take_string(out_code)
            finally:
                self._free_ptr(out_code)
                self._free_ptr(out_err)

        cfg_dict: Dict[str, Any] = {}
        if isinstance(config, TargetConfig):
            cfg_dict.update(config.to_dict())
        elif config is not None:
            cfg_dict.update({k: v for k, v in config.items() if v is not None})
        if arch is not None:
            cfg_dict["arch"] = arch

        cfg_bytes = (
            self._encode_c_str(json.dumps(cfg_dict), "config") if cfg_dict else None
        )
        weights_bytes = self._encode_optional_c_str(weights_path, "weights_path")
        try:
            rc = self._lib.castforge_compile_mlir_with_config(
                src_bytes,
                pipe_bytes,
                tgt_bytes,
                cfg_bytes,
                weights_bytes,
                ctypes.byref(out_code),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(
                    err_msg or f"castforge_compile_mlir_with_config failed (rc={rc})"
                )
            return self._take_string(out_code)
        finally:
            self._free_ptr(out_code)
            self._free_ptr(out_err)

    def import_model(
        self,
        input_path: str | os.PathLike[str],
        format: str | None = None,
        pipeline: str = "",
        save_weights_path: str | os.PathLike[str] | None = None,
    ) -> str:
        """Import a `gguf`, `onnx`, `safetensors`, or `hf_config` model into MLIR text."""
        in_bytes = self._encode_c_str(os.fspath(input_path), "input_path")
        fmt_bytes = self._encode_optional_c_str(format, "format")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline") if pipeline else None
        sw_bytes = self._encode_optional_c_str(save_weights_path, "save_weights_path")
        out_mlir = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_import_model(
                in_bytes,
                fmt_bytes,
                pipe_bytes,
                sw_bytes,
                ctypes.byref(out_mlir),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_import_model failed (rc={rc})")
            return self._take_string(out_mlir)
        finally:
            self._free_ptr(out_mlir)
            self._free_ptr(out_err)

    def export_model(
        self,
        mlir_source: str,
        output_path: str | os.PathLike[str],
        format: str | None = None,
        pipeline: str = "",
        weights_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Export an MLIR module to `gguf`, `onnx`, or `safetensors` at `output_path`."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        out_bytes = self._encode_c_str(os.fspath(output_path), "output_path")
        fmt_bytes = self._encode_optional_c_str(format, "format")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._encode_optional_c_str(weights_path, "weights_path")
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_export_model(
                src_bytes,
                out_bytes,
                fmt_bytes,
                pipe_bytes,
                w_bytes,
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_export_model failed (rc={rc})")
        finally:
            self._free_ptr(out_err)

    def inspect(
        self,
        mlir_source: str,
        pipeline: str = "",
        weights_path: str | os.PathLike[str] | None = None,
    ) -> Dict[str, Any]:
        """Inspect `mlir_source` and return the structured `ModuleInspectionReport` dict."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._encode_optional_c_str(weights_path, "weights_path")
        out_report = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_inspect_mlir(
                src_bytes,
                pipe_bytes,
                w_bytes,
                ctypes.byref(out_report),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_inspect_mlir failed (rc={rc})")
            raw_json = self._take_string(out_report)
            return json.loads(raw_json) if raw_json else {}
        finally:
            self._free_ptr(out_report)
            self._free_ptr(out_err)

    def run(
        self,
        mlir_source: str,
        func: str | None = None,
        inputs: Sequence[Sequence[float]] | None = None,
        weights_path: str | os.PathLike[str] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate `mlir_source` with the reference interpreter and return JSON results."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        fn_bytes = self._encode_optional_c_str(func, "func")
        inputs_bytes = (
            self._encode_c_str(
                json.dumps([[float(x) for x in tensor] for tensor in inputs]), "inputs"
            )
            if inputs is not None
            else None
        )
        w_bytes = self._encode_optional_c_str(weights_path, "weights_path")
        out_result = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_run_mlir(
                src_bytes,
                fn_bytes,
                inputs_bytes,
                w_bytes,
                ctypes.byref(out_result),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_run_mlir failed (rc={rc})")
            raw_json = self._take_string(out_result)
            return json.loads(raw_json) if raw_json else {}
        finally:
            self._free_ptr(out_result)
            self._free_ptr(out_err)


__all__ = [
    "CastForge",
    "CastForgeError",
    "SUPPORTED_ABI_VERSION",
    "TargetConfig",
]
