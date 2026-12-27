"""Zero-dependency Python ctypes SDK for libcastforge (`castforge`)."""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import TracebackType
from typing import Any

SUPPORTED_ABI_VERSION: int = 2


class CastForgeDType(IntEnum):
    """Element data type tags matching `CastForgeDType` in `include/castforge.h`."""

    I1 = 0
    I4 = 1
    I8 = 2
    I16 = 3
    I32 = 4
    I64 = 5
    U8 = 6
    U16 = 7
    U32 = 8
    U64 = 9
    F8E4M3FN = 10
    F8E5M2 = 11
    F16 = 12
    BF16 = 13
    F32 = 14
    F64 = 15
    INDEX = 16
    QUANT_UNIFORM = 17


@dataclass(frozen=True)
class TensorSpec:
    """Metadata describing an input or output tensor of an `InferenceSession`."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    dtype_code: int
    num_elements: int
    byte_len: int


class _CTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("byte_len", ctypes.c_size_t),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("rank", ctypes.c_size_t),
        ("dtype", ctypes.c_int32),
    ]


_DTYPE_TO_STRUCT_FMT: Dict[int, str] = {
    int(CastForgeDType.I1): "?",
    int(CastForgeDType.I8): "b",
    int(CastForgeDType.I16): "h",
    int(CastForgeDType.I32): "i",
    int(CastForgeDType.I64): "q",
    int(CastForgeDType.U8): "B",
    int(CastForgeDType.U16): "H",
    int(CastForgeDType.U32): "I",
    int(CastForgeDType.U64): "Q",
    int(CastForgeDType.F16): "e",
    int(CastForgeDType.F32): "f",
    int(CastForgeDType.F64): "d",
    int(CastForgeDType.INDEX): "q",
}

_DTYPE_TO_NP_NAME: Dict[int, str] = {
    int(CastForgeDType.I1): "bool",
    int(CastForgeDType.I8): "int8",
    int(CastForgeDType.I16): "int16",
    int(CastForgeDType.I32): "int32",
    int(CastForgeDType.I64): "int64",
    int(CastForgeDType.U8): "uint8",
    int(CastForgeDType.U16): "uint16",
    int(CastForgeDType.U32): "uint32",
    int(CastForgeDType.U64): "uint64",
    int(CastForgeDType.F16): "float16",
    int(CastForgeDType.F32): "float32",
    int(CastForgeDType.F64): "float64",
    int(CastForgeDType.INDEX): "int64",
}

_NP_NAME_TO_DTYPE: Dict[str, int] = {
    "bool": int(CastForgeDType.I1),
    "int8": int(CastForgeDType.I8),
    "int16": int(CastForgeDType.I16),
    "int32": int(CastForgeDType.I32),
    "int64": int(CastForgeDType.I64),
    "uint8": int(CastForgeDType.U8),
    "uint16": int(CastForgeDType.U16),
    "uint32": int(CastForgeDType.U32),
    "uint64": int(CastForgeDType.U64),
    "float16": int(CastForgeDType.F16),
    "float32": int(CastForgeDType.F32),
    "float64": int(CastForgeDType.F64),
}


def _import_numpy() -> Optional[Any]:
    """Lazily import optional NumPy dependency without requiring it at install time."""
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _dtype_from_format(fmt: str, itemsize: int) -> Optional[int]:
    code = fmt.lstrip("@=<>!")
    if code == "?":
        return int(CastForgeDType.I1)
    if code == "e":
        return int(CastForgeDType.F16)
    if code == "f":
        return int(CastForgeDType.F32)
    if code == "d":
        return int(CastForgeDType.F64)
    if code in ("b", "h", "i", "l", "q"):
        return {
            1: int(CastForgeDType.I8),
            2: int(CastForgeDType.I16),
            4: int(CastForgeDType.I32),
            8: int(CastForgeDType.I64),
        }.get(itemsize)
    if code in ("B", "H", "I", "L", "Q"):
        return {
            1: int(CastForgeDType.U8),
            2: int(CastForgeDType.U16),
            4: int(CastForgeDType.U32),
            8: int(CastForgeDType.U64),
        }.get(itemsize)
    return None


class CastForgeError(RuntimeError):
    """Raised when loading libcastforge or executing a CastForge FFI call fails."""


@dataclass
class TargetConfig:
    """Hardware target configuration overrides for CastForge code generation."""

    arch: str | None = None
    tile_m: int | None = None
    tile_n: int | None = None
    tile_k: int | None = None
    simd_width: int | None = None
    wgsl_workgroup_size: int | None = None
    loop_order: str | None = None
    unroll_factor: int | None = None
    vectorize: bool | None = None
    reg_tile_m: int | None = None
    reg_tile_n: int | None = None
    collapse_loops: bool | None = None
    parallel: bool | None = None
    l2_tile_size: int | None = None
    prefetch_distance: int | None = None
    split_k: int | None = None
    loop_skew: bool | None = None
    double_buffer: bool | None = None
    simd_isa: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize only explicitly configured (non-None) fields to a JSON-ready dict."""
        result: dict[str, Any] = {}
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
    if sys_name != "linux":
        raise CastForgeError(f"Unsupported host `{sys_name}`; CastForge supports Linux only.")
    return "libcastforge.so"


def _resolve_lib_path(lib_path: str | os.PathLike[str] | None) -> tuple[str, list[str]]:
    if lib_path is not None:
        explicit = str(lib_path)
        return explicit, [explicit]

    env_path = os.environ.get("CASTFORGE_LIB_PATH")
    if env_path:
        return env_path, [f"CASTFORGE_LIB_PATH={env_path}"]

    lib_name = _default_lib_name()
    pkg_dir = Path(__file__).resolve().parent
    searched: list[str] = []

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


def _format_load_error(resolved: str, searched: list[str], exc: OSError) -> str:
    searched_lines = "\n".join(f"  - {item}" for item in searched)
    return (
        f"Failed to load CastForge native library `{resolved}`: {exc}\n"
        f"Searched locations:\n{searched_lines}\n"
        "Remediation:\n"
        "  1. Install a prebuilt platform wheel: `pip install castforge`\n"
        "  2. Or build from source: `cargo build -p castforge-capi --release`\n"
        "  3. Or point to an existing library: "
        "`export CASTFORGE_LIB_PATH=/path/to/libcastforge.so`"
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

            self._lib.castforge_session_create.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_session_create.restype = ctypes.c_int32

            self._lib.castforge_session_destroy.argtypes = [ctypes.c_void_p]
            self._lib.castforge_session_destroy.restype = None

            self._lib.castforge_session_metadata.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_session_metadata.restype = ctypes.c_int32

            self._lib.castforge_session_run.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_CTensor),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(_CTensor)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_session_run.restype = ctypes.c_int32

            self._lib.castforge_free_tensors.argtypes = [
                ctypes.POINTER(_CTensor),
                ctypes.c_size_t,
            ]
            self._lib.castforge_free_tensors.restype = None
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
    ) -> bytes | None:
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

    def optimize(self, mlir_source: str, pipeline: str = "O2") -> tuple[str, list[dict[str, Any]]]:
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
                    raise CastForgeError(err_msg or f"castforge_compile_mlir failed (rc={rc})")
                return self._take_string(out_code)
            finally:
                self._free_ptr(out_code)
                self._free_ptr(out_err)

        cfg_dict: dict[str, Any] = {}
        if isinstance(config, TargetConfig):
            cfg_dict.update(config.to_dict())
        elif config is not None:
            cfg_dict.update({k: v for k, v in config.items() if v is not None})
        if arch is not None:
            cfg_dict["arch"] = arch

        cfg_bytes = self._encode_c_str(json.dumps(cfg_dict), "config") if cfg_dict else None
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
        """Export an MLIR module to `gguf`, `onnx`, `onnx-json`, or `safetensors`."""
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
    ) -> dict[str, Any]:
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
    ) -> dict[str, Any]:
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

    def create_session(
        self,
        mlir_source: str,
        *,
        func: str | None = None,
        pipeline: str = "",
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str = "interpreter",
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
    ) -> InferenceSession:
        """Create a reusable `InferenceSession` backed by this `CastForge` native library."""
        return InferenceSession(
            mlir_source,
            func=func,
            pipeline=pipeline,
            weights_path=weights_path,
            execution_mode=execution_mode,
            config=config,
            arch=arch,
            client=self,
        )


class InferenceSession:
    """Reusable CastForge inference session with binary tensor transport and N-D NumPy support."""

    def __init__(
        self,
        mlir_source: str,
        *,
        func: str | None = None,
        pipeline: str = "",
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str = "interpreter",
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        client: CastForge | None = None,
    ) -> None:
        self._client = client if client is not None else CastForge(lib_path=lib_path)
        self._handle = ctypes.c_void_p()

        cfg_dict: Dict[str, Any] = {}
        if isinstance(config, TargetConfig):
            cfg_dict.update(config.to_dict())
        elif config is not None:
            cfg_dict.update({k: v for k, v in config.items() if v is not None})
        if arch is not None:
            cfg_dict["arch"] = arch
        cfg_dict["execution_mode"] = execution_mode

        src_bytes = self._client._encode_c_str(mlir_source, "mlir_source")
        fn_bytes = self._client._encode_optional_c_str(func, "func")
        pipe_bytes = self._client._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._client._encode_optional_c_str(weights_path, "weights_path")
        cfg_bytes = self._client._encode_c_str(json.dumps(cfg_dict), "config")

        out_sess = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_create(
                src_bytes,
                fn_bytes,
                pipe_bytes,
                w_bytes,
                cfg_bytes,
                ctypes.byref(out_sess),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._client._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_session_create failed (rc={rc})")
            self._handle = out_sess
        finally:
            self._client._free_ptr(out_err)

        meta = self._fetch_metadata()
        self._function_name: str = str(meta.get("function", ""))
        self._execution_mode: str = str(meta.get("execution_mode", execution_mode))
        self._inputs: Tuple[TensorSpec, ...] = tuple(
            self._parse_spec(item) for item in meta.get("inputs", [])
        )
        self._outputs: Tuple[TensorSpec, ...] = tuple(
            self._parse_spec(item) for item in meta.get("outputs", [])
        )

    @staticmethod
    def _parse_spec(raw: Mapping[str, Any]) -> TensorSpec:
        return TensorSpec(
            name=str(raw["name"]),
            shape=tuple(int(d) for d in raw["shape"]),
            dtype=str(raw["dtype"]),
            dtype_code=int(raw["dtype_code"]),
            num_elements=int(raw["num_elements"]),
            byte_len=int(raw["byte_len"]),
        )

    def _fetch_metadata(self) -> Dict[str, Any]:
        out_meta = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_metadata(
                self._handle,
                ctypes.byref(out_meta),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._client._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_session_metadata failed (rc={rc})")
            raw_json = self._client._take_string(out_meta)
            parsed: Dict[str, Any] = json.loads(raw_json) if raw_json else {}
            return parsed
        finally:
            self._client._free_ptr(out_meta)
            self._client._free_ptr(out_err)

    @property
    def function_name(self) -> str:
        """Target MLIR function name bound to this session."""
        return self._function_name

    @property
    def execution_mode(self) -> str:
        """Execution backend (`interpreter` or `compiled`)."""
        return self._execution_mode

    def get_inputs(self) -> List[TensorSpec]:
        """Return metadata specs for all session input tensors."""
        return list(self._inputs)

    def get_outputs(self) -> List[TensorSpec]:
        """Return metadata specs for all session output tensors."""
        return list(self._outputs)

    def close(self) -> None:
        """Release the native session handle, cached weights, and any compiled shared library."""
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            self._client._lib.castforge_session_destroy(handle)
            handle.value = None

    def __enter__(self) -> InferenceSession:
        if not self._handle.value:
            raise CastForgeError("InferenceSession is closed")
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_input_sequence(
        self, inputs: Sequence[Any] | Mapping[str, Any] | None
    ) -> List[Any]:
        if inputs is None:
            return []
        if isinstance(inputs, Mapping):
            ordered: List[Any] = []
            for spec in self._inputs:
                stripped = spec.name.lstrip("%")
                if spec.name in inputs:
                    ordered.append(inputs[spec.name])
                elif stripped in inputs:
                    ordered.append(inputs[stripped])
                else:
                    raise KeyError(
                        f"Missing required input `{spec.name}` (or `{stripped}`) for "
                        f"`@{self._function_name}`"
                    )
            return ordered
        return list(inputs)

    @staticmethod
    def _prepare_input_tensor(
        value: Any,
        spec: TensorSpec,
        np_mod: Optional[Any],
        keepalive: List[Any],
    ) -> _CTensor:
        if np_mod is not None and isinstance(value, np_mod.ndarray):
            arr = np_mod.ascontiguousarray(value)
            dtype_name = str(arr.dtype.name)
            dtype_code = _NP_NAME_TO_DTYPE.get(dtype_name)
            if dtype_code is None:
                raise TypeError(f"Unsupported NumPy dtype `{dtype_name}` for CastForge tensor")
            shape = tuple(int(d) for d in arr.shape)
            shape_arr = (ctypes.c_int64 * len(shape))(*shape)
            keepalive.append(arr)
            keepalive.append(shape_arr)
            return _CTensor(
                data=ctypes.c_void_p(int(arr.ctypes.data)) if arr.nbytes > 0 else ctypes.c_void_p(),
                byte_len=int(arr.nbytes),
                shape=shape_arr if shape else ctypes.POINTER(ctypes.c_int64)(),
                rank=len(shape),
                dtype=dtype_code,
            )

        try:
            mv = memoryview(value)
        except TypeError as exc:
            if np_mod is not None:
                np_name = _DTYPE_TO_NP_NAME.get(spec.dtype_code)
                arr = np_mod.ascontiguousarray(
                    value, dtype=getattr(np_mod, np_name) if np_name else None
                )
                return InferenceSession._prepare_input_tensor(arr, spec, np_mod, keepalive)
            raise TypeError(
                f"Input `{spec.name}` must be a NumPy ndarray or Python buffer-protocol object "
                f"(memoryview, array.array, bytes, bytearray); got {type(value).__name__}"
            ) from exc

        try:
            is_raw_bytes = isinstance(value, (bytes, bytearray))
            if not mv.c_contiguous:
                raw_copy = mv.tobytes()
                keepalive.append(raw_copy)
                buf_holder: Any = ctypes.create_string_buffer(raw_copy, len(raw_copy))
                keepalive.append(buf_holder)
                data_ptr = ctypes.addressof(buf_holder) if len(raw_copy) > 0 else 0
                byte_len = len(raw_copy)
            elif mv.readonly:
                raw_copy = mv.tobytes()
                keepalive.append(raw_copy)
                buf_holder = ctypes.create_string_buffer(raw_copy, len(raw_copy))
                keepalive.append(buf_holder)
                data_ptr = ctypes.addressof(buf_holder) if len(raw_copy) > 0 else 0
                byte_len = len(raw_copy)
            else:
                byte_len = int(mv.nbytes)
                if byte_len > 0:
                    flat_mv = mv.cast("B")
                    c_buf = (ctypes.c_char * byte_len).from_buffer(flat_mv)
                    keepalive.append(flat_mv)
                    keepalive.append(c_buf)
                    data_ptr = ctypes.addressof(c_buf)
                else:
                    data_ptr = 0

            if is_raw_bytes and spec.dtype_code != int(CastForgeDType.U8):
                dtype_code = spec.dtype_code
                shape = spec.shape
            else:
                inferred = _dtype_from_format(mv.format, mv.itemsize)
                dtype_code = inferred if inferred is not None else spec.dtype_code
                shape = tuple(int(d) for d in mv.shape) if mv.shape is not None else ()
        finally:
            mv.release()

        shape_arr = (ctypes.c_int64 * len(shape))(*shape)
        keepalive.append(shape_arr)
        return _CTensor(
            data=ctypes.c_void_p(data_ptr) if data_ptr else ctypes.c_void_p(),
            byte_len=byte_len,
            shape=shape_arr if shape else ctypes.POINTER(ctypes.c_int64)(),
            rank=len(shape),
            dtype=dtype_code,
        )

    @staticmethod
    def _decode_output_tensor(tensor: _CTensor, np_mod: Optional[Any]) -> Any:
        byte_len = int(tensor.byte_len)
        raw_bytes = ctypes.string_at(tensor.data, byte_len) if byte_len > 0 and tensor.data else b""
        rank = int(tensor.rank)
        shape = tuple(int(tensor.shape[i]) for i in range(rank)) if rank > 0 else ()
        dtype_code = int(tensor.dtype)

        if np_mod is not None:
            np_name = _DTYPE_TO_NP_NAME.get(dtype_code)
            if np_name is not None:
                np_dtype = getattr(np_mod, np_name)
                return np_mod.frombuffer(raw_bytes, dtype=np_dtype).reshape(shape).copy()

        fmt = _DTYPE_TO_STRUCT_FMT.get(dtype_code)
        buf = bytearray(raw_bytes)
        if fmt is not None:
            mv_out: Any = memoryview(buf)
            return mv_out.cast(fmt, shape=shape)
        return memoryview(buf)

    def run(self, inputs: Sequence[Any] | Mapping[str, Any] | None = None) -> List[Any]:
        """Run inference on N-D NumPy arrays or Python buffer-protocol inputs."""
        if not self._handle.value:
            raise CastForgeError("InferenceSession is closed")

        ordered_inputs = self._resolve_input_sequence(inputs)
        if len(ordered_inputs) != len(self._inputs):
            raise CastForgeError(
                f"Expected {len(self._inputs)} input tensor(s) for `@{self._function_name}` "
                f"but got {len(ordered_inputs)}"
            )

        np_mod = _import_numpy()
        keepalive: List[Any] = []
        c_inputs_list = [
            self._prepare_input_tensor(val, spec, np_mod, keepalive)
            for val, spec in zip(ordered_inputs, self._inputs)
        ]

        c_inputs_arr: Any
        if c_inputs_list:
            c_inputs_arr = (_CTensor * len(c_inputs_list))(*c_inputs_list)
        else:
            c_inputs_arr = ctypes.POINTER(_CTensor)()

        out_ptr = ctypes.POINTER(_CTensor)()
        out_count = ctypes.c_size_t(0)
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_run(
                self._handle,
                c_inputs_arr,
                len(c_inputs_list),
                ctypes.byref(out_ptr),
                ctypes.byref(out_count),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._client._take_string(out_err)
                raise CastForgeError(err_msg or f"castforge_session_run failed (rc={rc})")

            results: List[Any] = []
            for idx in range(int(out_count.value)):
                results.append(self._decode_output_tensor(out_ptr[idx], np_mod))
            return results
        finally:
            if out_ptr and out_count.value > 0:
                self._client._lib.castforge_free_tensors(out_ptr, out_count.value)
            self._client._free_ptr(out_err)


__all__ = [
    "CastForge",
    "CastForgeDType",
    "CastForgeError",
    "InferenceSession",
    "SUPPORTED_ABI_VERSION",
    "TargetConfig",
    "TensorSpec",
]
