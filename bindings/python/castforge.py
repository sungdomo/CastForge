"""Zero-dependency Python ctypes bindings for libcastforge (`bindings/python/castforge.py`)."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_ABI_VERSION = 1
BUILD_CAPI_COMMAND = "cargo build -p castforge-capi --release"


def _default_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        raise RuntimeError("Windows/MSVC is not supported; CastForge supports Unix hosts only")
    if sys_name == "darwin":
        return "libcastforge.dylib"
    return "libcastforge.so"


def _candidate_lib_paths(
    lib_path: str | os.PathLike[str] | None,
) -> Tuple[str, str, List[str]]:
    """Return `(resolved_path, lib_name, searched_paths)` for `libcastforge`."""
    lib_name = _default_lib_name()
    if lib_path is not None:
        explicit = str(lib_path)
        return explicit, lib_name, [explicit]

    searched: List[str] = []
    env_path = os.environ.get("CASTFORGE_LIB_PATH")
    if env_path:
        searched.append(env_path)
        return env_path, lib_name, searched

    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / lib_name
    searched.append(str(bundled))
    if bundled.exists():
        return str(bundled), lib_name, searched

    if len(pkg_dir.parents) >= 2:
        repo_root = pkg_dir.parents[1]
        rel_candidate = repo_root / "target" / "release" / lib_name
        searched.append(str(rel_candidate))
        if rel_candidate.exists():
            return str(rel_candidate), lib_name, searched

        dbg_candidate = repo_root / "target" / "debug" / lib_name
        searched.append(str(dbg_candidate))
        if dbg_candidate.exists():
            return str(dbg_candidate), lib_name, searched

    found = ctypes.util.find_library("castforge")
    if found:
        searched.append(found)
        return found, lib_name, searched

    searched.append(lib_name)
    return lib_name, lib_name, searched


def _resolve_lib_path(lib_path: str | os.PathLike[str] | None) -> str:
    resolved, _, _ = _candidate_lib_paths(lib_path)
    return resolved


class CastForgeError(RuntimeError):
    """Raised when a CastForge compilation, optimization, or ABI check fails."""

    def __init__(self, message: str, return_code: int | None = None) -> None:
        super().__init__(message)
        self.return_code = return_code


class CastForgeLibraryNotFoundError(CastForgeError):
    """Raised when the native `libcastforge` shared library cannot be loaded."""

    def __init__(
        self,
        message: str,
        *,
        library_name: str,
        searched_paths: List[str],
    ) -> None:
        super().__init__(message, return_code=None)
        self.library_name = library_name
        self.searched_paths = list(searched_paths)


@dataclass
class TargetConfig:
    """Hardware target configuration serialized to `castforge_compile_mlir_with_config`."""

    arch: Optional[str] = None
    tile_m: Optional[int] = None
    tile_n: Optional[int] = None
    tile_k: Optional[int] = None
    simd_isa: Optional[str] = None
    simd_width: Optional[int] = None
    unroll_factor: Optional[int] = None
    vectorize: Optional[bool] = None
    parallel: Optional[bool] = None
    wgsl_workgroup_size: Optional[int] = None
    loop_order: Optional[str] = None
    reg_tile_m: Optional[int] = None
    reg_tile_n: Optional[int] = None
    collapse_loops: Optional[bool] = None
    l2_tile_size: Optional[int] = None
    prefetch_distance: Optional[int] = None
    split_k: Optional[int] = None
    loop_skew: Optional[bool] = None
    double_buffer: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class PassTelemetry:
    """Typed telemetry record captured for a single optimization pass invocation."""

    iteration: int
    pass_name: str
    changed: bool
    elapsed_us: int
    live_ops_before: int
    live_ops_after: int
    ops_created: int
    ops_modified: int
    ops_removed: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PassTelemetry":
        return cls(
            iteration=int(data["iteration"]),
            pass_name=str(data["pass_name"]),
            changed=bool(data["changed"]),
            elapsed_us=int(data["elapsed_us"]),
            live_ops_before=int(data["live_ops_before"]),
            live_ops_after=int(data["live_ops_after"]),
            ops_created=int(data["ops_created"]),
            ops_modified=int(data["ops_modified"]),
            ops_removed=int(data["ops_removed"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        data = self.to_dict()
        if key not in data:
            raise KeyError(key)
        return data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def keys(self) -> Any:
        return self.to_dict().keys()


@dataclass(frozen=True)
class TargetInfo:
    """Metadata describing a registered CastForge codegen target."""

    name: str
    file_extension: str
    description: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TargetInfo":
        return cls(
            name=str(data["name"]),
            file_extension=str(data["file_extension"]),
            description=str(data["description"]),
        )


@dataclass(frozen=True)
class PassOptionInfo:
    """Metadata describing a `key=value` option accepted by a CastForge pass."""

    name: str
    default: str
    desc: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PassOptionInfo":
        return cls(
            name=str(data["name"]),
            default=str(data["default"]),
            desc=str(data["desc"]),
        )


@dataclass(frozen=True)
class PassInfo:
    """Metadata describing a registered CastForge optimization pass."""

    name: str
    family: str
    tier: str
    description: str
    child_passes: Tuple[str, ...] = ()
    options: Tuple[PassOptionInfo, ...] = ()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PassInfo":
        children = tuple(str(c) for c in data.get("child_passes", ()))
        opts = tuple(PassOptionInfo.from_dict(o) for o in data.get("options", ()))
        return cls(
            name=str(data["name"]),
            family=str(data["family"]),
            tier=str(data["tier"]),
            description=str(data["description"]),
            child_passes=children,
            options=opts,
        )


class CastForge:
    """High-level Python SDK wrapper around the CastForge C ABI (`libcastforge`)."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        resolved, lib_name, searched = _candidate_lib_paths(lib_path)
        try:
            self._lib = ctypes.CDLL(resolved)
        except OSError as exc:
            paths_fmt = ", ".join(searched)
            msg = (
                f"Failed to load CastForge native library '{lib_name}' "
                f"(resolved: '{resolved}'). "
                f"Searched paths: [{paths_fmt}]. "
                f"Build the C ABI library with `{BUILD_CAPI_COMMAND}` "
                f"or set CASTFORGE_LIB_PATH to the compiled shared library. "
                f"Original error: {exc}"
            )
            raise CastForgeLibraryNotFoundError(
                msg, library_name=lib_name, searched_paths=searched
            ) from exc

        self._lib.castforge_abi_version.argtypes = []
        self._lib.castforge_abi_version.restype = ctypes.c_uint32

        actual_abi = self.abi_version()
        if actual_abi != EXPECTED_ABI_VERSION:
            raise CastForgeError(
                f"CastForge C ABI version mismatch: expected {EXPECTED_ABI_VERSION}, "
                f"got {actual_abi} (library: {resolved})"
            )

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

        if hasattr(self._lib, "castforge_compile_mlir_with_config"):
            self._lib.castforge_compile_mlir_with_config.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_compile_mlir_with_config.restype = ctypes.c_int32

        if hasattr(self._lib, "castforge_list_targets"):
            self._lib.castforge_list_targets.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_list_targets.restype = ctypes.c_int32

        if hasattr(self._lib, "castforge_list_passes"):
            self._lib.castforge_list_passes.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_list_passes.restype = ctypes.c_int32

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
    ) -> Tuple[str, List[PassTelemetry]]:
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
                raise CastForgeError(
                    err_msg or f"castforge_optimize_mlir failed (rc={rc})",
                    return_code=int(rc),
                )
            opt_text = self._take_string(out_mlir)
            tel_text = self._take_string(out_tel)
            raw_tel = json.loads(tel_text) if tel_text else []
            return opt_text, [PassTelemetry.from_dict(item) for item in raw_tel]
        finally:
            self._free_ptr(out_mlir)
            self._free_ptr(out_tel)
            self._free_ptr(out_err)

    def compile(
        self,
        mlir_source: str,
        target: str = "rust",
        pipeline: str = "O2",
        config: TargetConfig | Dict[str, Any] | str | None = None,
    ) -> str:
        """Optimize `mlir_source` and emit code for `target` with optional `TargetConfig`."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline")
        tgt_bytes = self._encode_c_str(target, "target")
        out_code = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            if config is None:
                rc = self._lib.castforge_compile_mlir(
                    src_bytes,
                    pipe_bytes,
                    tgt_bytes,
                    ctypes.byref(out_code),
                    ctypes.byref(out_err),
                )
                fn_name = "castforge_compile_mlir"
            else:
                if isinstance(config, TargetConfig):
                    cfg_str = config.to_json()
                elif isinstance(config, dict):
                    cfg_str = json.dumps(config)
                elif isinstance(config, str):
                    cfg_str = config
                else:
                    raise TypeError(
                        "config must be a TargetConfig, dict, JSON string, or None"
                    )
                cfg_bytes = self._encode_c_str(cfg_str, "config")
                rc = self._lib.castforge_compile_mlir_with_config(
                    src_bytes,
                    pipe_bytes,
                    tgt_bytes,
                    cfg_bytes,
                    ctypes.byref(out_code),
                    ctypes.byref(out_err),
                )
                fn_name = "castforge_compile_mlir_with_config"
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(
                    err_msg or f"{fn_name} failed (rc={rc})",
                    return_code=int(rc),
                )
            return self._take_string(out_code)
        finally:
            self._free_ptr(out_code)
            self._free_ptr(out_err)

    def list_targets(self) -> List[TargetInfo]:
        """Return metadata for all registered CastForge codegen backends."""
        out_json = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_list_targets(
                ctypes.byref(out_json),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(
                    err_msg or f"castforge_list_targets failed (rc={rc})",
                    return_code=int(rc),
                )
            payload = self._take_string(out_json)
            raw = json.loads(payload) if payload else []
            return [TargetInfo.from_dict(item) for item in raw]
        finally:
            self._free_ptr(out_json)
            self._free_ptr(out_err)

    def list_passes(self) -> List[PassInfo]:
        """Return metadata for all registered CastForge optimization passes."""
        out_json = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_list_passes(
                ctypes.byref(out_json),
                ctypes.byref(out_err),
            )
            if rc != 0:
                err_msg = self._take_string(out_err)
                raise CastForgeError(
                    err_msg or f"castforge_list_passes failed (rc={rc})",
                    return_code=int(rc),
                )
            payload = self._take_string(out_json)
            raw = json.loads(payload) if payload else []
            return [PassInfo.from_dict(item) for item in raw]
        finally:
            self._free_ptr(out_json)
            self._free_ptr(out_err)
