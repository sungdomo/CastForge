"""Zero-dependency Python ctypes SDK for libcastforge (`castforge`)."""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import importlib
import json
import math
import os
import platform
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import TracebackType
from typing import Any, NoReturn

SUPPORTED_ABI_VERSION: int = 1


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
    U4 = 18


class CastForgeStatus(IntEnum):
    """Status codes matching `CastForgeStatus` in `include/castforge.h`."""

    OK = 0
    ERR = 1
    ERR_PANIC = 2
    ERR_INVALID_ARGUMENT = 3
    ERR_NOT_FOUND = 4
    ERR_INVALID_MODEL = 5
    ERR_UNSUPPORTED = 6
    ERR_IO = 7
    ERR_COMPILE = 8
    ERR_RUNTIME = 9
    ERR_DEVICE = 10
    ERR_INVALID_STATE = 11


_STATUS_NAMES: dict[int, str] = {
    int(CastForgeStatus.OK): "CASTFORGE_OK",
    int(CastForgeStatus.ERR): "CASTFORGE_ERR",
    int(CastForgeStatus.ERR_PANIC): "CASTFORGE_ERR_PANIC",
    int(CastForgeStatus.ERR_INVALID_ARGUMENT): "CASTFORGE_ERR_INVALID_ARGUMENT",
    int(CastForgeStatus.ERR_NOT_FOUND): "CASTFORGE_ERR_NOT_FOUND",
    int(CastForgeStatus.ERR_INVALID_MODEL): "CASTFORGE_ERR_INVALID_MODEL",
    int(CastForgeStatus.ERR_UNSUPPORTED): "CASTFORGE_ERR_UNSUPPORTED",
    int(CastForgeStatus.ERR_IO): "CASTFORGE_ERR_IO",
    int(CastForgeStatus.ERR_COMPILE): "CASTFORGE_ERR_COMPILE",
    int(CastForgeStatus.ERR_RUNTIME): "CASTFORGE_ERR_RUNTIME",
    int(CastForgeStatus.ERR_DEVICE): "CASTFORGE_ERR_DEVICE",
    int(CastForgeStatus.ERR_INVALID_STATE): "CASTFORGE_ERR_INVALID_STATE",
}


@dataclass(frozen=True)
class TensorSpec:
    """Metadata describing an input or output tensor of an `InferenceSession`."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    dtype_code: int
    num_elements: int
    byte_len: int
    symbolic_shape: tuple[int | str | None, ...] = ()
    dim_params: tuple[str | None, ...] = ()


class _CTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("byte_len", ctypes.c_size_t),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("rank", ctypes.c_size_t),
        ("dtype", ctypes.c_int32),
    ]


_DL_DEVICE_CPU: int = 1

_DL_DTYPE_INT: int = 0
_DL_DTYPE_UINT: int = 1
_DL_DTYPE_FLOAT: int = 2
_DL_DTYPE_BFLOAT: int = 4
_DL_DTYPE_BOOL: int = 6

# Immortal module-level byte buffers: PyCapsule stores raw `const char*` pointers without copying.
_DLPACK_CAPSULE_NAME: bytes = b"dltensor"
_DLPACK_USED_CAPSULE_NAME: bytes = b"used_dltensor"


class _DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLManagedTensorDeleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))

_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLManagedTensorDeleter),
]

_PyCapsuleDestructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_pycapsule_is_valid: Any = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_IsValid", ctypes.pythonapi)
)
_pycapsule_get_pointer: Any = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)
_pycapsule_set_name: Any = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_SetName", ctypes.pythonapi)
)
_pycapsule_new: Any = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, _PyCapsuleDestructor
)(("PyCapsule_New", ctypes.pythonapi))

# Raw `PyObject*` variants for use inside `PyCapsule_Destructor` during `tp_dealloc`,
# where touching `ob_refcnt` via `ctypes.py_object` would cause recursive deallocation.
_pycapsule_is_valid_raw: Any = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_IsValid", ctypes.pythonapi)
)
_pycapsule_get_pointer_raw: Any = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))


_DTYPE_TO_DLPACK: dict[int, tuple[int, int, int]] = {
    int(CastForgeDType.I1): (_DL_DTYPE_BOOL, 8, 1),
    int(CastForgeDType.I8): (_DL_DTYPE_INT, 8, 1),
    int(CastForgeDType.I16): (_DL_DTYPE_INT, 16, 1),
    int(CastForgeDType.I32): (_DL_DTYPE_INT, 32, 1),
    int(CastForgeDType.I64): (_DL_DTYPE_INT, 64, 1),
    int(CastForgeDType.U8): (_DL_DTYPE_UINT, 8, 1),
    int(CastForgeDType.U16): (_DL_DTYPE_UINT, 16, 1),
    int(CastForgeDType.U32): (_DL_DTYPE_UINT, 32, 1),
    int(CastForgeDType.U64): (_DL_DTYPE_UINT, 64, 1),
    int(CastForgeDType.F16): (_DL_DTYPE_FLOAT, 16, 1),
    int(CastForgeDType.BF16): (_DL_DTYPE_BFLOAT, 16, 1),
    int(CastForgeDType.F32): (_DL_DTYPE_FLOAT, 32, 1),
    int(CastForgeDType.F64): (_DL_DTYPE_FLOAT, 64, 1),
    int(CastForgeDType.INDEX): (_DL_DTYPE_INT, 64, 1),
}

_DLPACK_TO_DTYPE: dict[tuple[int, int, int], int] = {
    (_DL_DTYPE_BOOL, 8, 1): int(CastForgeDType.I1),
    (_DL_DTYPE_INT, 8, 1): int(CastForgeDType.I8),
    (_DL_DTYPE_INT, 16, 1): int(CastForgeDType.I16),
    (_DL_DTYPE_INT, 32, 1): int(CastForgeDType.I32),
    (_DL_DTYPE_INT, 64, 1): int(CastForgeDType.I64),
    (_DL_DTYPE_UINT, 8, 1): int(CastForgeDType.U8),
    (_DL_DTYPE_UINT, 16, 1): int(CastForgeDType.U16),
    (_DL_DTYPE_UINT, 32, 1): int(CastForgeDType.U32),
    (_DL_DTYPE_UINT, 64, 1): int(CastForgeDType.U64),
    (_DL_DTYPE_FLOAT, 16, 1): int(CastForgeDType.F16),
    (_DL_DTYPE_BFLOAT, 16, 1): int(CastForgeDType.BF16),
    (_DL_DTYPE_FLOAT, 32, 1): int(CastForgeDType.F32),
    (_DL_DTYPE_FLOAT, 64, 1): int(CastForgeDType.F64),
}

_HOST_ENDIAN: str = "<" if sys.byteorder == "little" else ">"

_DTYPE_TO_ARRAY_TYPESTR: dict[int, str] = {
    int(CastForgeDType.I1): "|b1",
    int(CastForgeDType.I8): "|i1",
    int(CastForgeDType.I16): f"{_HOST_ENDIAN}i2",
    int(CastForgeDType.I32): f"{_HOST_ENDIAN}i4",
    int(CastForgeDType.I64): f"{_HOST_ENDIAN}i8",
    int(CastForgeDType.U8): "|u1",
    int(CastForgeDType.U16): f"{_HOST_ENDIAN}u2",
    int(CastForgeDType.U32): f"{_HOST_ENDIAN}u4",
    int(CastForgeDType.U64): f"{_HOST_ENDIAN}u8",
    int(CastForgeDType.F16): f"{_HOST_ENDIAN}f2",
    int(CastForgeDType.F32): f"{_HOST_ENDIAN}f4",
    int(CastForgeDType.F64): f"{_HOST_ENDIAN}f8",
    int(CastForgeDType.INDEX): f"{_HOST_ENDIAN}i8",
}


_DTYPE_TO_STRUCT_FMT: dict[int, str] = {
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

_DTYPE_TO_NP_NAME: dict[int, str] = {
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

_NP_NAME_TO_DTYPE: dict[str, int] = {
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


_UNSET: Any = object()
_NUMPY_CACHE: Any = _UNSET


def _import_numpy() -> Any | None:
    """Lazily import and cache optional NumPy without requiring it at install time."""
    global _NUMPY_CACHE
    if _NUMPY_CACHE is _UNSET:
        try:
            _NUMPY_CACHE = importlib.import_module("numpy")
        except ImportError:
            _NUMPY_CACHE = None
    return _NUMPY_CACHE


def _dtype_from_format(
    fmt: str,
    itemsize: int,
    *,
    role: str = "Tensor",
    name: str | None = None,
) -> int | None:
    prefix = fmt[0] if fmt and fmt[0] in "@=<>!" else ""
    if itemsize > 1:
        if prefix == "<" and sys.byteorder != "little":
            target = f"{role} `{name}`" if name is not None else role
            raise _CastForgeValueError(
                f"{target} buffer has non-native little-endian format `{fmt}` on a "
                f"{sys.byteorder}-endian host; convert the buffer to native byte order "
                "before passing it to CastForge"
            )
        if prefix in (">", "!") and sys.byteorder != "big":
            target = f"{role} `{name}`" if name is not None else role
            raise _CastForgeValueError(
                f"{target} buffer has non-native big-endian format `{fmt}` on a "
                f"{sys.byteorder}-endian host; convert the buffer to native byte order "
                "before passing it to CastForge"
            )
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

    default_code: CastForgeStatus = CastForgeStatus.ERR

    def __init__(
        self,
        message: str,
        *,
        code: CastForgeStatus | int | None = None,
        code_name: str | None = None,
    ) -> None:
        super().__init__(message)
        raw_code = self.default_code if code is None else code
        try:
            resolved_code: CastForgeStatus | int = CastForgeStatus(int(raw_code))
        except ValueError:
            resolved_code = int(raw_code)
        self.code: CastForgeStatus | int = resolved_code
        self.code_name: str = (
            code_name
            if code_name is not None
            else _STATUS_NAMES.get(int(resolved_code), "CASTFORGE_ERR_UNKNOWN")
        )


class CastForgeInvalidArgumentError(CastForgeError):
    """Raised on invalid arguments, null/aliasing pointers, or malformed configuration."""

    default_code = CastForgeStatus.ERR_INVALID_ARGUMENT


class _CastForgeValueError(CastForgeInvalidArgumentError, ValueError):
    """Invalid-argument error compatible with both `CastForgeError` and `ValueError`."""


class _CastForgeTypeError(CastForgeInvalidArgumentError, TypeError):
    """Invalid-argument error compatible with both `CastForgeError` and `TypeError`."""


class CastForgeNotFoundError(CastForgeError):
    """Raised when a model, weight, library, or target function cannot be found."""

    default_code = CastForgeStatus.ERR_NOT_FOUND


class CastForgeInvalidModelError(CastForgeError):
    """Raised on MLIR parse/verify errors or invalid/corrupt model payloads."""

    default_code = CastForgeStatus.ERR_INVALID_MODEL


class CastForgeUnsupportedError(CastForgeError):
    """Raised for unsupported formats, dtypes, targets, features, or host environments."""

    default_code = CastForgeStatus.ERR_UNSUPPORTED


class CastForgeIOError(CastForgeError):
    """Raised on non-ENOENT filesystem, permission, or library-loading I/O failures."""

    default_code = CastForgeStatus.ERR_IO


class CastForgeCompileError(CastForgeError):
    """Raised when optimization passes, codegen, or native compilation fails."""

    default_code = CastForgeStatus.ERR_COMPILE


class CastForgeRuntimeError(CastForgeError):
    """Raised on interpreter, native execution, or profiling runtime failures."""

    default_code = CastForgeStatus.ERR_RUNTIME


class CastForgeDeviceError(CastForgeError):
    """Raised on GPU/accelerator adapter discovery or device execution failures."""

    default_code = CastForgeStatus.ERR_DEVICE


class CastForgeInvalidStateError(CastForgeError):
    """Raised when using a closed handle, unbound IOBinding, or invalid lifecycle state."""

    default_code = CastForgeStatus.ERR_INVALID_STATE


class CastForgePanicError(CastForgeError):
    """Raised when an internal panic is caught across the C FFI boundary."""

    default_code = CastForgeStatus.ERR_PANIC


_STATUS_TO_ERROR: dict[int, type[CastForgeError]] = {
    int(CastForgeStatus.ERR_PANIC): CastForgePanicError,
    int(CastForgeStatus.ERR_INVALID_ARGUMENT): CastForgeInvalidArgumentError,
    int(CastForgeStatus.ERR_NOT_FOUND): CastForgeNotFoundError,
    int(CastForgeStatus.ERR_INVALID_MODEL): CastForgeInvalidModelError,
    int(CastForgeStatus.ERR_UNSUPPORTED): CastForgeUnsupportedError,
    int(CastForgeStatus.ERR_IO): CastForgeIOError,
    int(CastForgeStatus.ERR_COMPILE): CastForgeCompileError,
    int(CastForgeStatus.ERR_RUNTIME): CastForgeRuntimeError,
    int(CastForgeStatus.ERR_DEVICE): CastForgeDeviceError,
    int(CastForgeStatus.ERR_INVALID_STATE): CastForgeInvalidStateError,
}


def _make_error(
    rc: int,
    message: str,
    *,
    code_name: str | None = None,
) -> CastForgeError:
    exc_cls = _STATUS_TO_ERROR.get(int(rc), CastForgeError)
    return exc_cls(message, code=rc, code_name=code_name)


def _c_contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [0] * len(shape)
    stride = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = stride
        stride *= shape[idx]
    return tuple(strides)


class _ImportedDLPackTensor:
    """RAII owner for an imported `DLManagedTensor` whose deleter runs on release."""

    def __init__(self, managed_ptr: Any, capsule: Any) -> None:
        self._managed_ptr: Any = managed_ptr
        self._capsule: Any = capsule
        self._released: bool = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        managed_ptr = self._managed_ptr
        self._managed_ptr = None
        self._capsule = None
        if managed_ptr:
            deleter = managed_ptr.contents.deleter
            if deleter:
                deleter(managed_ptr)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class _NativeTensorBatchOwner:
    """Reference-counted owner for an output `CastForgeTensor` array from `castforge_session_run`.

    Invokes `castforge_free_tensors(ptr, count)` exactly once when all Python wrappers,
    zero-copy NumPy views, and exported DLPack capsules have been released.
    """

    def __init__(self, lib: Any, ptr: Any, count: int) -> None:
        self._lib: Any = lib
        self._ptr: Any = ptr
        self._count: int = count
        self._lock = threading.Lock()
        self._refcount: int = 1
        self._freed: bool = False

    def acquire(self) -> None:
        with self._lock:
            if self._freed:
                raise CastForgeInvalidStateError("Native tensor batch has already been freed")
            self._refcount += 1

    def release(self) -> None:
        should_free = False
        ptr: Any = None
        count = 0
        with self._lock:
            if self._freed:
                return
            self._refcount -= 1
            if self._refcount <= 0:
                self._freed = True
                should_free = True
                ptr = self._ptr
                count = self._count
                self._ptr = None
                self._count = 0
        if should_free and ptr and count > 0:
            self._lib.castforge_free_tensors(ptr, count)

    def __del__(self) -> None:
        try:
            with self._lock:
                if self._freed:
                    return
                self._freed = True
                ptr = self._ptr
                count = self._count
                self._ptr = None
                self._count = 0
            if ptr and count > 0:
                self._lib.castforge_free_tensors(ptr, count)
        except Exception:
            pass


class _BatchOwnerRef:
    """Lightweight RAII reference token attached to zero-copy NumPy array views."""

    def __init__(self, owner: _NativeTensorBatchOwner) -> None:
        owner.acquire()
        self._lock = threading.Lock()
        self._owner: _NativeTensorBatchOwner | None = owner

    def release(self) -> None:
        with self._lock:
            owner = self._owner
            self._owner = None
        if owner is not None:
            owner.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class _ArrayInterfaceBuffer:
    """Zero-copy NumPy `__array_interface__` view backed by `_NativeTensorBatchOwner`."""

    def __init__(
        self,
        data_ptr: int,
        shape: tuple[int, ...],
        typestr: str,
        owner: _NativeTensorBatchOwner,
    ) -> None:
        self._owner_ref = _BatchOwnerRef(owner)
        self.__array_interface__: dict[str, Any] = {
            "shape": shape,
            "typestr": typestr,
            "data": (data_ptr, False),
            "version": 3,
        }


class _DLPackExportHandle:
    """Keeps exported `DLManagedTensor` metadata and native batch ownership alive until deleted."""

    def __init__(
        self,
        owner: _NativeTensorBatchOwner,
        data_ptr: int,
        shape: tuple[int, ...],
        dl_dtype: tuple[int, int, int],
        export_id: int,
    ) -> None:
        owner.acquire()
        self._lock = threading.Lock()
        self._owner: _NativeTensorBatchOwner | None = owner
        rank = len(shape)
        self._shape_arr: Any = (ctypes.c_int64 * rank)(*shape) if rank > 0 else None
        strides = _c_contiguous_strides(shape)
        self._strides_arr: Any = (ctypes.c_int64 * rank)(*strides) if rank > 0 else None
        code, bits, lanes = dl_dtype
        self.managed = _DLManagedTensor(
            dl_tensor=_DLTensor(
                data=ctypes.c_void_p(data_ptr) if data_ptr else ctypes.c_void_p(),
                device=_DLDevice(device_type=_DL_DEVICE_CPU, device_id=0),
                ndim=rank,
                dtype=_DLDataType(code=code, bits=bits, lanes=lanes),
                shape=self._shape_arr if rank > 0 else ctypes.POINTER(ctypes.c_int64)(),
                strides=self._strides_arr if rank > 0 else ctypes.POINTER(ctypes.c_int64)(),
                byte_offset=0,
            ),
            manager_ctx=ctypes.c_void_p(export_id),
            deleter=_dlpack_export_deleter,
        )

    def release(self) -> None:
        with self._lock:
            owner = self._owner
            self._owner = None
        if owner is not None:
            owner.release()


_DLPACK_EXPORTS_LOCK = threading.Lock()
_NEXT_DLPACK_EXPORT_ID: int = 1
_ACTIVE_DLPACK_EXPORTS: dict[int, _DLPackExportHandle] = {}


def _dlpack_export_deleter_impl(managed_ptr: Any) -> None:
    try:
        if not managed_ptr:
            return
        lock = _DLPACK_EXPORTS_LOCK
        active = _ACTIVE_DLPACK_EXPORTS
        if lock is None or active is None:
            return
        export_id = int(managed_ptr.contents.manager_ctx or 0)
        if not export_id:
            return
        with lock:
            handle = active.pop(export_id, None)
        if handle is not None:
            handle.release()
    except Exception:
        pass


def _dlpack_capsule_destructor_impl(raw_capsule: int) -> None:
    try:
        is_valid = _pycapsule_is_valid_raw
        get_ptr = _pycapsule_get_pointer_raw
        ct = ctypes
        cap_name = _DLPACK_CAPSULE_NAME
        managed_cls = _DLManagedTensor
        if (
            is_valid is None
            or get_ptr is None
            or ct is None
            or cap_name is None
            or managed_cls is None
        ):
            return
        if not is_valid(raw_capsule, cap_name):
            return
        ptr = get_ptr(raw_capsule, cap_name)
        if not ptr:
            return
        managed_ptr = ct.cast(ptr, ct.POINTER(managed_cls))
        deleter = managed_ptr.contents.deleter
        if deleter:
            deleter(managed_ptr)
    except Exception:
        pass


_dlpack_export_deleter: Any = _DLManagedTensorDeleter(_dlpack_export_deleter_impl)
_dlpack_capsule_destructor: Any = _PyCapsuleDestructor(_dlpack_capsule_destructor_impl)


class CastForgeTensor:
    """Zero-copy wrapper around a native CastForge output tensor supporting DLPack and NumPy."""

    def __init__(
        self,
        owner: _NativeTensorBatchOwner,
        data_ptr: int,
        byte_len: int,
        shape: tuple[int, ...],
        dtype_code: int,
    ) -> None:
        owner.acquire()
        self._lock = threading.Lock()
        self._owner: _NativeTensorBatchOwner | None = owner
        self._data_ptr: int = data_ptr
        self._byte_len: int = byte_len
        self._shape: tuple[int, ...] = shape
        self._dtype: CastForgeDType = CastForgeDType(dtype_code)

    def _require_open(self) -> _NativeTensorBatchOwner:
        with self._lock:
            owner = self._owner
        if owner is None:
            raise CastForgeInvalidStateError("CastForgeTensor is closed")
        return owner

    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor dimension extents."""
        return self._shape

    @property
    def dtype(self) -> CastForgeDType:
        """CastForge element data type tag."""
        return self._dtype

    @property
    def byte_len(self) -> int:
        """Total contiguous buffer size in bytes."""
        return self._byte_len

    def close(self) -> None:
        """Release this wrapper's reference to the underlying native output batch."""
        with self._lock:
            owner = self._owner
            self._owner = None
        if owner is not None:
            owner.release()

    def __enter__(self) -> CastForgeTensor:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __dlpack_device__(self) -> tuple[int, int]:
        """Return the DLPack device tuple `(kDLCPU, 0)`."""
        return (_DL_DEVICE_CPU, 0)

    def __dlpack__(
        self,
        *,
        stream: Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """Export a zero-copy DLPack `dltensor` PyCapsule backed by the native output buffer."""
        _ = (stream, max_version)
        owner = self._require_open()
        if dl_device is not None and tuple(dl_device) != (_DL_DEVICE_CPU, 0):
            raise ValueError(
                f"Unsupported DLPack target device {dl_device}; only CPU (1, 0) is supported"
            )
        if copy is True:
            raise ValueError(
                "CastForgeTensor.__dlpack__ only supports zero-copy export (copy=False or None)"
            )

        dl_dtype = _DTYPE_TO_DLPACK.get(int(self._dtype))
        if dl_dtype is None:
            raise TypeError(f"CastForgeDType.{self._dtype.name} is not supported for DLPack export")

        global _NEXT_DLPACK_EXPORT_ID
        with _DLPACK_EXPORTS_LOCK:
            export_id = _NEXT_DLPACK_EXPORT_ID
            _NEXT_DLPACK_EXPORT_ID += 1
            handle = _DLPackExportHandle(
                owner=owner,
                data_ptr=self._data_ptr if self._byte_len > 0 else 0,
                shape=self._shape,
                dl_dtype=dl_dtype,
                export_id=export_id,
            )
            _ACTIVE_DLPACK_EXPORTS[export_id] = handle

        try:
            return _pycapsule_new(
                ctypes.addressof(handle.managed),
                _DLPACK_CAPSULE_NAME,
                _dlpack_capsule_destructor,
            )
        except BaseException:
            with _DLPACK_EXPORTS_LOCK:
                popped = _ACTIVE_DLPACK_EXPORTS.pop(export_id, None)
            if popped is not None:
                popped.release()
            raise

    def to_numpy(self, *, copy: bool = False) -> Any:
        """Return a zero-copy NumPy ndarray view (or a copy when `copy=True`)."""
        owner = self._require_open()
        np_mod = _import_numpy()
        if np_mod is None:
            raise CastForgeUnsupportedError("NumPy is required for CastForgeTensor.to_numpy()")
        dtype_code = int(self._dtype)
        np_name = _DTYPE_TO_NP_NAME.get(dtype_code)
        typestr = _DTYPE_TO_ARRAY_TYPESTR.get(dtype_code)
        if np_name is None or typestr is None:
            raise TypeError(
                f"NumPy does not support CastForgeDType.{self._dtype.name}; "
                "use __dlpack__() instead"
            )
        if self._byte_len == 0 or not self._data_ptr:
            return np_mod.empty(self._shape, dtype=getattr(np_mod, np_name))
        view = np_mod.asarray(
            _ArrayInterfaceBuffer(
                data_ptr=self._data_ptr,
                shape=self._shape,
                typestr=typestr,
                owner=owner,
            )
        )
        return view.copy() if copy else view

    def __array__(self, dtype: Any | None = None, copy: bool | None = None) -> Any:
        """NumPy array protocol hook returning a zero-copy view when possible."""
        arr = self.to_numpy(copy=bool(copy))
        if dtype is not None:
            np_mod = _import_numpy()
            if copy is False and np_mod is not None and np_mod.dtype(dtype) != arr.dtype:
                raise ValueError(
                    f"Cannot cast CastForgeTensor from {arr.dtype} to {dtype} with copy=False"
                )
            arr = arr.astype(dtype, copy=bool(copy) if copy is not None else False)
        return arr

    def __repr__(self) -> str:
        status = "closed" if self._owner is None else "open"
        return (
            f"CastForgeTensor(shape={self._shape}, dtype={self._dtype.name}, "
            f"byte_len={self._byte_len}, status={status})"
        )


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
    intra_op_num_threads: int | None = None
    l2_tile_size: int | None = None
    prefetch_distance: int | None = None
    split_k: int | None = None
    loop_skew: bool | None = None
    double_buffer: bool | None = None
    simd_isa: str | None = None
    profile_ops: bool | None = None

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
            "intra_op_num_threads",
            "l2_tile_size",
            "prefetch_distance",
            "split_k",
            "loop_skew",
            "double_buffer",
            "simd_isa",
            "profile_ops",
        ):
            value = getattr(self, field_name)
            if value is not None:
                result[field_name] = value
        return result


ProviderEntry = str | tuple[str, Mapping[str, Any]] | Mapping[str, Any]

_VALID_PROVIDER_ALIASES: dict[str, str] = {
    "interpreter": "interpreter",
    "eval": "interpreter",
    "reference": "interpreter",
    "compiled": "compiled",
    "native": "compiled",
    "jit": "compiled",
    "wgpu": "wgpu",
    "wgsl": "wgpu",
}


def _normalize_provider_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise CastForgeInvalidArgumentError(
            "Invalid provider name: expected a string (one of: `interpreter`, `compiled`, `wgpu`)"
        )
    key = raw.strip().lower()
    canonical = _VALID_PROVIDER_ALIASES.get(key)
    if canonical is None:
        raise CastForgeInvalidArgumentError(
            f"Unknown execution provider `{raw}` "
            "(expected one of: `interpreter`, `compiled`, `wgpu`)"
        )
    return canonical


def _normalize_provider_options(opts: Any, idx: int) -> dict[str, Any]:
    if not isinstance(opts, Mapping):
        raise CastForgeInvalidArgumentError(
            f"Invalid options for providers[{idx}]: expected a mapping"
        )
    normalized: dict[str, Any] = {}
    for k, v in opts.items():
        if not isinstance(k, str) or not k.strip():
            raise CastForgeInvalidArgumentError(
                f"Invalid option key `{k!r}` in providers[{idx}]: expected non-empty string"
            )
        if v is None:
            continue
        normalized[k] = os.fspath(v) if isinstance(v, os.PathLike) else v
    return normalized


def _normalize_providers(providers: Any) -> list[str | dict[str, Any]]:
    if isinstance(providers, (str, bytes, bytearray)) or not isinstance(providers, Sequence):
        raise CastForgeInvalidArgumentError(
            "Invalid providers: expected a non-empty sequence of provider names or "
            "(name, options) entries (valid providers: `interpreter`, `compiled`, `wgpu`)"
        )
    if len(providers) == 0:
        raise CastForgeInvalidArgumentError(
            "Invalid providers: must not be empty "
            "(expected one or more of: `interpreter`, `compiled`, `wgpu`)"
        )
    result: list[str | dict[str, Any]] = []
    for idx, entry in enumerate(providers):
        if isinstance(entry, str):
            result.append(_normalize_provider_name(entry))
        elif isinstance(entry, tuple):
            if len(entry) != 2:
                raise CastForgeInvalidArgumentError(
                    f"Invalid providers[{idx}]: expected a (provider_name, options_dict) pair"
                )
            name, opts = entry
            canon = _normalize_provider_name(name)
            norm_opts = _normalize_provider_options(opts, idx)
            result.append({"name": canon, "options": norm_opts})
        elif isinstance(entry, Mapping):
            if "name" not in entry:
                raise CastForgeInvalidArgumentError(
                    f"Invalid providers[{idx}]: object entry must include a `name` key"
                )
            extra = set(entry.keys()) - {"name", "options"}
            if extra:
                extra_key = sorted(str(k) for k in extra)[0]
                raise CastForgeInvalidArgumentError(
                    f"Unknown key `{extra_key}` in providers[{idx}] "
                    "(expected only `name` and optional `options`)"
                )
            canon = _normalize_provider_name(entry["name"])
            raw_opts = entry.get("options")
            if raw_opts is None:
                result.append({"name": canon, "options": {}})
            else:
                result.append(
                    {"name": canon, "options": _normalize_provider_options(raw_opts, idx)}
                )
        else:
            raise CastForgeInvalidArgumentError(
                f"Invalid providers[{idx}]: expected a provider name string, "
                "(name, options) tuple, or {'name': ..., 'options': ...} mapping"
            )
    return result


def _is_non_default_execution_mode(mode: str | None) -> bool:
    if mode is None:
        return False
    if not isinstance(mode, str):
        return True
    return mode.strip().lower() not in ("", "interpreter", "eval", "reference")


def _validate_profile_max_spans(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CastForgeInvalidArgumentError(
            f"Invalid profile_max_spans: expected an integer >= 1, got {value!r}"
        )
    return value


@dataclass
class SessionOptions:
    """Reusable session configuration options for `InferenceSession` and `CastForge`."""

    execution_mode: str | None = None
    providers: Sequence[ProviderEntry] | None = None
    config: TargetConfig | Mapping[str, Any] | None = None
    arch: str | None = None
    intra_op_num_threads: int | None = None
    cache_dir: str | os.PathLike[str] | None = None
    no_cache: bool | None = None
    device: str | None = None
    allow_cpu_fallback: bool | None = None
    allow_lossy_narrowing: bool | None = None
    free_dim_overrides: Mapping[str, int] | None = None
    shape_cache_size: int | None = None
    enable_profiling: bool | None = None
    profile_file_prefix: str | os.PathLike[str] | None = None
    profile_max_spans: int | None = None
    pipeline: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize explicitly configured (non-None) `config_json` fields to a JSON-ready dict."""
        result: dict[str, Any] = {}
        if isinstance(self.config, TargetConfig):
            result.update(self.config.to_dict())
        elif self.config is not None:
            result.update({k: v for k, v in self.config.items() if v is not None})
        if self.arch is not None:
            result["arch"] = self.arch
        if self.intra_op_num_threads is not None:
            result["intra_op_num_threads"] = self.intra_op_num_threads
        if self.cache_dir is not None:
            result["cache_dir"] = os.fspath(self.cache_dir)
        if self.no_cache is not None:
            result["no_cache"] = self.no_cache
        if self.device is not None:
            result["device"] = self.device
        if self.allow_cpu_fallback is not None:
            result["allow_cpu_fallback"] = self.allow_cpu_fallback
        if self.allow_lossy_narrowing is not None:
            result["allow_lossy_narrowing"] = self.allow_lossy_narrowing
        if self.free_dim_overrides is not None:
            result["free_dim_overrides"] = dict(self.free_dim_overrides)
        if self.shape_cache_size is not None:
            result["shape_cache_size"] = self.shape_cache_size
        if self.enable_profiling is not None:
            result["enable_profiling"] = self.enable_profiling
        if self.profile_file_prefix is not None:
            result["profile_file_prefix"] = os.fspath(self.profile_file_prefix)
        if self.profile_max_spans is not None:
            result["profile_max_spans"] = _validate_profile_max_spans(self.profile_max_spans)
        if self.providers is not None:
            if _is_non_default_execution_mode(self.execution_mode):
                raise CastForgeInvalidArgumentError(
                    "Invalid session config: non-default `execution_mode` "
                    f"(`{self.execution_mode}`) and `providers` cannot both be set"
                )
            result["providers"] = _normalize_providers(self.providers)
        elif self.execution_mode is not None:
            result["execution_mode"] = self.execution_mode
        return result


def _default_lib_name() -> str:
    sys_name = platform.system().lower()
    if sys_name != "linux":
        raise CastForgeUnsupportedError(
            f"Unsupported host `{sys_name}`; CastForge supports Linux only."
        )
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
            msg = _format_load_error(resolved, searched, exc)
            lower_exc = str(exc).lower()
            if (
                exc.errno == errno.ENOENT
                or "no such file" in lower_exc
                or "cannot open shared object file" in lower_exc
            ):
                raise CastForgeNotFoundError(msg) from exc
            raise CastForgeIOError(msg) from exc

        self._lib_path = resolved
        self._bind_symbols()

        abi = self.abi_version()
        if abi != SUPPORTED_ABI_VERSION:
            raise CastForgeUnsupportedError(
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

            if hasattr(self._lib, "castforge_export_model_with_options"):
                self._lib.castforge_export_model_with_options.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_export_model_with_options.restype = ctypes.c_int32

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

            if hasattr(self._lib, "castforge_session_create_from_file"):
                self._lib.castforge_session_create_from_file.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_create_from_file.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_session_create_from_bytes"):
                self._lib.castforge_session_create_from_bytes.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_create_from_bytes.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_session_create_from_lib"):
                self._lib.castforge_session_create_from_lib.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_create_from_lib.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_session_create_from_lib_with_config"):
                self._lib.castforge_session_create_from_lib_with_config.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_create_from_lib_with_config.restype = ctypes.c_int32

            self._lib.castforge_session_destroy.argtypes = [ctypes.c_void_p]
            self._lib.castforge_session_destroy.restype = None

            self._lib.castforge_session_metadata.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_session_metadata.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_session_end_profiling"):
                self._lib.castforge_session_end_profiling.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_end_profiling.restype = ctypes.c_int32

            self._lib.castforge_session_run.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_CTensor),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(_CTensor)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._lib.castforge_session_run.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_session_run_into"):
                self._lib.castforge_session_run_into.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_CTensor),
                    ctypes.c_size_t,
                    ctypes.POINTER(_CTensor),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_session_run_into.restype = ctypes.c_int32

            self._lib.castforge_free_tensors.argtypes = [
                ctypes.POINTER(_CTensor),
                ctypes.c_size_t,
            ]
            self._lib.castforge_free_tensors.restype = None

            if hasattr(self._lib, "castforge_last_error_code"):
                self._lib.castforge_last_error_code.argtypes = []
                self._lib.castforge_last_error_code.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_status_name"):
                self._lib.castforge_status_name.argtypes = [ctypes.c_int32]
                self._lib.castforge_status_name.restype = ctypes.c_char_p

            if hasattr(self._lib, "castforge_list_devices"):
                self._lib.castforge_list_devices.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_list_devices.restype = ctypes.c_int32

            if hasattr(self._lib, "castforge_available_providers"):
                self._lib.castforge_available_providers.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                self._lib.castforge_available_providers.restype = ctypes.c_int32
        except AttributeError as exc:
            raise CastForgeUnsupportedError(
                f"Loaded native library `{self._lib_path}` is missing required CastForge C ABI "
                f"symbols ({exc}). Rebuild with `cargo build -p castforge-capi --release` or "
                "reinstall `castforge`."
            ) from exc

    def abi_version(self) -> int:
        return int(self._lib.castforge_abi_version())

    def version(self) -> str:
        raw = self._lib.castforge_version()
        return raw.decode("utf-8") if raw else "unknown"

    def last_error_code(self) -> CastForgeStatus | int:
        """Return the last thread-local FFI status code recorded on the current thread."""
        if not hasattr(self._lib, "castforge_last_error_code"):
            return CastForgeStatus.OK
        raw = int(self._lib.castforge_last_error_code())
        try:
            return CastForgeStatus(raw)
        except ValueError:
            return raw

    def status_name(self, code: CastForgeStatus | int) -> str:
        """Return the canonical C status name for `code` (e.g. `CASTFORGE_ERR_NOT_FOUND`)."""
        int_code = int(code)
        if hasattr(self._lib, "castforge_status_name"):
            raw: bytes | None = self._lib.castforge_status_name(int_code)
            if raw:
                return raw.decode("ascii")
        return _STATUS_NAMES.get(int_code, "CASTFORGE_ERR_UNKNOWN")

    def _raise_ffi_error(
        self,
        rc: int,
        out_err: ctypes.c_void_p,
        fn_name: str,
    ) -> NoReturn:
        err_msg = self._take_string(out_err)
        code_name = self.status_name(rc)
        raise _make_error(
            rc,
            err_msg or f"{fn_name} failed ({code_name}, rc={rc})",
            code_name=code_name,
        )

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
                self._raise_ffi_error(rc, out_err, "castforge_optimize_mlir")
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
                    self._raise_ffi_error(rc, out_err, "castforge_compile_mlir")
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
                self._raise_ffi_error(rc, out_err, "castforge_compile_mlir_with_config")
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
                self._raise_ffi_error(rc, out_err, "castforge_import_model")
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
        gguf_type: str | None = None,
        gguf_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Export an MLIR module to `gguf`, `onnx`, `onnx-json`, or `safetensors`."""
        src_bytes = self._encode_c_str(mlir_source, "mlir_source")
        out_bytes = self._encode_c_str(os.fspath(output_path), "output_path")
        fmt_bytes = self._encode_optional_c_str(format, "format")
        pipe_bytes = self._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._encode_optional_c_str(weights_path, "weights_path")
        out_err = ctypes.c_void_p()
        try:
            if gguf_type is None and gguf_options is None:
                rc = self._lib.castforge_export_model(
                    src_bytes,
                    out_bytes,
                    fmt_bytes,
                    pipe_bytes,
                    w_bytes,
                    ctypes.byref(out_err),
                )
                fn_name = "castforge_export_model"
            else:
                if not hasattr(self._lib, "castforge_export_model_with_options"):
                    raise CastForgeUnsupportedError(
                        "Loaded libcastforge does not export `castforge_export_model_with_options`"
                    )
                opts: dict[str, Any] = dict(gguf_options) if gguf_options is not None else {}
                if gguf_type is not None:
                    if any(k in opts for k in ("gguf_type", "target_type", "type")):
                        raise CastForgeInvalidArgumentError(
                            "Specify either `gguf_type` or `gguf_type`/`target_type`/`type` "
                            "in `gguf_options`, not both."
                        )
                    opts["gguf_type"] = gguf_type
                opts_bytes = self._encode_c_str(json.dumps(opts), "gguf_options")
                rc = self._lib.castforge_export_model_with_options(
                    src_bytes,
                    out_bytes,
                    fmt_bytes,
                    pipe_bytes,
                    w_bytes,
                    opts_bytes,
                    ctypes.byref(out_err),
                )
                fn_name = "castforge_export_model_with_options"
            if rc != 0:
                self._raise_ffi_error(rc, out_err, fn_name)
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
                self._raise_ffi_error(rc, out_err, "castforge_inspect_mlir")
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
                self._raise_ffi_error(rc, out_err, "castforge_run_mlir")
            raw_json = self._take_string(out_result)
            return json.loads(raw_json) if raw_json else {}
        finally:
            self._free_ptr(out_result)
            self._free_ptr(out_err)

    def list_devices(self) -> list[dict[str, Any]]:
        """Enumerate live host `wgpu` GPU and software compute adapters."""
        if not hasattr(self._lib, "castforge_list_devices"):
            raise CastForgeUnsupportedError(
                "Loaded libcastforge does not export `castforge_list_devices`"
            )
        out_devices = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_list_devices(
                ctypes.byref(out_devices),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._raise_ffi_error(rc, out_err, "castforge_list_devices")
            raw_json = self._take_string(out_devices)
            payload: dict[str, Any] = json.loads(raw_json) if raw_json else {}
            devices = payload.get("devices", [])
            if not isinstance(devices, list) or not all(isinstance(d, dict) for d in devices):
                raise CastForgeRuntimeError(
                    "Invalid `castforge_list_devices` payload: expected `devices` list of objects"
                )
            return [dict(d) for d in devices]
        finally:
            self._free_ptr(out_devices)
            self._free_ptr(out_err)

    def get_available_providers(self) -> list[str]:
        """Return available execution providers on this host in priority order."""
        if not hasattr(self._lib, "castforge_available_providers"):
            raise CastForgeUnsupportedError(
                "Loaded libcastforge does not export `castforge_available_providers`"
            )
        out_providers = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._lib.castforge_available_providers(
                ctypes.byref(out_providers),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._raise_ffi_error(rc, out_err, "castforge_available_providers")
            raw_json = self._take_string(out_providers)
            parsed: Any = json.loads(raw_json) if raw_json else []
            if not isinstance(parsed, list) or not all(isinstance(p, str) for p in parsed):
                raise CastForgeRuntimeError(
                    "Invalid `castforge_available_providers` payload: expected list of strings"
                )
            return [str(p) for p in parsed]
        finally:
            self._free_ptr(out_providers)
            self._free_ptr(out_err)

    def create_session(
        self,
        model: str | bytes | os.PathLike[str],
        *,
        format: str | None = None,
        func: str | None = None,
        pipeline: str | None = None,
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        intra_op_num_threads: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        no_cache: bool | None = None,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_lossy_narrowing: bool | None = None,
        free_dim_overrides: Mapping[str, int] | None = None,
        shape_cache_size: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
    ) -> InferenceSession:
        """Create a reusable `InferenceSession` backed by this `CastForge` native library.

        `model` may be a filesystem path (`str` or `os.PathLike`), serialized model `bytes`,
        or an inline MLIR text string.
        """
        return InferenceSession(
            model,
            format=format,
            func=func,
            pipeline=pipeline,
            weights_path=weights_path,
            execution_mode=execution_mode,
            providers=providers,
            sess_options=sess_options,
            config=config,
            arch=arch,
            intra_op_num_threads=intra_op_num_threads,
            cache_dir=cache_dir,
            no_cache=no_cache,
            device=device,
            allow_cpu_fallback=allow_cpu_fallback,
            allow_lossy_narrowing=allow_lossy_narrowing,
            free_dim_overrides=free_dim_overrides,
            shape_cache_size=shape_cache_size,
            enable_profiling=enable_profiling,
            profile_file_prefix=profile_file_prefix,
            profile_max_spans=profile_max_spans,
            client=self,
        )


_MODEL_PATH_SUFFIXES: tuple[str, ...] = (
    ".onnx",
    ".onnx.json",
    ".gguf",
    ".mlir",
    ".mlirbc",
    ".safetensors",
    ".st",
    ".safetensors.index.json",
    "config.json",
)


def _looks_like_model_path(value: str) -> bool:
    """Return True when a single-line string resembles a model file path rather than MLIR."""
    if "\n" in value or "\r" in value or "\x00" in value:
        return False
    stripped = value.strip()
    if not stripped or "{" in stripped:
        return False
    lower = stripped.lower()
    if any(lower.endswith(suffix) for suffix in _MODEL_PATH_SUFFIXES):
        return True
    return stripped.startswith(("/", "./", "../", "~/"))


class InferenceSession:
    """Reusable CastForge inference session with binary tensor transport and N-D NumPy support."""

    @staticmethod
    def _resolve_pipeline(pipeline: str | None, sess_options: SessionOptions | None) -> str:
        if pipeline is not None:
            return pipeline
        if sess_options is not None:
            if not isinstance(sess_options, SessionOptions):
                raise CastForgeInvalidArgumentError(
                    f"Invalid sess_options: expected SessionOptions, got "
                    f"{type(sess_options).__name__}"
                )
            if sess_options.pipeline is not None:
                return sess_options.pipeline
        return ""

    @staticmethod
    def _build_session_config(
        *,
        execution_mode: str | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        intra_op_num_threads: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        no_cache: bool | None = None,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_lossy_narrowing: bool | None = None,
        free_dim_overrides: Mapping[str, int] | None = None,
        shape_cache_size: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
    ) -> dict[str, Any]:
        if sess_options is not None and not isinstance(sess_options, SessionOptions):
            raise CastForgeInvalidArgumentError(
                f"Invalid sess_options: expected SessionOptions, got {type(sess_options).__name__}"
            )

        cfg_dict: dict[str, Any] = {}
        if sess_options is not None and sess_options.config is not None:
            if isinstance(sess_options.config, TargetConfig):
                cfg_dict.update(sess_options.config.to_dict())
            else:
                cfg_dict.update({k: v for k, v in sess_options.config.items() if v is not None})
        if isinstance(config, TargetConfig):
            cfg_dict.update(config.to_dict())
        elif config is not None:
            cfg_dict.update({k: v for k, v in config.items() if v is not None})

        eff_arch = arch if arch is not None else (sess_options.arch if sess_options else None)
        eff_threads = (
            intra_op_num_threads
            if intra_op_num_threads is not None
            else (sess_options.intra_op_num_threads if sess_options else None)
        )
        eff_cache_dir = (
            cache_dir
            if cache_dir is not None
            else (sess_options.cache_dir if sess_options else None)
        )
        eff_no_cache = (
            no_cache if no_cache is not None else (sess_options.no_cache if sess_options else None)
        )
        eff_device = (
            device if device is not None else (sess_options.device if sess_options else None)
        )
        eff_cpu_fallback = (
            allow_cpu_fallback
            if allow_cpu_fallback is not None
            else (sess_options.allow_cpu_fallback if sess_options else None)
        )
        eff_lossy = (
            allow_lossy_narrowing
            if allow_lossy_narrowing is not None
            else (sess_options.allow_lossy_narrowing if sess_options else None)
        )
        eff_free_dims = (
            free_dim_overrides
            if free_dim_overrides is not None
            else (sess_options.free_dim_overrides if sess_options else None)
        )
        eff_shape_cache = (
            shape_cache_size
            if shape_cache_size is not None
            else (sess_options.shape_cache_size if sess_options else None)
        )
        eff_profiling = (
            enable_profiling
            if enable_profiling is not None
            else (
                sess_options.enable_profiling
                if sess_options is not None and sess_options.enable_profiling is not None
                else False
            )
        )
        eff_prefix = (
            profile_file_prefix
            if profile_file_prefix is not None
            else (sess_options.profile_file_prefix if sess_options else None)
        )
        eff_max_spans = (
            profile_max_spans
            if profile_max_spans is not None
            else (sess_options.profile_max_spans if sess_options else None)
        )
        eff_mode = (
            execution_mode
            if execution_mode is not None
            else (sess_options.execution_mode if sess_options else None)
        )
        eff_providers = (
            providers
            if providers is not None
            else (sess_options.providers if sess_options else None)
        )

        if eff_arch is not None:
            cfg_dict["arch"] = eff_arch
        if eff_threads is not None:
            if isinstance(eff_threads, bool) or not isinstance(eff_threads, int):
                raise CastForgeInvalidArgumentError(
                    "Invalid intra_op_num_threads: expected an integer >= 1"
                )
            cfg_dict["intra_op_num_threads"] = eff_threads
        if eff_cache_dir is not None:
            cfg_dict["cache_dir"] = os.fspath(eff_cache_dir)
        if eff_no_cache is not None:
            if not isinstance(eff_no_cache, bool):
                raise CastForgeInvalidArgumentError("Invalid no_cache: expected a boolean")
            cfg_dict["no_cache"] = eff_no_cache
        if cfg_dict.get("no_cache") is True:
            raw_cache_dir = cfg_dict.get("cache_dir")
            if isinstance(raw_cache_dir, str) and raw_cache_dir.strip():
                raise CastForgeInvalidArgumentError(
                    "Invalid session config: `no_cache` and `cache_dir` cannot both be set"
                )
        if eff_device is not None:
            if not isinstance(eff_device, str):
                raise CastForgeInvalidArgumentError("Invalid device: expected a string")
            cfg_dict["device"] = eff_device
        if eff_cpu_fallback is not None:
            if not isinstance(eff_cpu_fallback, bool):
                raise CastForgeInvalidArgumentError(
                    "Invalid allow_cpu_fallback: expected a boolean"
                )
            cfg_dict["allow_cpu_fallback"] = eff_cpu_fallback
        if eff_lossy is not None:
            if not isinstance(eff_lossy, bool):
                raise CastForgeInvalidArgumentError(
                    "Invalid allow_lossy_narrowing: expected a boolean"
                )
            cfg_dict["allow_lossy_narrowing"] = eff_lossy
        if eff_free_dims is not None:
            if not isinstance(eff_free_dims, Mapping):
                raise CastForgeInvalidArgumentError(
                    "Invalid free_dim_overrides: expected mapping of dimension names to "
                    "positive integers"
                )
            overrides_dict: dict[str, int] = {}
            for dim_name, dim_val in eff_free_dims.items():
                if not isinstance(dim_name, str) or not dim_name.strip():
                    raise CastForgeInvalidArgumentError(
                        "Invalid free_dim_overrides: dimension names must be non-empty strings"
                    )
                if isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0:
                    raise CastForgeInvalidArgumentError(
                        f"Invalid free_dim_overrides for dimension `{dim_name}`: "
                        f"expected positive integer (> 0), got {dim_val!r}"
                    )
                overrides_dict[dim_name.strip()] = dim_val
            cfg_dict["free_dim_overrides"] = overrides_dict
        if eff_shape_cache is not None:
            if (
                isinstance(eff_shape_cache, bool)
                or not isinstance(eff_shape_cache, int)
                or eff_shape_cache < 1
                or eff_shape_cache > 256
            ):
                raise CastForgeInvalidArgumentError(
                    "Invalid shape_cache_size: expected an integer in 1..=256"
                )
            cfg_dict["shape_cache_size"] = eff_shape_cache
        if not isinstance(eff_profiling, bool):
            raise CastForgeInvalidArgumentError("Invalid enable_profiling: expected a boolean")
        if eff_profiling:
            cfg_dict["enable_profiling"] = True
        if eff_prefix is not None:
            if not isinstance(eff_prefix, (str, os.PathLike)):
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: expected a string or PathLike"
                )
            prefix_str = os.fspath(eff_prefix)
            if "\x00" in prefix_str:
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: must not contain NUL bytes"
                )
            if not prefix_str.strip():
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: must not be empty"
                )
            cfg_dict["profile_file_prefix"] = prefix_str
        if eff_max_spans is not None:
            cfg_dict["profile_max_spans"] = _validate_profile_max_spans(eff_max_spans)

        if eff_providers is not None:
            if _is_non_default_execution_mode(eff_mode):
                raise CastForgeInvalidArgumentError(
                    "Invalid session config: non-default `execution_mode` "
                    f"(`{eff_mode}`) and `providers` cannot both be set"
                )
            cfg_dict["providers"] = _normalize_providers(eff_providers)
            cfg_dict.pop("execution_mode", None)
        else:
            if eff_mode is not None and not isinstance(eff_mode, str):
                raise CastForgeInvalidArgumentError("Invalid execution_mode: expected a string")
            cfg_dict["execution_mode"] = eff_mode if eff_mode is not None else "interpreter"
        return cfg_dict

    def _init_from_mlir_text(
        self,
        mlir_source: str,
        *,
        func: str | None,
        pipeline: str,
        weights_path: str | os.PathLike[str] | None,
        execution_mode: str,
        cfg_dict: dict[str, Any],
    ) -> None:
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
                self._client._raise_ffi_error(rc, out_err, "castforge_session_create")
            self._handle = out_sess
        finally:
            self._client._free_ptr(out_err)

        self._init_metadata(execution_mode)

    def _init_from_file(
        self,
        path: str | os.PathLike[str],
        *,
        format: str | None,
        func: str | None,
        pipeline: str,
        weights_path: str | os.PathLike[str] | None,
        execution_mode: str,
        cfg_dict: dict[str, Any],
    ) -> None:
        if not hasattr(self._client._lib, "castforge_session_create_from_file"):
            raise CastForgeUnsupportedError(
                "Loaded libcastforge does not export `castforge_session_create_from_file`"
            )
        path_bytes = self._client._encode_c_str(os.fspath(path), "path")
        fmt_bytes = self._client._encode_optional_c_str(format, "format")
        fn_bytes = self._client._encode_optional_c_str(func, "func")
        pipe_bytes = self._client._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._client._encode_optional_c_str(weights_path, "weights_path")
        cfg_bytes = self._client._encode_c_str(json.dumps(cfg_dict), "config")

        out_sess = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_create_from_file(
                path_bytes,
                fmt_bytes,
                fn_bytes,
                pipe_bytes,
                w_bytes,
                cfg_bytes,
                ctypes.byref(out_sess),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_create_from_file")
            self._handle = out_sess
        finally:
            self._client._free_ptr(out_err)

        self._init_metadata(execution_mode)

    def _init_from_bytes(
        self,
        data: bytes,
        *,
        format: str | None,
        func: str | None,
        pipeline: str,
        weights_path: str | os.PathLike[str] | None,
        execution_mode: str,
        cfg_dict: dict[str, Any],
    ) -> None:
        if not hasattr(self._client._lib, "castforge_session_create_from_bytes"):
            raise CastForgeUnsupportedError(
                "Loaded libcastforge does not export `castforge_session_create_from_bytes`"
            )
        fmt_bytes = self._client._encode_optional_c_str(format, "format")
        fn_bytes = self._client._encode_optional_c_str(func, "func")
        pipe_bytes = self._client._encode_c_str(pipeline, "pipeline") if pipeline else None
        w_bytes = self._client._encode_optional_c_str(weights_path, "weights_path")
        cfg_bytes = self._client._encode_c_str(json.dumps(cfg_dict), "config")

        out_sess = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_create_from_bytes(
                data,
                len(data),
                fmt_bytes,
                fn_bytes,
                pipe_bytes,
                w_bytes,
                cfg_bytes,
                ctypes.byref(out_sess),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_create_from_bytes")
            self._handle = out_sess
        finally:
            self._client._free_ptr(out_err)

        self._init_metadata(execution_mode)

    def __init__(
        self,
        model: str | bytes | os.PathLike[str],
        *,
        format: str | None = None,
        func: str | None = None,
        pipeline: str | None = None,
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        intra_op_num_threads: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        no_cache: bool | None = None,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_lossy_narrowing: bool | None = None,
        free_dim_overrides: Mapping[str, int] | None = None,
        shape_cache_size: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        client: CastForge | None = None,
    ) -> None:
        self._client = client if client is not None else CastForge(lib_path=lib_path)
        self._handle = ctypes.c_void_p()
        eff_pipeline = self._resolve_pipeline(pipeline, sess_options)
        cfg_dict = self._build_session_config(
            execution_mode=execution_mode,
            providers=providers,
            sess_options=sess_options,
            config=config,
            arch=arch,
            intra_op_num_threads=intra_op_num_threads,
            cache_dir=cache_dir,
            no_cache=no_cache,
            device=device,
            allow_cpu_fallback=allow_cpu_fallback,
            allow_lossy_narrowing=allow_lossy_narrowing,
            free_dim_overrides=free_dim_overrides,
            shape_cache_size=shape_cache_size,
            enable_profiling=enable_profiling,
            profile_file_prefix=profile_file_prefix,
            profile_max_spans=profile_max_spans,
        )
        default_mode = str(cfg_dict.get("execution_mode", "interpreter"))

        if isinstance(model, os.PathLike):
            self._init_from_file(
                model,
                format=format,
                func=func,
                pipeline=eff_pipeline,
                weights_path=weights_path,
                execution_mode=default_mode,
                cfg_dict=cfg_dict,
            )
            return

        if isinstance(model, (bytes, bytearray, memoryview)):
            self._init_from_bytes(
                bytes(model),
                format=format,
                func=func,
                pipeline=eff_pipeline,
                weights_path=weights_path,
                execution_mode=default_mode,
                cfg_dict=cfg_dict,
            )
            return

        if not isinstance(model, str):
            raise TypeError(
                "Expected model path (str | os.PathLike), inline MLIR (str), or serialized "
                f"bytes; got {type(model).__name__}"
            )

        if "\x00" in model:
            raise ValueError("model must not contain NUL bytes")

        path_exists = False
        if "\n" not in model and "\r" not in model:
            try:
                path_exists = os.path.exists(model)
            except OSError:
                path_exists = False

        if path_exists:
            self._init_from_file(
                model,
                format=format,
                func=func,
                pipeline=eff_pipeline,
                weights_path=weights_path,
                execution_mode=default_mode,
                cfg_dict=cfg_dict,
            )
            return

        norm_fmt = format.strip().lower() if format is not None else ""
        if (norm_fmt and norm_fmt not in ("mlir", "mlir-text")) or _looks_like_model_path(model):
            raise CastForgeNotFoundError(
                f"Model file not found: `{model}`. Pass an existing path, use "
                "`InferenceSession.from_bytes(...)` for in-memory buffers, or pass inline "
                "MLIR text."
            )

        self._init_from_mlir_text(
            model,
            func=func,
            pipeline=eff_pipeline,
            weights_path=weights_path,
            execution_mode=default_mode,
            cfg_dict=cfg_dict,
        )

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        format: str | None = None,
        func: str | None = None,
        pipeline: str | None = None,
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        intra_op_num_threads: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        no_cache: bool | None = None,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_lossy_narrowing: bool | None = None,
        free_dim_overrides: Mapping[str, int] | None = None,
        shape_cache_size: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        client: CastForge | None = None,
    ) -> InferenceSession:
        """Create an `InferenceSession` directly from a model file or directory on disk."""
        self = cls.__new__(cls)
        self._client = client if client is not None else CastForge(lib_path=lib_path)
        self._handle = ctypes.c_void_p()
        eff_pipeline = cls._resolve_pipeline(pipeline, sess_options)
        cfg_dict = cls._build_session_config(
            execution_mode=execution_mode,
            providers=providers,
            sess_options=sess_options,
            config=config,
            arch=arch,
            intra_op_num_threads=intra_op_num_threads,
            cache_dir=cache_dir,
            no_cache=no_cache,
            device=device,
            allow_cpu_fallback=allow_cpu_fallback,
            allow_lossy_narrowing=allow_lossy_narrowing,
            free_dim_overrides=free_dim_overrides,
            shape_cache_size=shape_cache_size,
            enable_profiling=enable_profiling,
            profile_file_prefix=profile_file_prefix,
            profile_max_spans=profile_max_spans,
        )
        self._init_from_file(
            path,
            format=format,
            func=func,
            pipeline=eff_pipeline,
            weights_path=weights_path,
            execution_mode=str(cfg_dict.get("execution_mode", "interpreter")),
            cfg_dict=cfg_dict,
        )
        return self

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        format: str | None = None,
        func: str | None = None,
        pipeline: str | None = None,
        weights_path: str | os.PathLike[str] | None = None,
        execution_mode: str | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        config: TargetConfig | Mapping[str, Any] | None = None,
        arch: str | None = None,
        intra_op_num_threads: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        no_cache: bool | None = None,
        device: str | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_lossy_narrowing: bool | None = None,
        free_dim_overrides: Mapping[str, int] | None = None,
        shape_cache_size: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        client: CastForge | None = None,
    ) -> InferenceSession:
        """Create an `InferenceSession` directly from an in-memory serialized model buffer."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like object for `data`; got {type(data).__name__}")
        self = cls.__new__(cls)
        self._client = client if client is not None else CastForge(lib_path=lib_path)
        self._handle = ctypes.c_void_p()
        eff_pipeline = cls._resolve_pipeline(pipeline, sess_options)
        cfg_dict = cls._build_session_config(
            execution_mode=execution_mode,
            providers=providers,
            sess_options=sess_options,
            config=config,
            arch=arch,
            intra_op_num_threads=intra_op_num_threads,
            cache_dir=cache_dir,
            no_cache=no_cache,
            device=device,
            allow_cpu_fallback=allow_cpu_fallback,
            allow_lossy_narrowing=allow_lossy_narrowing,
            free_dim_overrides=free_dim_overrides,
            shape_cache_size=shape_cache_size,
            enable_profiling=enable_profiling,
            profile_file_prefix=profile_file_prefix,
            profile_max_spans=profile_max_spans,
        )
        self._init_from_bytes(
            bytes(data),
            format=format,
            func=func,
            pipeline=eff_pipeline,
            weights_path=weights_path,
            execution_mode=str(cfg_dict.get("execution_mode", "interpreter")),
            cfg_dict=cfg_dict,
        )
        return self

    @classmethod
    def from_lib(
        cls,
        artifact_path: str | os.PathLike[str],
        *,
        metadata_path: str | os.PathLike[str] | None = None,
        providers: Sequence[ProviderEntry] | None = None,
        sess_options: SessionOptions | None = None,
        intra_op_num_threads: int | None = None,
        enable_profiling: bool | None = None,
        profile_file_prefix: str | os.PathLike[str] | None = None,
        profile_max_spans: int | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        client: CastForge | None = None,
    ) -> InferenceSession:
        """Load a precompiled `.so` artifact and JSON sidecar without MLIR or a C compiler."""
        if sess_options is not None and not isinstance(sess_options, SessionOptions):
            raise CastForgeInvalidArgumentError(
                f"Invalid sess_options: expected SessionOptions, got {type(sess_options).__name__}"
            )

        eff_providers = (
            providers
            if providers is not None
            else (sess_options.providers if sess_options else None)
        )
        compiled_provider_opts: dict[str, Any] = {}
        if eff_providers is not None:
            norm_providers = _normalize_providers(eff_providers)
            found_compiled = False
            for entry in norm_providers:
                if entry == "compiled":
                    found_compiled = True
                    break
                if isinstance(entry, dict) and entry.get("name") == "compiled":
                    found_compiled = True
                    raw_opts = entry.get("options")
                    if isinstance(raw_opts, dict):
                        compiled_provider_opts = dict(raw_opts)
                    break
            if not found_compiled:
                raise CastForgeUnsupportedError(
                    "InferenceSession.from_lib only supports the `compiled` execution provider; "
                    f"requested providers `{eff_providers!r}` did not include `compiled`"
                )

        eff_threads = (
            intra_op_num_threads
            if intra_op_num_threads is not None
            else compiled_provider_opts.get(
                "intra_op_num_threads",
                sess_options.intra_op_num_threads if sess_options else None,
            )
        )
        eff_profiling = (
            enable_profiling
            if enable_profiling is not None
            else (
                sess_options.enable_profiling
                if sess_options is not None and sess_options.enable_profiling is not None
                else False
            )
        )
        eff_prefix = (
            profile_file_prefix
            if profile_file_prefix is not None
            else (sess_options.profile_file_prefix if sess_options else None)
        )
        eff_max_spans = (
            profile_max_spans
            if profile_max_spans is not None
            else (sess_options.profile_max_spans if sess_options else None)
        )

        if eff_threads is not None and (
            isinstance(eff_threads, bool) or not isinstance(eff_threads, int)
        ):
            raise CastForgeInvalidArgumentError(
                "Invalid intra_op_num_threads: expected an integer >= 1"
            )
        if not isinstance(eff_profiling, bool):
            raise CastForgeInvalidArgumentError("Invalid enable_profiling: expected a boolean")
        lib_cfg: dict[str, Any] = {}
        if eff_threads is not None:
            lib_cfg["intra_op_num_threads"] = eff_threads
        if eff_profiling:
            lib_cfg["enable_profiling"] = True
        if eff_prefix is not None:
            if not isinstance(eff_prefix, (str, os.PathLike)):
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: expected a string or PathLike"
                )
            prefix_str = os.fspath(eff_prefix)
            if "\x00" in prefix_str:
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: must not contain NUL bytes"
                )
            if not prefix_str.strip():
                raise CastForgeInvalidArgumentError(
                    "Invalid profile_file_prefix: must not be empty"
                )
            lib_cfg["profile_file_prefix"] = prefix_str
        if eff_max_spans is not None:
            lib_cfg["profile_max_spans"] = _validate_profile_max_spans(eff_max_spans)

        self = cls.__new__(cls)
        self._client = client if client is not None else CastForge(lib_path=lib_path)
        self._handle = ctypes.c_void_p()

        art_bytes = self._client._encode_c_str(os.fspath(artifact_path), "artifact_path")
        meta_bytes = self._client._encode_optional_c_str(metadata_path, "metadata_path")
        out_sess = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            if lib_cfg:
                if not hasattr(self._client._lib, "castforge_session_create_from_lib_with_config"):
                    raise CastForgeUnsupportedError(
                        "Loaded libcastforge does not export "
                        "`castforge_session_create_from_lib_with_config`"
                    )
                cfg_bytes = self._client._encode_c_str(
                    json.dumps(lib_cfg),
                    "config_json",
                )
                rc = self._client._lib.castforge_session_create_from_lib_with_config(
                    art_bytes,
                    meta_bytes,
                    cfg_bytes,
                    ctypes.byref(out_sess),
                    ctypes.byref(out_err),
                )
                fn_label = "castforge_session_create_from_lib_with_config"
            else:
                if not hasattr(self._client._lib, "castforge_session_create_from_lib"):
                    raise CastForgeUnsupportedError(
                        "Loaded libcastforge does not export `castforge_session_create_from_lib`"
                    )
                rc = self._client._lib.castforge_session_create_from_lib(
                    art_bytes,
                    meta_bytes,
                    ctypes.byref(out_sess),
                    ctypes.byref(out_err),
                )
                fn_label = "castforge_session_create_from_lib"
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, fn_label)
            self._handle = out_sess
        finally:
            self._client._free_ptr(out_err)

        self._init_metadata("compiled")
        return self

    def _init_metadata(self, default_mode: str) -> None:
        meta = self._fetch_metadata()
        self._function_name: str = str(meta.get("function", ""))
        self._execution_mode: str = str(meta.get("execution_mode", default_mode))
        raw_providers = meta.get("providers")
        if isinstance(raw_providers, list) and all(isinstance(p, str) for p in raw_providers):
            self._providers: tuple[str, ...] = tuple(str(p) for p in raw_providers)
        else:
            self._providers = (self._execution_mode,)
        raw_provider_opts = meta.get("provider_options")
        if isinstance(raw_provider_opts, Mapping):
            parsed_opts: dict[str, dict[str, Any]] = {}
            for prov_name, prov_cfg in raw_provider_opts.items():
                if isinstance(prov_name, str) and isinstance(prov_cfg, Mapping):
                    parsed_opts[prov_name] = dict(prov_cfg)
            self._provider_options: dict[str, dict[str, Any]] = parsed_opts
        else:
            self._provider_options = {p: {} for p in self._providers}
        raw_fallbacks = meta.get("provider_fallbacks")
        parsed_fallbacks: list[dict[str, Any]] = []
        if isinstance(raw_fallbacks, list):
            for entry in raw_fallbacks:
                if isinstance(entry, Mapping):
                    prov = entry.get("provider")
                    status = entry.get("status")
                    status_code = entry.get("status_code")
                    error = entry.get("error")
                    if (
                        isinstance(prov, str)
                        and isinstance(status, str)
                        and isinstance(status_code, int)
                        and not isinstance(status_code, bool)
                        and isinstance(error, str)
                    ):
                        parsed_fallbacks.append(
                            {
                                "provider": prov,
                                "status": status,
                                "status_code": status_code,
                                "error": error,
                            }
                        )
        self._provider_fallbacks: tuple[dict[str, Any], ...] = tuple(parsed_fallbacks)
        raw_device_uri = meta.get("device_uri")
        self._device_uri: str | None = str(raw_device_uri) if raw_device_uri is not None else None
        raw_adapter_name = meta.get("adapter_name")
        self._adapter_name: str | None = (
            str(raw_adapter_name) if raw_adapter_name is not None else None
        )
        self._openmp_enabled: bool = bool(meta.get("openmp_enabled", False))
        raw_threads = meta.get("intra_op_num_threads")
        self._intra_op_num_threads: int | None = (
            int(raw_threads)
            if raw_threads is not None and not isinstance(raw_threads, bool)
            else None
        )
        self._inputs: tuple[TensorSpec, ...] = tuple(
            self._parse_spec(item) for item in meta.get("inputs", [])
        )
        self._outputs: tuple[TensorSpec, ...] = tuple(
            self._parse_spec(item) for item in meta.get("outputs", [])
        )
        self._np_mod: Any | None = _import_numpy()

    @staticmethod
    def _parse_spec(raw: Mapping[str, Any]) -> TensorSpec:
        shape = tuple(int(d) for d in raw["shape"])

        raw_dim_params = raw.get("dim_params")
        parsed_dim_params: tuple[str | None, ...] | None = None
        if raw_dim_params is not None:
            params_list: list[str | None] = []
            for entry in raw_dim_params:
                if entry is None or isinstance(entry, str):
                    params_list.append(entry)
                else:
                    raise CastForgeRuntimeError(
                        f"Invalid dim_params entry `{entry!r}` in session metadata"
                    )
            parsed_dim_params = tuple(params_list)

        raw_symbolic_shape = raw.get("symbolic_shape")
        if raw_symbolic_shape is not None:
            sym_list: list[int | str | None] = []
            for entry in raw_symbolic_shape:
                if entry is None or isinstance(entry, str):
                    sym_list.append(entry)
                elif isinstance(entry, int) and not isinstance(entry, bool):
                    sym_list.append(entry)
                else:
                    raise CastForgeRuntimeError(
                        f"Invalid symbolic_shape entry `{entry!r}` in session metadata"
                    )
            symbolic_shape: tuple[int | str | None, ...] = tuple(sym_list)
        elif parsed_dim_params is not None and len(parsed_dim_params) == len(shape):
            symbolic_shape = tuple(
                d if d >= 0 else param for d, param in zip(shape, parsed_dim_params, strict=True)
            )
        else:
            symbolic_shape = tuple(d if d >= 0 else None for d in shape)

        if parsed_dim_params is not None:
            dim_params = parsed_dim_params
        else:
            dim_params = tuple(d if isinstance(d, str) else None for d in symbolic_shape)

        return TensorSpec(
            name=str(raw["name"]),
            shape=shape,
            dtype=str(raw["dtype"]),
            dtype_code=int(raw["dtype_code"]),
            num_elements=int(raw["num_elements"]),
            byte_len=int(raw["byte_len"]),
            symbolic_shape=symbolic_shape,
            dim_params=dim_params,
        )

    def _fetch_metadata(self) -> dict[str, Any]:
        out_meta = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_metadata(
                self._handle,
                ctypes.byref(out_meta),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_metadata")
            raw_json = self._client._take_string(out_meta)
            parsed: dict[str, Any] = json.loads(raw_json) if raw_json else {}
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
        """Execution backend (`interpreter`, `compiled`, or `wgpu`)."""
        return self._execution_mode

    @property
    def device_uri(self) -> str | None:
        """Resolved `wgpu` device URI, or `None` for non-`wgpu` sessions."""
        return self._device_uri

    @property
    def adapter_name(self) -> str | None:
        """Resolved `wgpu` adapter name, or `None` for non-`wgpu` sessions."""
        return self._adapter_name

    @property
    def openmp_enabled(self) -> bool:
        """Whether OpenMP multi-threading is enabled for this session."""
        return self._openmp_enabled

    @property
    def intra_op_num_threads(self) -> int | None:
        """Configured intra-op thread count, or `None` if unset."""
        return self._intra_op_num_threads

    def get_inputs(self) -> list[TensorSpec]:
        """Return metadata specs for all session input tensors."""
        return list(self._inputs)

    def get_outputs(self) -> list[TensorSpec]:
        """Return metadata specs for all session output tensors."""
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        """Return the active execution provider(s) for this session."""
        return list(self._providers)

    def get_provider_options(self) -> dict[str, dict[str, Any]]:
        """Return a mapping from active provider name to its configured options."""
        return {k: dict(v) for k, v in self._provider_options.items()}

    def get_provider_fallbacks(self) -> list[dict[str, Any]]:
        """Return skipped provider failure diagnostics recorded during session creation."""
        return [dict(item) for item in self._provider_fallbacks]

    def close(self) -> None:
        """Release the native session handle, cached weights, and any compiled shared library."""
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            self._client._lib.castforge_session_destroy(handle)
            handle.value = None

    def __enter__(self) -> InferenceSession:
        if not self._handle.value:
            raise CastForgeInvalidStateError("InferenceSession is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_input_sequence(
        self, inputs: Sequence[Any] | Mapping[str, Any] | None
    ) -> list[Any]:
        if inputs is None:
            return []
        if isinstance(inputs, Mapping):
            exact_input_names = {spec.name for spec in self._inputs}
            stripped_counts: dict[str, int] = {}
            for spec in self._inputs:
                s = spec.name.lstrip("%")
                stripped_counts[s] = stripped_counts.get(s, 0) + 1
            ordered: list[Any] = []
            matched_keys: set[str] = set()
            for spec in self._inputs:
                stripped = spec.name.lstrip("%")
                has_exact = spec.name in inputs
                has_stripped = (
                    stripped != spec.name
                    and stripped not in exact_input_names
                    and stripped in inputs
                )
                if has_exact and has_stripped:
                    raise _CastForgeValueError(
                        f"Duplicate input keys `{spec.name}` and `{stripped}` provided for "
                        f"`@{self._function_name}`"
                    )
                if has_exact:
                    matched_keys.add(spec.name)
                    ordered.append(inputs[spec.name])
                elif has_stripped:
                    if stripped_counts.get(stripped, 0) > 1:
                        raise _CastForgeValueError(
                            f"Ambiguous input key `{stripped}` for `@{self._function_name}`"
                        )
                    matched_keys.add(stripped)
                    ordered.append(inputs[stripped])
                else:
                    raise KeyError(
                        f"Missing required input `{spec.name}` (or `{stripped}`) for "
                        f"`@{self._function_name}`"
                    )
            unexpected = [key for key in inputs if key not in matched_keys]
            if unexpected:
                unexpected_str = ", ".join(repr(key) for key in unexpected)
                raise _CastForgeValueError(
                    f"Unexpected input key(s) {unexpected_str} for `@{self._function_name}`"
                )
            return ordered
        return list(inputs)

    def _resolve_output_indices(self, output_names: Sequence[str] | None) -> list[int] | None:
        if output_names is None:
            return None
        if isinstance(output_names, (str, bytes, bytearray, memoryview)) or not isinstance(
            output_names, Sequence
        ):
            raise _CastForgeTypeError(
                "output_names must be a sequence of output name strings, not "
                f"{type(output_names).__name__}"
            )

        exact_matches: dict[str, list[int]] = {}
        stripped_matches: dict[str, list[int]] = {}
        for idx, spec in enumerate(self._outputs):
            exact_matches.setdefault(spec.name, []).append(idx)
            stripped_matches.setdefault(spec.name.lstrip("%"), []).append(idx)

        indices: list[int] = []
        for name in output_names:
            if not isinstance(name, str):
                raise _CastForgeTypeError(
                    f"output_names entries must be str, got {type(name).__name__}"
                )
            matches = exact_matches.get(name)
            if matches is not None:
                if len(matches) > 1:
                    raise _CastForgeValueError(
                        f"Ambiguous output name `{name}` for `@{self._function_name}` "
                        f"(matches indices {matches})"
                    )
                indices.append(matches[0])
                continue
            matches = stripped_matches.get(name)
            if matches is not None:
                if len(matches) > 1:
                    raise _CastForgeValueError(
                        f"Ambiguous output name `{name}` for `@{self._function_name}` "
                        f"(matches indices {matches})"
                    )
                indices.append(matches[0])
                continue
            available = [spec.name for spec in self._outputs]
            raise _CastForgeValueError(
                f"Unknown output name `{name}` for `@{self._function_name}`; "
                f"available outputs: {available}"
            )
        return indices

    @staticmethod
    def _prepare_dlpack_tensor(
        value: Any,
        spec: TensorSpec,
        keepalive: list[Any],
        *,
        role: str = "Input",
    ) -> tuple[_CTensor, tuple[int, ...], int, int]:
        device_info = value.__dlpack_device__()
        if not isinstance(device_info, tuple) or len(device_info) != 2:
            raise _CastForgeValueError(
                f"{role} `{spec.name}` __dlpack_device__() must return a "
                f"(device_type, device_id) tuple; got {device_info!r}"
            )
        device_type = int(device_info[0])
        if device_type != _DL_DEVICE_CPU:
            raise _CastForgeValueError(
                f"{role} `{spec.name}` resides on unsupported DLPack device_type={device_type}; "
                "only CPU (kDLCPU=1) is supported"
            )

        capsule = value.__dlpack__()
        if not _pycapsule_is_valid(capsule, _DLPACK_CAPSULE_NAME):
            raise _CastForgeValueError(
                f"{role} `{spec.name}` __dlpack__() did not return a valid `dltensor` PyCapsule"
            )
        raw_ptr = _pycapsule_get_pointer(capsule, _DLPACK_CAPSULE_NAME)
        if not raw_ptr:
            raise _CastForgeValueError(
                f"{role} `{spec.name}` DLPack capsule contains a NULL pointer"
            )

        if _pycapsule_set_name(capsule, _DLPACK_USED_CAPSULE_NAME) != 0:
            raise _CastForgeValueError(
                f"Failed to mark DLPack capsule for {role.lower()} `{spec.name}` as `used_dltensor`"
            )

        managed_ptr = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensor))
        imported = _ImportedDLPackTensor(managed_ptr, capsule)
        try:
            dl_tensor = managed_ptr.contents.dl_tensor
            if int(dl_tensor.device.device_type) != _DL_DEVICE_CPU:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` DLTensor resides on unsupported "
                    f"device_type={int(dl_tensor.device.device_type)}; "
                    "only CPU (kDLCPU=1) is supported"
                )

            ndim = int(dl_tensor.ndim)
            if ndim < 0:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` DLPack tensor has negative ndim={ndim}"
                )

            if ndim > 0 and not dl_tensor.shape:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` DLPack tensor has NULL shape pointer for ndim={ndim}"
                )
            shape = tuple(int(dl_tensor.shape[i]) for i in range(ndim)) if ndim > 0 else ()
            for axis, dim in enumerate(shape):
                if dim < 0:
                    raise _CastForgeValueError(
                        f"{role} `{spec.name}` DLPack tensor has negative dimension "
                        f"{dim} at axis {axis}"
                    )

            num_elements = math.prod(shape) if ndim > 0 else 1
            if ndim > 0 and num_elements > 0 and dl_tensor.strides:
                expected_stride = 1
                for axis in range(ndim - 1, -1, -1):
                    dim = shape[axis]
                    actual_stride = int(dl_tensor.strides[axis])
                    if dim > 1 and actual_stride != expected_stride:
                        actual_strides = tuple(int(dl_tensor.strides[i]) for i in range(ndim))
                        raise _CastForgeValueError(
                            f"{role} `{spec.name}` DLPack tensor must be C-contiguous; "
                            f"got shape={shape} with strides={actual_strides}"
                        )
                    expected_stride *= dim

            dl_code = int(dl_tensor.dtype.code)
            dl_bits = int(dl_tensor.dtype.bits)
            dl_lanes = int(dl_tensor.dtype.lanes)
            if dl_lanes != 1:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` DLPack tensor has unsupported lanes={dl_lanes}; "
                    "only lanes=1 is supported"
                )
            dtype_code = _DLPACK_TO_DTYPE.get((dl_code, dl_bits, dl_lanes))
            if dtype_code is None:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` has unsupported DLPack dtype "
                    f"(code={dl_code}, bits={dl_bits}, lanes={dl_lanes})"
                )
            if dtype_code == int(CastForgeDType.I64) and spec.dtype_code == int(
                CastForgeDType.INDEX
            ):
                dtype_code = int(CastForgeDType.INDEX)

            if dl_bits == 0 or dl_bits % 8 != 0:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` DLPack dtype bits={dl_bits} is not byte-aligned"
                )
            byte_len = num_elements * (dl_bits // 8)
            base_ptr = int(dl_tensor.data or 0)
            byte_offset = int(dl_tensor.byte_offset)
            if byte_len > 0:
                if base_ptr == 0:
                    raise _CastForgeValueError(
                        f"{role} `{spec.name}` DLPack tensor has NULL data pointer for "
                        f"{byte_len} bytes"
                    )
                data_ptr = base_ptr + byte_offset
            else:
                data_ptr = 0

            shape_arr = (ctypes.c_int64 * ndim)(*shape)
        except BaseException:
            imported.release()
            raise

        keepalive.append(imported)
        keepalive.append(shape_arr)
        ctensor = _CTensor(
            data=ctypes.c_void_p(data_ptr) if data_ptr else ctypes.c_void_p(),
            byte_len=byte_len,
            shape=shape_arr if ndim > 0 else ctypes.POINTER(ctypes.c_int64)(),
            rank=ndim,
            dtype=dtype_code,
        )
        return ctensor, shape, dtype_code, byte_len

    @staticmethod
    def _prepare_dlpack_input(
        value: Any,
        spec: TensorSpec,
        keepalive: list[Any],
    ) -> _CTensor:
        ctensor, _, _, _ = InferenceSession._prepare_dlpack_tensor(
            value, spec, keepalive, role="Input"
        )
        return ctensor

    @staticmethod
    def _prepare_input_tensor(
        value: Any,
        spec: TensorSpec,
        np_mod: Any | None,
        keepalive: list[Any],
        *,
        strict_zero_copy: bool = False,
    ) -> _CTensor:
        if np_mod is not None and isinstance(value, np_mod.ndarray):
            dtype_itemsize = getattr(value.dtype, "itemsize", None)
            if (dtype_itemsize is None or dtype_itemsize > 1) and not getattr(
                value.dtype, "isnative", True
            ):
                raise _CastForgeValueError(
                    f"Input `{spec.name}` NumPy array has non-native byte order "
                    f"(`{value.dtype}`); convert it to native byte order first (e.g. "
                    "`arr.astype(arr.dtype.newbyteorder('='), copy=False)` or "
                    "`np.asarray(arr, dtype=arr.dtype.name)`)"
                )
            if strict_zero_copy:
                if not value.flags.c_contiguous:
                    raise _CastForgeValueError(
                        f"Input `{spec.name}` NumPy array must be C-contiguous for zero-copy "
                        "IOBinding; convert it first with `np.ascontiguousarray(arr)`"
                    )
                arr = value
            elif getattr(getattr(value, "flags", None), "c_contiguous", False):
                arr = value
            else:
                arr = np_mod.ascontiguousarray(value)
            dtype_name = str(arr.dtype.name)
            dtype_code = _NP_NAME_TO_DTYPE.get(dtype_name)
            if dtype_code is None:
                raise _CastForgeTypeError(
                    f"Unsupported NumPy dtype `{dtype_name}` for CastForge tensor"
                )
            if dtype_code == int(CastForgeDType.I64) and spec.dtype_code == int(
                CastForgeDType.INDEX
            ):
                dtype_code = int(CastForgeDType.INDEX)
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

        if callable(getattr(value, "__dlpack__", None)) and callable(
            getattr(value, "__dlpack_device__", None)
        ):
            return InferenceSession._prepare_dlpack_input(value, spec, keepalive)

        try:
            mv = memoryview(value)
        except TypeError as exc:
            if np_mod is not None and not strict_zero_copy:
                np_name = _DTYPE_TO_NP_NAME.get(spec.dtype_code)
                arr = np_mod.ascontiguousarray(
                    value, dtype=getattr(np_mod, np_name) if np_name else None
                )
                return InferenceSession._prepare_input_tensor(arr, spec, np_mod, keepalive)
            raise _CastForgeTypeError(
                f"Input `{spec.name}` must be a DLPack tensor, NumPy ndarray, or Python "
                "buffer-protocol object (memoryview, array.array, bytes, bytearray); "
                f"got {type(value).__name__}"
            ) from exc

        try:
            is_raw_bytes = isinstance(value, (bytes, bytearray))
            if is_raw_bytes and spec.dtype_code != int(CastForgeDType.U8):
                if not all(dim >= 0 for dim in spec.shape):
                    raise _CastForgeValueError(
                        f"Input `{spec.name}` has dynamic shape {spec.shape}; raw "
                        f"{type(value).__name__} inputs require a static input shape (use a "
                        "typed shaped array, memoryview, NumPy ndarray, or DLPack tensor instead)"
                    )
                dtype_code = spec.dtype_code
                shape = spec.shape
            else:
                inferred = _dtype_from_format(
                    mv.format,
                    mv.itemsize,
                    role="Input",
                    name=spec.name,
                )
                dtype_code = inferred if inferred is not None else spec.dtype_code
                if dtype_code == int(CastForgeDType.I64) and spec.dtype_code == int(
                    CastForgeDType.INDEX
                ):
                    dtype_code = int(CastForgeDType.INDEX)
                shape = tuple(int(d) for d in mv.shape) if mv.shape is not None else ()

            if not mv.c_contiguous:
                if strict_zero_copy:
                    raise _CastForgeValueError(
                        f"Input `{spec.name}` buffer must be C-contiguous for zero-copy "
                        "IOBinding; copy it into a contiguous buffer first (e.g. "
                        "`bytearray(mv.tobytes())` or `np.ascontiguousarray(...)`)"
                    )
                raw_copy = mv.tobytes()
                byte_len = len(raw_copy)
                if byte_len > 0:
                    keepalive.append(raw_copy)
                    data_ptr = ctypes.cast(ctypes.c_char_p(raw_copy), ctypes.c_void_p).value or 0
                else:
                    data_ptr = 0
            elif mv.readonly:
                if strict_zero_copy:
                    raise _CastForgeValueError(
                        f"Input `{spec.name}` buffer must be writable for zero-copy IOBinding "
                        f"(got read-only {type(value).__name__}); pass a writable buffer such "
                        "as `bytearray`, `array.array`, writable `memoryview`, or a "
                        "C-contiguous NumPy ndarray"
                    )
                byte_len = int(mv.nbytes)
                if byte_len > 0:
                    c_buf = (ctypes.c_char * byte_len).from_buffer_copy(mv)
                    keepalive.append(c_buf)
                    data_ptr = ctypes.addressof(c_buf)
                else:
                    data_ptr = 0
            else:
                byte_len = int(mv.nbytes)
                if byte_len > 0:
                    flat_mv = mv.cast("B")
                    c_buf = (ctypes.c_char * byte_len).from_buffer(flat_mv)
                    keepalive.append(_OwnedMemoryView(flat_mv))
                    keepalive.append(c_buf)
                    data_ptr = ctypes.addressof(c_buf)
                else:
                    data_ptr = 0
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
    def _decode_output_tensor(
        tensor: _CTensor,
        batch_owner: _NativeTensorBatchOwner,
        np_mod: Any | None,
        output_format: str,
    ) -> Any:
        byte_len = int(tensor.byte_len)
        data_ptr = int(tensor.data or 0)
        rank = int(tensor.rank)
        shape = tuple(int(tensor.shape[i]) for i in range(rank)) if rank > 0 else ()
        dtype_code = int(tensor.dtype)

        if output_format in ("dlpack", "tensor") or (
            output_format == "auto" and dtype_code == int(CastForgeDType.BF16)
        ):
            return CastForgeTensor(
                owner=batch_owner,
                data_ptr=data_ptr,
                byte_len=byte_len,
                shape=shape,
                dtype_code=dtype_code,
            )

        if output_format == "numpy":
            np_name = _DTYPE_TO_NP_NAME.get(dtype_code)
            typestr = _DTYPE_TO_ARRAY_TYPESTR.get(dtype_code)
            if np_name is None or typestr is None:
                dtype_name = CastForgeDType(dtype_code).name
                raise _CastForgeTypeError(
                    f"NumPy does not support CastForgeDType.{dtype_name}; "
                    "use output_format='dlpack' instead"
                )

        if np_mod is not None:
            np_name = _DTYPE_TO_NP_NAME.get(dtype_code)
            typestr = _DTYPE_TO_ARRAY_TYPESTR.get(dtype_code)
            if np_name is not None and typestr is not None:
                if byte_len == 0 or not data_ptr:
                    return np_mod.empty(shape, dtype=getattr(np_mod, np_name))
                return np_mod.asarray(
                    _ArrayInterfaceBuffer(
                        data_ptr=data_ptr,
                        shape=shape,
                        typestr=typestr,
                        owner=batch_owner,
                    )
                )

        buf = bytearray(byte_len)
        if byte_len > 0 and data_ptr:
            ctypes.memmove((ctypes.c_char * byte_len).from_buffer(buf), data_ptr, byte_len)
        fmt = _DTYPE_TO_STRUCT_FMT.get(dtype_code)
        mv_out: Any = memoryview(buf)
        if fmt is not None:
            return mv_out.cast(fmt, shape=shape)
        return mv_out

    def run(
        self,
        inputs: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        output_names: Sequence[str] | None = None,
        output_format: str = "auto",
        return_tensors: bool = False,
    ) -> list[Any]:
        """Run inference on DLPack tensors, N-D NumPy arrays, or buffer-protocol inputs."""
        if not self._handle.value:
            raise CastForgeInvalidStateError("InferenceSession is closed")

        resolved_format = "dlpack" if return_tensors else output_format
        if resolved_format not in ("auto", "numpy", "dlpack", "tensor"):
            raise _CastForgeValueError(
                f"Unsupported output_format `{output_format}`; "
                "expected 'auto', 'numpy', or 'dlpack'"
            )

        np_mod = self._np_mod
        if resolved_format == "numpy" and np_mod is None:
            raise CastForgeUnsupportedError("output_format='numpy' requires NumPy to be installed")

        selected_indices = self._resolve_output_indices(output_names)
        ordered_inputs = self._resolve_input_sequence(inputs)
        if len(ordered_inputs) != len(self._inputs):
            raise CastForgeInvalidArgumentError(
                f"Expected {len(self._inputs)} input tensor(s) for `@{self._function_name}` "
                f"but got {len(ordered_inputs)}"
            )

        keepalive: list[Any] = []
        out_ptr = ctypes.POINTER(_CTensor)()
        out_count = ctypes.c_size_t(0)
        out_err = ctypes.c_void_p()
        batch_owner: _NativeTensorBatchOwner | None = None
        try:
            c_inputs_list = [
                self._prepare_input_tensor(val, spec, np_mod, keepalive)
                for val, spec in zip(ordered_inputs, self._inputs, strict=True)
            ]

            c_inputs_arr: Any
            if c_inputs_list:
                c_inputs_arr = (_CTensor * len(c_inputs_list))(*c_inputs_list)
            else:
                c_inputs_arr = ctypes.POINTER(_CTensor)()

            rc = self._client._lib.castforge_session_run(
                self._handle,
                c_inputs_arr,
                len(c_inputs_list),
                ctypes.byref(out_ptr),
                ctypes.byref(out_count),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_run")

            count = int(out_count.value)
            if selected_indices is not None and not selected_indices:
                return []
            if count == 0 or not out_ptr:
                if selected_indices:
                    raise CastForgeInvalidArgumentError(
                        f"Selected output index {selected_indices[0]} out of range for 0 returned "
                        f"output tensor(s) from `@{self._function_name}`"
                    )
                return []

            if selected_indices is None:
                target_indices: Sequence[int] = range(count)
            else:
                for idx in selected_indices:
                    if idx < 0 or idx >= count:
                        raise CastForgeInvalidArgumentError(
                            f"Selected output index {idx} out of range for {count} returned "
                            f"output tensor(s) from `@{self._function_name}`"
                        )
                target_indices = selected_indices

            batch_owner = _NativeTensorBatchOwner(self._client._lib, out_ptr, count)
            results: list[Any] = []
            for idx in target_indices:
                results.append(
                    self._decode_output_tensor(out_ptr[idx], batch_owner, np_mod, resolved_format)
                )
            return results
        finally:
            if batch_owner is not None:
                batch_owner.release()
            elif out_ptr and out_count.value > 0:
                self._client._lib.castforge_free_tensors(out_ptr, out_count.value)
            for item in keepalive:
                if isinstance(item, (_ImportedDLPackTensor, _OwnedMemoryView)):
                    item.release()
            self._client._free_ptr(out_err)

    def end_profiling(self) -> str:
        """Finalize profiling, write Chrome Trace JSON to disk, and return its file path."""
        if not self._handle.value:
            raise CastForgeInvalidStateError("InferenceSession is closed")
        if not hasattr(self._client._lib, "castforge_session_end_profiling"):
            raise CastForgeUnsupportedError(
                "Loaded libcastforge does not export `castforge_session_end_profiling`"
            )
        out_path = ctypes.c_void_p()
        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_end_profiling(
                self._handle,
                ctypes.byref(out_path),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_end_profiling")
            path_str = self._client._take_string(out_path)
            if not path_str:
                raise CastForgeRuntimeError(
                    "castforge_session_end_profiling returned an empty path"
                )
            return path_str
        finally:
            self._client._free_ptr(out_path)
            self._client._free_ptr(out_err)

    @staticmethod
    def _validate_tensor_binding(
        spec: TensorSpec,
        dtype_code: int,
        shape: tuple[int, ...],
        byte_len: int,
        *,
        role: str = "Output",
    ) -> None:
        if dtype_code != spec.dtype_code:
            got_name = CastForgeDType(dtype_code).name.lower()
            raise _CastForgeValueError(
                f"{role} `{spec.name}` dtype mismatch: expected `{spec.dtype}`, got `{got_name}`"
            )
        if len(shape) != len(spec.shape):
            raise _CastForgeValueError(
                f"{role} `{spec.name}` rank mismatch: expected rank {len(spec.shape)} "
                f"(shape {spec.shape}), got rank {len(shape)} (shape {shape})"
            )
        for axis, (got, expected) in enumerate(zip(shape, spec.shape, strict=True)):
            if got < 0:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` has negative dimension {got} at axis {axis}"
                )
            if expected >= 0 and got != expected:
                raise _CastForgeValueError(
                    f"{role} `{spec.name}` shape mismatch: expected {spec.shape}, got {shape}"
                )
        if all(dim >= 0 for dim in spec.shape) and byte_len != spec.byte_len:
            raise _CastForgeValueError(
                f"{role} `{spec.name}` byte length mismatch: expected {spec.byte_len} bytes, "
                f"got {byte_len}"
            )

    @staticmethod
    def _validate_output_binding(
        spec: TensorSpec,
        dtype_code: int,
        shape: tuple[int, ...],
        byte_len: int,
    ) -> None:
        InferenceSession._validate_tensor_binding(spec, dtype_code, shape, byte_len, role="Output")

    @staticmethod
    def _prepare_output_tensor(
        value: Any,
        spec: TensorSpec,
        np_mod: Any | None,
        keepalive: list[Any],
    ) -> _CTensor:
        keepalive.append(value)

        if np_mod is not None and isinstance(value, np_mod.ndarray):
            if not value.flags.writeable:
                raise _CastForgeValueError(f"Output `{spec.name}` NumPy array must be writeable")
            if not value.flags.c_contiguous:
                raise _CastForgeValueError(f"Output `{spec.name}` NumPy array must be C-contiguous")
            dtype_itemsize = getattr(value.dtype, "itemsize", None)
            if (dtype_itemsize is None or dtype_itemsize > 1) and not getattr(
                value.dtype, "isnative", True
            ):
                raise _CastForgeValueError(
                    f"Output `{spec.name}` NumPy array has non-native byte order "
                    f"(`{value.dtype}`); allocate a native byte-order buffer first (e.g. "
                    "`dtype=arr.dtype.newbyteorder('=')` or `dtype=arr.dtype.name`)"
                )
            dtype_name = str(value.dtype.name)
            dtype_code = _NP_NAME_TO_DTYPE.get(dtype_name)
            if dtype_code is None:
                raise _CastForgeTypeError(
                    f"Unsupported NumPy dtype `{dtype_name}` for CastForge output tensor"
                )
            if dtype_code == int(CastForgeDType.I64) and spec.dtype_code == int(
                CastForgeDType.INDEX
            ):
                dtype_code = int(CastForgeDType.INDEX)
            shape = tuple(int(d) for d in value.shape)
            byte_len = int(value.nbytes)
            InferenceSession._validate_tensor_binding(
                spec, dtype_code, shape, byte_len, role="Output"
            )
            shape_arr = (ctypes.c_int64 * len(shape))(*shape)
            keepalive.append(shape_arr)
            return _CTensor(
                data=ctypes.c_void_p(int(value.ctypes.data)) if byte_len > 0 else ctypes.c_void_p(),
                byte_len=byte_len,
                shape=shape_arr if shape else ctypes.POINTER(ctypes.c_int64)(),
                rank=len(shape),
                dtype=dtype_code,
            )

        if callable(getattr(value, "__dlpack__", None)) and callable(
            getattr(value, "__dlpack_device__", None)
        ):
            flags = getattr(value, "flags", None)
            if getattr(flags, "writeable", None) is False:
                raise _CastForgeValueError(f"Output `{spec.name}` DLPack tensor must be writeable")
            probe_mv: memoryview | None = None
            try:
                probe_mv = memoryview(value)
            except TypeError:
                probe_mv = None
            if probe_mv is not None:
                try:
                    if probe_mv.readonly:
                        raise _CastForgeValueError(
                            f"Output `{spec.name}` DLPack buffer must be writable; got read-only "
                            f"{type(value).__name__}"
                        )
                finally:
                    probe_mv.release()
            ctensor, shape, dtype_code, byte_len = InferenceSession._prepare_dlpack_tensor(
                value, spec, keepalive, role="Output"
            )
            InferenceSession._validate_tensor_binding(
                spec, dtype_code, shape, byte_len, role="Output"
            )
            return ctensor

        try:
            mv = memoryview(value)
        except TypeError as exc:
            raise _CastForgeTypeError(
                f"Output `{spec.name}` must be a writable NumPy ndarray, CPU DLPack tensor, or "
                "writable Python buffer-protocol object (bytearray, memoryview, array.array); "
                f"got {type(value).__name__}"
            ) from exc

        try:
            if mv.readonly:
                raise _CastForgeValueError(
                    f"Output `{spec.name}` buffer must be writable; got read-only "
                    f"{type(value).__name__}"
                )
            if not mv.c_contiguous:
                raise _CastForgeValueError(f"Output `{spec.name}` buffer must be C-contiguous")

            byte_len = int(mv.nbytes)
            if isinstance(value, bytearray):
                if not all(dim >= 0 for dim in spec.shape):
                    raise _CastForgeValueError(
                        f"Output `{spec.name}` has dynamic shape {spec.shape}; raw bytearray "
                        "outputs require a static output shape (use a typed shaped array, "
                        "memoryview, NumPy ndarray, or DLPack tensor instead)"
                    )
                dtype_code = spec.dtype_code
                shape = spec.shape
            else:
                inferred = _dtype_from_format(
                    mv.format,
                    mv.itemsize,
                    role="Output",
                    name=spec.name,
                )
                dtype_code = inferred if inferred is not None else spec.dtype_code
                if dtype_code == int(CastForgeDType.I64) and spec.dtype_code == int(
                    CastForgeDType.INDEX
                ):
                    dtype_code = int(CastForgeDType.INDEX)
                shape = tuple(int(d) for d in mv.shape) if mv.shape is not None else ()

            InferenceSession._validate_tensor_binding(
                spec, dtype_code, shape, byte_len, role="Output"
            )

            if byte_len > 0:
                flat_mv = mv.cast("B")
                c_buf = (ctypes.c_char * byte_len).from_buffer(flat_mv)
                keepalive.append(_OwnedMemoryView(flat_mv))
                keepalive.append(c_buf)
                data_ptr = ctypes.addressof(c_buf)
            else:
                data_ptr = 0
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

    def io_binding(self) -> IOBinding:
        """Create a reusable ONNX Runtime-style `IOBinding` for preallocated inference runs."""
        if not self._handle.value:
            raise CastForgeInvalidStateError("InferenceSession is closed")
        return IOBinding(self)

    def run_with_iobinding(self, io_binding: IOBinding) -> None:
        """Execute this session using caller-preallocated buffers bound on `io_binding`."""
        if not self._handle.value:
            raise CastForgeInvalidStateError("InferenceSession is closed")
        if not isinstance(io_binding, IOBinding):
            raise _CastForgeTypeError(
                f"io_binding must be an IOBinding instance, got {type(io_binding).__name__}"
            )
        if io_binding._session is not self:
            raise _CastForgeValueError("IOBinding belongs to a different InferenceSession")
        if io_binding._closed:
            raise CastForgeInvalidStateError("IOBinding is closed")
        if not hasattr(self._client._lib, "castforge_session_run_into"):
            raise CastForgeUnsupportedError(
                f"Loaded native library `{self._client._lib_path}` does not export "
                "`castforge_session_run_into`. Rebuild with "
                "`cargo build -p castforge-capi --release` or reinstall `castforge`."
            )

        if io_binding._bound_inputs != len(self._inputs):
            for spec, slot in zip(self._inputs, io_binding._input_slots, strict=True):
                if slot is None:
                    raise CastForgeInvalidStateError(
                        f"Input `{spec.name}` is not bound on IOBinding for "
                        f"`@{self._function_name}`"
                    )
        if io_binding._bound_outputs != len(self._outputs):
            for spec, slot in zip(self._outputs, io_binding._output_slots, strict=True):
                if slot is None:
                    raise CastForgeInvalidStateError(
                        f"Output `{spec.name}` is not bound on IOBinding for "
                        f"`@{self._function_name}`"
                    )

        out_err = ctypes.c_void_p()
        try:
            rc = self._client._lib.castforge_session_run_into(
                self._handle,
                io_binding._c_inputs_arr,
                len(self._inputs),
                io_binding._c_outputs_arr,
                len(self._outputs),
                ctypes.byref(out_err),
            )
            if rc != 0:
                self._client._raise_ffi_error(rc, out_err, "castforge_session_run_into")
        finally:
            self._client._free_ptr(out_err)


class _OwnedMemoryView:
    """Wrapper for an internally created `memoryview` released on binding cleanup."""

    def __init__(self, view: memoryview) -> None:
        self._view: memoryview | None = view

    def release(self) -> None:
        view = self._view
        self._view = None
        if view is not None:
            view.release()


def _release_keepalive(keepalive: list[Any]) -> None:
    for item in keepalive:
        if isinstance(item, (_ImportedDLPackTensor, _OwnedMemoryView)):
            item.release()
    keepalive.clear()


class _BoundTensorSlot:
    """Owns cached C descriptor keepalive references for a single `IOBinding` tensor slot."""

    def __init__(self, buffer: Any, keepalive: list[Any]) -> None:
        self.buffer: Any = buffer
        self._keepalive: list[Any] = keepalive
        self._released: bool = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        _release_keepalive(self._keepalive)
        self.buffer = None


class IOBinding:
    """Reusable input/output buffer binding for zero-allocation `InferenceSession` runs.

    Created via `session.io_binding()` and executed via `session.run_with_iobinding(io_binding)`.
    Prepared C tensor descriptors, shape arrays, and strong buffer references are cached at bind
    time so repeated executions avoid per-step descriptor and output wrapper allocation.
    """

    def __init__(self, session: InferenceSession) -> None:
        self._session: InferenceSession = session
        self._input_exact_matches: dict[str, list[int]] = {}
        self._input_stripped_matches: dict[str, list[int]] = {}
        for idx, spec in enumerate(session._inputs):
            self._input_exact_matches.setdefault(spec.name, []).append(idx)
            self._input_stripped_matches.setdefault(spec.name.lstrip("%"), []).append(idx)
        self._output_exact_matches: dict[str, list[int]] = {}
        self._output_stripped_matches: dict[str, list[int]] = {}
        for idx, spec in enumerate(session._outputs):
            self._output_exact_matches.setdefault(spec.name, []).append(idx)
            self._output_stripped_matches.setdefault(spec.name.lstrip("%"), []).append(idx)

        self._input_slots: list[_BoundTensorSlot | None] = [None] * len(session._inputs)
        self._output_slots: list[_BoundTensorSlot | None] = [None] * len(session._outputs)
        self._bound_inputs: int = 0
        self._bound_outputs: int = 0
        self._c_inputs_arr: Any = (
            (_CTensor * len(session._inputs))() if session._inputs else ctypes.POINTER(_CTensor)()
        )
        self._c_outputs_arr: Any = (
            (_CTensor * len(session._outputs))() if session._outputs else ctypes.POINTER(_CTensor)()
        )
        self._closed: bool = False

    def _resolve_input_index(self, name: str) -> int:
        if not isinstance(name, str):
            raise _CastForgeTypeError(f"Input name must be str, got {type(name).__name__}")
        matches = self._input_exact_matches.get(name)
        if matches is not None:
            if len(matches) > 1:
                raise _CastForgeValueError(
                    f"Ambiguous input name `{name}` for `@{self._session._function_name}` "
                    f"(matches indices {matches})"
                )
            return matches[0]
        matches = self._input_stripped_matches.get(name.lstrip("%"))
        if matches is not None:
            if len(matches) > 1:
                raise _CastForgeValueError(
                    f"Ambiguous input name `{name}` for `@{self._session._function_name}` "
                    f"(matches indices {matches})"
                )
            return matches[0]
        valid = [spec.name for spec in self._session._inputs]
        raise KeyError(
            f"Unknown input `{name}` for `@{self._session._function_name}`; expected one of {valid}"
        )

    def _resolve_output_index(self, name: str) -> int:
        if not isinstance(name, str):
            raise _CastForgeTypeError(f"Output name must be str, got {type(name).__name__}")
        matches = self._output_exact_matches.get(name)
        if matches is not None:
            if len(matches) > 1:
                raise _CastForgeValueError(
                    f"Ambiguous output name `{name}` for `@{self._session._function_name}` "
                    f"(matches indices {matches})"
                )
            return matches[0]
        matches = self._output_stripped_matches.get(name.lstrip("%"))
        if matches is not None:
            if len(matches) > 1:
                raise _CastForgeValueError(
                    f"Ambiguous output name `{name}` for `@{self._session._function_name}` "
                    f"(matches indices {matches})"
                )
            return matches[0]
        valid = [spec.name for spec in self._session._outputs]
        raise KeyError(
            f"Unknown output `{name}` for `@{self._session._function_name}`; "
            f"expected one of {valid}"
        )

    def bind_cpu_input(self, name: str, value: Any) -> None:
        """Bind a CPU input tensor by name (NumPy ndarray, buffer-protocol object, or DLPack)."""
        if self._closed:
            raise CastForgeInvalidStateError("IOBinding is closed")
        idx = self._resolve_input_index(name)
        spec = self._session._inputs[idx]
        keepalive: list[Any] = [value]
        try:
            ctensor = InferenceSession._prepare_input_tensor(
                value,
                spec,
                self._session._np_mod,
                keepalive,
                strict_zero_copy=True,
            )
            rank = int(ctensor.rank)
            shape = tuple(int(ctensor.shape[i]) for i in range(rank)) if rank > 0 else ()
            InferenceSession._validate_tensor_binding(
                spec,
                int(ctensor.dtype),
                shape,
                int(ctensor.byte_len),
                role="Input",
            )
        except BaseException:
            _release_keepalive(keepalive)
            raise

        prev = self._input_slots[idx]
        if prev is not None:
            prev.release()
        else:
            self._bound_inputs += 1
        self._input_slots[idx] = _BoundTensorSlot(value, keepalive)
        self._c_inputs_arr[idx] = ctensor

    def bind_input(self, name: str, value: Any) -> None:
        """Bind an input tensor by name (alias for `bind_cpu_input`)."""
        self.bind_cpu_input(name, value)

    def bind_output(self, name: str, buffer: Any) -> None:
        """Bind a writable preallocated CPU output buffer by name."""
        if self._closed:
            raise CastForgeInvalidStateError("IOBinding is closed")
        idx = self._resolve_output_index(name)
        spec = self._session._outputs[idx]
        keepalive: list[Any] = []
        try:
            ctensor = InferenceSession._prepare_output_tensor(
                buffer, spec, self._session._np_mod, keepalive
            )
        except BaseException:
            _release_keepalive(keepalive)
            raise

        prev = self._output_slots[idx]
        if prev is not None:
            prev.release()
        else:
            self._bound_outputs += 1
        self._output_slots[idx] = _BoundTensorSlot(buffer, keepalive)
        self._c_outputs_arr[idx] = ctensor

    def clear_binding_inputs(self) -> None:
        """Release all bound input tensors and their keepalive handles."""
        for idx, slot in enumerate(self._input_slots):
            if slot is not None:
                slot.release()
                self._input_slots[idx] = None
        self._bound_inputs = 0

    def clear_binding_outputs(self) -> None:
        """Release all bound output buffers and their keepalive handles."""
        for idx, slot in enumerate(self._output_slots):
            if slot is not None:
                slot.release()
                self._output_slots[idx] = None
        self._bound_outputs = 0

    def get_outputs(self) -> list[Any]:
        """Return the bound output buffer objects in session output order."""
        if self._closed:
            raise CastForgeInvalidStateError("IOBinding is closed")
        out: list[Any] = []
        for spec, slot in zip(self._session._outputs, self._output_slots, strict=True):
            if slot is None:
                raise CastForgeInvalidStateError(
                    f"Output `{spec.name}` is not bound on IOBinding for "
                    f"`@{self._session._function_name}`"
                )
            out.append(slot.buffer)
        return out

    def close(self) -> None:
        """Release all bound input/output references and mark this binding closed."""
        if self._closed:
            return
        self._closed = True
        self.clear_binding_inputs()
        self.clear_binding_outputs()

    def __enter__(self) -> IOBinding:
        if self._closed:
            raise CastForgeInvalidStateError("IOBinding is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def list_devices(lib_path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """Enumerate live host `wgpu` GPU and software compute adapters."""
    return CastForge(lib_path=lib_path).list_devices()


def get_available_providers(lib_path: str | os.PathLike[str] | None = None) -> list[str]:
    """Return available execution providers on this host in priority order."""
    return CastForge(lib_path=lib_path).get_available_providers()


__all__ = [
    "CastForge",
    "CastForgeCompileError",
    "CastForgeDType",
    "CastForgeDeviceError",
    "CastForgeError",
    "CastForgeIOError",
    "CastForgeInvalidArgumentError",
    "CastForgeInvalidModelError",
    "CastForgeInvalidStateError",
    "CastForgeNotFoundError",
    "CastForgePanicError",
    "CastForgeRuntimeError",
    "CastForgeStatus",
    "CastForgeTensor",
    "CastForgeUnsupportedError",
    "IOBinding",
    "InferenceSession",
    "SUPPORTED_ABI_VERSION",
    "SessionOptions",
    "TargetConfig",
    "TensorSpec",
    "get_available_providers",
    "list_devices",
]
