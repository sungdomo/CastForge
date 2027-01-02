"""Integration tests for the CastForge Python ctypes SDK."""

from __future__ import annotations

import array
import ctypes
import gc
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

# Allow running directly from the repository without pre-installing the wheel.
_PY_ROOT = Path(__file__).resolve().parents[1]
if str(_PY_ROOT) not in sys.path:
    sys.path.append(str(_PY_ROOT))

import castforge  # noqa: E402
from castforge import (  # noqa: E402
    _DL_DEVICE_CPU,
    _DL_DTYPE_BFLOAT,
    _DL_DTYPE_BOOL,
    _DL_DTYPE_FLOAT,
    _DL_DTYPE_INT,
    _DLPACK_CAPSULE_NAME,
    _DLPACK_USED_CAPSULE_NAME,
    SUPPORTED_ABI_VERSION,
    CastForge,
    CastForgeCompileError,
    CastForgeDeviceError,
    CastForgeDType,
    CastForgeError,
    CastForgeInvalidArgumentError,
    CastForgeInvalidModelError,
    CastForgeInvalidStateError,
    CastForgeIOError,
    CastForgeNotFoundError,
    CastForgePanicError,
    CastForgeRuntimeError,
    CastForgeStatus,
    CastForgeTensor,
    CastForgeUnsupportedError,
    InferenceSession,
    IOBinding,
    SessionOptions,
    TargetConfig,
    TensorSpec,
    _DLDataType,
    _DLDevice,
    _DLManagedTensor,
    _DLManagedTensorDeleter,
    _DLTensor,
    _make_error,
    _pycapsule_get_pointer,
    _pycapsule_is_valid,
    _pycapsule_new,
    _pycapsule_set_name,
    _PyCapsuleDestructor,
    get_available_providers,
    list_devices,
)


def _try_import_numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


_NP = _try_import_numpy()

GEMM_MLIR = """\
module @gemm_mod {
  func.func @gemm(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    func.return %c : tensor<16x16xf32>
  }
}
"""

ADD_MLIR = """\
module @add_mod {
  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"""

WEIGHTED_MLIR = """\
module @weight_mod {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w = stablehlo.constant dense<2.0> : tensor<2x2xf32>
    %y = stablehlo.add %x, %w : tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"""

WEIGHTED_2D_RESOURCE_MLIR = """\
module @w2d_mod {
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %w = stablehlo.constant dense_resource<bias> : tensor<2x3xf32>
    %y = stablehlo.add %x, %w : tensor<2x3xf32>
    func.return %y : tensor<2x3xf32>
  }
}
"""

TENSOR_4D_MLIR = """\
module @t4d_mod {
  func.func @scale_add(%x: tensor<1x2x2x2xf32>, %y: tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32> {
    %z = stablehlo.add %x, %y : tensor<1x2x2x2xf32>
    func.return %z : tensor<1x2x2x2xf32>
  }
}
"""

BF16_ADD_MLIR = """\
module @bf16_mod {
  func.func @add_bf16(%a: tensor<4xbf16>, %b: tensor<4xbf16>) -> tensor<4xbf16> {
    %c = stablehlo.add %a, %b : tensor<4xbf16>
    func.return %c : tensor<4xbf16>
  }
}
"""

F16_ADD_MLIR = """\
module @f16_mod {
  func.func @add_f16(%a: tensor<4xf16>, %b: tensor<4xf16>) -> tensor<4xf16> {
    %c = stablehlo.add %a, %b : tensor<4xf16>
    func.return %c : tensor<4xf16>
  }
}
"""

I32_ADD_MLIR = """\
module @i32_mod {
  func.func @add_i32(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.add %a, %b : tensor<4xi32>
    func.return %c : tensor<4xi32>
  }
}
"""

I64_ADD_MLIR = """\
module @i64_mod {
  func.func @add_i64(%a: tensor<4xi64>, %b: tensor<4xi64>) -> tensor<4xi64> {
    %c = stablehlo.add %a, %b : tensor<4xi64>
    func.return %c : tensor<4xi64>
  }
}
"""

I1_ID_MLIR = """\
module @i1_mod {
  func.func @id_i1(%a: tensor<4xi1>) -> tensor<4xi1> {
    func.return %a : tensor<4xi1>
  }
}
"""

F32_2D_ID_MLIR = """\
module @f32_2d_mod {
  func.func @id_2d(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
    func.return %a : tensor<2x3xf32>
  }
}
"""

F32_1X4_ID_MLIR = """\
module @f32_1x4_mod {
  func.func @id_1x4(%a: tensor<1x4xf32>) -> tensor<1x4xf32> {
    func.return %a : tensor<1x4xf32>
  }
}
"""


def _f32_to_bf16_bytes(values: list[float]) -> bytes:
    out = bytearray()
    for val in values:
        out.extend(struct.pack("<f", val)[2:4])
    return bytes(out)


def _bf16_bytes_to_f32(raw: bytes) -> list[float]:
    return [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]


def _noop_capsule_dtor_impl(raw_cap: int) -> None:
    _ = raw_cap


_NOOP_CAPSULE_DTOR: Any = _PyCapsuleDestructor(_noop_capsule_dtor_impl)


class _MockDLPackTensor:
    """Minimal pure-Python DLPack producer for testing zero-copy import and error cases."""

    def __init__(
        self,
        raw_bytes: bytes,
        shape: tuple[int, ...],
        dl_dtype: tuple[int, int, int],
        *,
        device: tuple[int, int] = (_DL_DEVICE_CPU, 0),
        tensor_device: tuple[int, int] | None = None,
        strides: tuple[int, ...] | None = None,
        byte_offset: int = 0,
        capsule_name: bytes = _DLPACK_CAPSULE_NAME,
    ) -> None:
        self._buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        self.data_addr = ctypes.addressof(self._buf) + byte_offset
        self._shape = shape
        self._dl_dtype = dl_dtype
        self._device = device
        self._tensor_device = tensor_device if tensor_device is not None else device
        self._strides = strides
        self._byte_offset = byte_offset
        self._capsule_name = capsule_name
        self.dlpack_calls = 0
        self.deleter_calls = 0
        self._kept_structs: list[Any] = []

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._device

    def __dlpack__(self, *, stream: Any | None = None) -> Any:
        _ = stream
        self.dlpack_calls += 1
        rank = len(self._shape)
        shape_arr = (ctypes.c_int64 * rank)(*self._shape) if rank > 0 else None
        strides_arr = (
            (ctypes.c_int64 * rank)(*self._strides)
            if (self._strides is not None and rank > 0)
            else None
        )
        code, bits, lanes = self._dl_dtype
        dev_type, dev_id = self._tensor_device

        def _on_delete(managed_ptr: Any) -> None:
            _ = managed_ptr
            self.deleter_calls += 1

        deleter_cb = _DLManagedTensorDeleter(_on_delete)
        managed = _DLManagedTensor(
            dl_tensor=_DLTensor(
                data=ctypes.c_void_p(ctypes.addressof(self._buf))
                if len(self._buf) > 0
                else ctypes.c_void_p(),
                device=_DLDevice(device_type=dev_type, device_id=dev_id),
                ndim=rank,
                dtype=_DLDataType(code=code, bits=bits, lanes=lanes),
                shape=shape_arr if shape_arr is not None else ctypes.POINTER(ctypes.c_int64)(),
                strides=(
                    strides_arr if strides_arr is not None else ctypes.POINTER(ctypes.c_int64)()
                ),
                byte_offset=self._byte_offset,
            ),
            manager_ctx=ctypes.c_void_p(),
            deleter=deleter_cb,
        )
        self._kept_structs.append((shape_arr, strides_arr, deleter_cb, managed))
        return _pycapsule_new(
            ctypes.addressof(managed),
            self._capsule_name,
            _NOOP_CAPSULE_DTOR,
        )


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)


def _find_cli_binary() -> Path | None:
    env_cli = os.environ.get("CASTFORGE_CLI_PATH")
    if env_cli and Path(env_cli).is_file():
        return Path(env_cli)
    repo_root = _PY_ROOT.parents[1]
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / "castforge"
        if cand.is_file():
            return cand
    return None


class CastForgeSdkTests(unittest.TestCase):
    cf: CastForge

    @classmethod
    def setUpClass(cls) -> None:
        cls.cf = CastForge()

    def test_missing_library_raises_guided_error(self) -> None:
        bad_path = "/nonexistent/path/libcastforge.so"
        with self.assertRaises(CastForgeError) as ctx:
            CastForge(lib_path=bad_path)
        msg = str(ctx.exception)
        self.assertIn(bad_path, msg)
        self.assertIn("CASTFORGE_LIB_PATH", msg)
        self.assertIn("cargo build -p castforge-capi --release", msg)
        self.assertIn("pip install castforge", msg)

    def test_version_and_abi(self) -> None:
        self.assertEqual(self.cf.abi_version(), SUPPORTED_ABI_VERSION)
        self.assertTrue(len(self.cf.version()) > 0)

    def test_optimize(self) -> None:
        opt_mlir, telemetry = self.cf.optimize(ADD_MLIR, pipeline="O1")
        self.assertIn("func.func @add", opt_mlir)
        self.assertIsInstance(telemetry, list)

    def test_compile_with_arch_and_target_config_overrides(self) -> None:
        code_arch = self.cf.compile(GEMM_MLIR, target="c", pipeline="", arch="x86_64-avx2")
        self.assertIn("void gemm(", code_arch)

        cfg = TargetConfig(
            arch="x86_64-avx2",
            tile_m=8,
            tile_n=8,
            tile_k=8,
            unroll_factor=2,
            parallel=True,
            loop_order="mkn",
        )
        code_cfg = self.cf.compile(GEMM_MLIR, target="c", pipeline="", config=cfg)
        self.assertIn("void gemm(", code_cfg)

        cli = _find_cli_binary()
        if cli is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                mlir_path = Path(tmpdir) / "gemm.mlir"
                mlir_path.write_text(GEMM_MLIR, encoding="utf-8")

                cli_arch = subprocess.run(
                    [str(cli), "codegen", str(mlir_path), "-t", "c", "--arch", "x86_64-avx2"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertEqual(code_arch, cli_arch)

                cli_cfg = subprocess.run(
                    [
                        str(cli),
                        "codegen",
                        str(mlir_path),
                        "-t",
                        "c",
                        "--arch",
                        "x86_64-avx2",
                        "--tile-size",
                        "8",
                        "--unroll",
                        "2",
                        "--parallel",
                        "true",
                        "--loop-order",
                        "mkn",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertEqual(code_cfg, cli_cfg)

    def test_import_and_export_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fmt, filename in (
                ("gguf", "model.gguf"),
                ("onnx", "model.onnx"),
                ("onnx-json", "model.onnx.json"),
                ("safetensors", "weights.safetensors"),
            ):
                out_path = tmp / filename
                self.cf.export_model(WEIGHTED_MLIR, out_path, format=fmt)
                self.assertTrue(out_path.is_file())
                if fmt == "onnx":
                    self.assertFalse(out_path.read_bytes().startswith(b"{"))
                elif fmt == "onnx-json":
                    self.assertTrue(out_path.read_text(encoding="utf-8").lstrip().startswith("{"))
                imp_fmt = "onnx" if fmt == "onnx-json" else fmt
                imported = self.cf.import_model(out_path, format=imp_fmt)
                self.assertIn("module ", imported)

            hf_dir = tmp / "hf_model"
            hf_dir.mkdir()
            hf_cfg_path = hf_dir / "config.json"
            hf_cfg_path.write_text(
                json.dumps(
                    {
                        "model_type": "llama",
                        "hidden_size": 4,
                        "intermediate_size": 8,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 2,
                        "seq_len": 2,
                    }
                ),
                encoding="utf-8",
            )
            # First verify bare config.json fails without weights (strict import).
            with self.assertRaises(CastForgeError):
                self.cf.import_model(hf_cfg_path, format="hf_config")

            # Write a minimal valid SafeTensors checkpoint with all 7 layer-0 weights.
            import struct

            header: dict[str, dict[str, object]] = {}
            payload = bytearray()
            for name, shape in (
                ("model.layers.0.self_attn.q_proj.weight", [4, 4]),
                ("model.layers.0.self_attn.k_proj.weight", [4, 4]),
                ("model.layers.0.self_attn.v_proj.weight", [4, 4]),
                ("model.layers.0.self_attn.o_proj.weight", [4, 4]),
                ("model.layers.0.mlp.gate_proj.weight", [4, 8]),
                ("model.layers.0.mlp.up_proj.weight", [4, 8]),
                ("model.layers.0.mlp.down_proj.weight", [8, 4]),
            ):
                nbytes = shape[0] * shape[1] * 4
                start = len(payload)
                payload.extend(struct.pack(f"<{shape[0] * shape[1]}f", *([0.1] * (nbytes // 4))))
                header[name] = {
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, len(payload)],
                }
            hdr_bytes = json.dumps(header).encode("utf-8")
            (hf_dir / "model.safetensors").write_bytes(
                struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload
            )
            hf_mlir = self.cf.import_model(hf_cfg_path, format="hf_config")
            self.assertIn("func.func", hf_mlir)
            self.assertIn("dense_resource<", hf_mlir)

            with self.assertRaises(CastForgeError):
                self.cf.export_model(WEIGHTED_MLIR, tmp / "out.json", format="hf_config")

    def test_export_model_gguf_quantization_options(self) -> None:
        quant_mlir = """
module @py_gguf_quant {
  func.func @forward(%x: tensor<2x256xf32>) -> tensor<2x256xf32> {
    %w = stablehlo.constant dense<0.5> : tensor<2x256xf32>
    %b = stablehlo.constant dense<0.1> : tensor<256xf32>
    %y = stablehlo.add %x, %w : tensor<2x256xf32>
    func.return %y : tensor<2x256xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_q8 = tmp / "model_q8_0.gguf"
            self.cf.export_model(quant_mlir, out_q8, gguf_type="q8_0")
            self.assertTrue(out_q8.is_file())
            self.assertTrue(out_q8.read_bytes().startswith(b"GGUF"))
            imported_q8 = self.cf.import_model(out_q8, format="gguf")
            self.assertIn("module ", imported_q8)

            out_q4k = tmp / "model_q4_k_pure.gguf"
            self.cf.export_model(
                quant_mlir,
                out_q4k,
                gguf_type="q4_k",
                gguf_options={"pure": True, "leave_output_tensor": False},
            )
            self.assertTrue(out_q4k.is_file())
            self.assertTrue(out_q4k.read_bytes().startswith(b"GGUF"))

            with self.assertRaises(CastForgeError) as ctx:
                self.cf.export_model(quant_mlir, tmp / "bad.gguf", gguf_type="q99_bad")
            self.assertIn("q4_k", str(ctx.exception))
            self.assertIn("q8_0", str(ctx.exception))

            with self.assertRaises(CastForgeError):
                self.cf.export_model(
                    quant_mlir,
                    tmp / "mismatch.onnx",
                    format="onnx",
                    gguf_type="q4_k",
                )

    def test_inspect(self) -> None:
        report = self.cf.inspect(ADD_MLIR)
        self.assertEqual(report["name"], "add_mod")
        self.assertEqual(report["total_ops"], 1)
        self.assertEqual(report["op_histogram"]["stablehlo.add"], 1)
        self.assertIn("peak_activation_bytes", report)
        self.assertIn("total_flops", report)
        self.assertEqual(len(report["functions"]), 1)
        self.assertEqual(report["functions"][0]["name"], "add")

    def test_run_explicit_and_synthetic_inputs(self) -> None:
        res = self.cf.run(
            ADD_MLIR,
            func="add",
            inputs=[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]],
        )
        self.assertEqual(res["function"], "add")
        self.assertEqual(res["outputs"], [[11.0, 22.0, 33.0, 44.0]])

        synth = self.cf.run(ADD_MLIR)
        self.assertEqual(synth["function"], "add")
        self.assertEqual(len(synth["outputs"]), 1)
        self.assertEqual(len(synth["outputs"][0]), 4)

        with self.assertRaises(CastForgeError):
            self.cf.run(ADD_MLIR, func="does_not_exist")

    def test_session_metadata_cached_weights_and_modes_buffer_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = Path(tmpdir) / "bias.safetensors"
            bias = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
            _write_safetensors(weights_path, {"bias": ([2, 3], bias)})

            x_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            expected = [a + b for a, b in zip(x_vals, bias, strict=True)]
            ref = self.cf.run(
                WEIGHTED_2D_RESOURCE_MLIR,
                inputs=[x_vals],
                weights_path=weights_path,
            )["outputs"][0]
            self.assertEqual(ref, expected)

            for mode in ("interpreter", "compiled"):
                _write_safetensors(weights_path, {"bias": ([2, 3], bias)})
                with InferenceSession(
                    WEIGHTED_2D_RESOURCE_MLIR,
                    weights_path=weights_path,
                    execution_mode=mode,
                    client=self.cf,
                ) as sess:
                    self.assertEqual(sess.function_name, "forward")
                    self.assertEqual(sess.execution_mode, mode)
                    in_specs = sess.get_inputs()
                    out_specs = sess.get_outputs()
                    self.assertEqual(len(in_specs), 1)
                    self.assertEqual(len(out_specs), 1)
                    self.assertIsInstance(in_specs[0], TensorSpec)
                    self.assertEqual(in_specs[0].shape, (2, 3))
                    self.assertEqual(in_specs[0].dtype, "f32")
                    self.assertEqual(in_specs[0].dtype_code, int(CastForgeDType.F32))
                    self.assertEqual(out_specs[0].shape, (2, 3))
                    self.assertEqual(out_specs[0].dtype, "f32")

                    # Delete the weights file on disk to prove weights are cached in the session.
                    weights_path.unlink()
                    self.assertFalse(weights_path.exists())

                    x_mv = memoryview(array.array("f", x_vals)).cast("B").cast("f", shape=(2, 3))
                    for _ in range(3):
                        outs = sess.run([x_mv])
                        self.assertEqual(len(outs), 1)
                        out = outs[0]
                        self.assertEqual(tuple(out.shape), (2, 3))
                        flat = [float(v) for v in memoryview(out).cast("B").cast("f")]
                        for got, exp in zip(flat, ref, strict=True):
                            self.assertAlmostEqual(got, exp, places=5)

                    # Also test dict-keyed input lookup
                    outs_by_name = sess.run({"x": x_mv})
                    self.assertEqual(tuple(outs_by_name[0].shape), (2, 3))

                with self.assertRaises(CastForgeError):
                    sess.run([x_mv])

    def test_session_4d_buffers_and_validation_errors(self) -> None:
        a_vals = [float(i) for i in range(1, 9)]
        b_vals = [float(i * 10) for i in range(1, 9)]
        ref = self.cf.run(TENSOR_4D_MLIR, inputs=[a_vals, b_vals])["outputs"][0]

        a_mv = memoryview(array.array("f", a_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))
        b_mv = memoryview(array.array("f", b_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))

        with self.cf.create_session(TENSOR_4D_MLIR, execution_mode="compiled") as sess:
            outs = sess.run([a_mv, b_mv])
            self.assertEqual(len(outs), 1)
            self.assertEqual(tuple(outs[0].shape), (1, 2, 2, 2))
            flat = [float(v) for v in memoryview(outs[0]).cast("B").cast("f")]
            for got, exp in zip(flat, ref, strict=True):
                self.assertAlmostEqual(got, exp, places=5)

            # Shape mismatch (1D instead of 4D)
            bad_shape = array.array("f", a_vals)
            with self.assertRaises(CastForgeError):
                sess.run([bad_shape, b_mv])

            # Dtype mismatch (int32 instead of float32)
            bad_dtype = (
                memoryview(array.array("i", [1] * 8)).cast("B").cast("i", shape=(1, 2, 2, 2))
            )
            with self.assertRaises(CastForgeError):
                sess.run([bad_dtype, b_mv])

            # Wrong input count
            with self.assertRaises(CastForgeError):
                sess.run([a_mv])

        with self.assertRaises(CastForgeError):
            self.cf.create_session(TENSOR_4D_MLIR, execution_mode="invalid_mode")

    @unittest.skipUnless(_NP is not None, "numpy not installed")
    def test_session_numpy_2d_4d_and_non_contiguous(self) -> None:
        assert _NP is not None
        np = _NP
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = Path(tmpdir) / "bias.safetensors"
            bias = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
            _write_safetensors(weights_path, {"bias": ([2, 3], bias)})

            # Non-contiguous 2D array via transpose
            x_2d = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=np.float32).T
            self.assertFalse(x_2d.flags["C_CONTIGUOUS"])
            ref_2d = self.cf.run(
                WEIGHTED_2D_RESOURCE_MLIR,
                inputs=[x_2d.reshape(-1).tolist()],
                weights_path=weights_path,
            )["outputs"][0]

            with InferenceSession(
                WEIGHTED_2D_RESOURCE_MLIR,
                weights_path=weights_path,
                execution_mode="interpreter",
                client=self.cf,
            ) as sess:
                weights_path.unlink()
                outs = sess.run([x_2d])
                self.assertEqual(len(outs), 1)
                self.assertIsInstance(outs[0], np.ndarray)
                self.assertEqual(outs[0].shape, (2, 3))
                self.assertEqual(outs[0].dtype, np.float32)
                np.testing.assert_allclose(outs[0].reshape(-1), ref_2d, atol=1e-5)

        a_4d = np.arange(1, 9, dtype=np.float32).reshape(1, 2, 2, 2)
        b_4d = (np.arange(1, 9, dtype=np.float32) * 10.0).reshape(1, 2, 2, 2)
        ref_4d = self.cf.run(
            TENSOR_4D_MLIR,
            inputs=[a_4d.reshape(-1).tolist(), b_4d.reshape(-1).tolist()],
        )["outputs"][0]

        for mode in ("interpreter", "compiled"):
            with InferenceSession(TENSOR_4D_MLIR, execution_mode=mode, client=self.cf) as sess:
                outs = sess.run([a_4d, b_4d])
                self.assertIsInstance(outs[0], np.ndarray)
                self.assertEqual(outs[0].shape, (1, 2, 2, 2))
                self.assertEqual(outs[0].dtype, np.float32)
                np.testing.assert_allclose(outs[0].reshape(-1), ref_4d, atol=1e-5)

    def test_dlpack_input_dtypes_zero_copy_and_byte_offset(self) -> None:
        # 1. f32 with non-zero byte_offset and zero-copy pointer verification
        pad = b"\xaa\xbb\xcc\xdd"
        a_raw = pad + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        b_raw = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
        a_dl = _MockDLPackTensor(a_raw, (4,), (_DL_DTYPE_FLOAT, 32, 1), byte_offset=4)
        b_dl = _MockDLPackTensor(b_raw, (4,), (_DL_DTYPE_FLOAT, 32, 1), strides=(1,))

        with InferenceSession(ADD_MLIR, client=self.cf) as sess:
            # Verify _prepare_input_tensor passes the exact data + byte_offset pointer (zero copy).
            keepalive: list[Any] = []
            c_tensor = sess._prepare_input_tensor(a_dl, sess.get_inputs()[0], None, keepalive)
            self.assertEqual(int(c_tensor.data or 0), a_dl.data_addr)
            for item in keepalive:
                if hasattr(item, "release"):
                    item.release()
            self.assertEqual(a_dl.deleter_calls, 1)

            outs = sess.run([a_dl, b_dl])
            self.assertEqual(a_dl.deleter_calls, 2)
            self.assertEqual(b_dl.deleter_calls, 1)
            got = list(memoryview(outs[0]).cast("B").cast("f"))
            self.assertEqual(got, [11.0, 22.0, 33.0, 44.0])

        # 2. f16
        f16_a = _MockDLPackTensor(struct.pack("<4e", 1.0, 2.0, 3.0, 4.0), (4,), (2, 16, 1))
        f16_b = _MockDLPackTensor(struct.pack("<4e", 0.5, 1.5, 2.5, 3.5), (4,), (2, 16, 1))
        with InferenceSession(F16_ADD_MLIR, client=self.cf) as sess:
            outs = sess.run([f16_a, f16_b])
            self.assertEqual(f16_a.deleter_calls, 1)
            self.assertEqual(f16_b.deleter_calls, 1)
            got_f16 = list(struct.unpack("<4e", memoryview(outs[0]).tobytes()))
            self.assertEqual(got_f16, [1.5, 3.5, 5.5, 7.5])

        # 3. i32
        i32_a = _MockDLPackTensor(struct.pack("<4i", 1, -2, 3, 4), (4,), (_DL_DTYPE_INT, 32, 1))
        i32_b = _MockDLPackTensor(struct.pack("<4i", 10, 20, -30, 40), (4,), (_DL_DTYPE_INT, 32, 1))
        with InferenceSession(I32_ADD_MLIR, client=self.cf) as sess:
            outs = sess.run([i32_a, i32_b])
            self.assertEqual(list(memoryview(outs[0]).cast("B").cast("i")), [11, 18, -27, 44])

        # 4. i64
        i64_a = _MockDLPackTensor(struct.pack("<4q", 100, 200, 300, 400), (4,), (0, 64, 1))
        i64_b = _MockDLPackTensor(struct.pack("<4q", 1, 2, 3, 4), (4,), (0, 64, 1))
        with InferenceSession(I64_ADD_MLIR, client=self.cf) as sess:
            outs = sess.run([i64_a, i64_b])
            self.assertEqual(list(memoryview(outs[0]).cast("B").cast("q")), [101, 202, 303, 404])

        # 5. bool (i1 -> kDLBool = 6, 8 bits, 1 lane)
        i1_a = _MockDLPackTensor(bytes([0, 1, 1, 0]), (4,), (_DL_DTYPE_BOOL, 8, 1))
        with InferenceSession(I1_ID_MLIR, client=self.cf) as sess:
            outs = sess.run([i1_a])
            self.assertEqual(i1_a.deleter_calls, 1)
            self.assertEqual(
                list(memoryview(outs[0]).cast("B").cast("?")), [False, True, True, False]
            )

        # 6. Size-1 dimension with arbitrary stride is valid C-contiguous
        s1_a = _MockDLPackTensor(
            struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            (1, 4),
            (_DL_DTYPE_FLOAT, 32, 1),
            strides=(999, 1),
        )
        with InferenceSession(F32_1X4_ID_MLIR, client=self.cf) as sess:
            outs = sess.run([s1_a])
            self.assertEqual(s1_a.deleter_calls, 1)
            self.assertEqual(list(memoryview(outs[0]).cast("B").cast("f")), [1.0, 2.0, 3.0, 4.0])

    def test_bf16_round_trip_returns_castforge_tensor_and_valid_dlpack(self) -> None:
        a_vals = [1.0, 2.0, -3.5, 4.25]
        b_vals = [0.5, 1.5, 1.0, 0.75]
        expected = [1.5, 3.5, -2.5, 5.0]
        a_dl = _MockDLPackTensor(_f32_to_bf16_bytes(a_vals), (4,), (_DL_DTYPE_BFLOAT, 16, 1))
        b_dl = _MockDLPackTensor(_f32_to_bf16_bytes(b_vals), (4,), (_DL_DTYPE_BFLOAT, 16, 1))

        with InferenceSession(BF16_ADD_MLIR, client=self.cf) as sess:
            outs = sess.run([a_dl, b_dl])
            self.assertEqual(len(outs), 1)
            out = outs[0]
            self.assertIsInstance(out, CastForgeTensor)
            self.assertEqual(out.shape, (4,))
            self.assertEqual(out.dtype, CastForgeDType.BF16)
            self.assertEqual(out.byte_len, 8)
            self.assertEqual(out.__dlpack_device__(), (_DL_DEVICE_CPU, 0))

            # Inspect exported DLPack capsule directly
            cap = out.__dlpack__()
            self.assertTrue(_pycapsule_is_valid(cap, _DLPACK_CAPSULE_NAME))
            raw_ptr = _pycapsule_get_pointer(cap, _DLPACK_CAPSULE_NAME)
            self.assertEqual(_pycapsule_set_name(cap, _DLPACK_USED_CAPSULE_NAME), 0)
            self.assertTrue(_pycapsule_is_valid(cap, _DLPACK_USED_CAPSULE_NAME))
            self.assertFalse(_pycapsule_is_valid(cap, _DLPACK_CAPSULE_NAME))

            managed_ptr = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensor))
            dl = managed_ptr.contents.dl_tensor
            self.assertEqual(dl.device.device_type, _DL_DEVICE_CPU)
            self.assertEqual(dl.device.device_id, 0)
            self.assertEqual(dl.ndim, 1)
            self.assertEqual(dl.shape[0], 4)
            self.assertEqual(dl.strides[0], 1)
            self.assertEqual(dl.dtype.code, _DL_DTYPE_BFLOAT)
            self.assertEqual(dl.dtype.bits, 16)
            self.assertEqual(dl.dtype.lanes, 1)
            self.assertEqual(int(dl.data or 0), out._data_ptr)

            raw_out = ctypes.string_at(dl.data, 8)
            self.assertEqual(_bf16_bytes_to_f32(raw_out), expected)
            managed_ptr.contents.deleter(managed_ptr)

            # Pass the CastForgeTensor directly back as a DLPack input
            outs2 = sess.run([out, b_dl])
            out2 = outs2[0]
            self.assertIsInstance(out2, CastForgeTensor)
            cap2 = out2.__dlpack__()
            ptr2 = _pycapsule_get_pointer(cap2, _DLPACK_CAPSULE_NAME)
            self.assertEqual(_pycapsule_set_name(cap2, _DLPACK_USED_CAPSULE_NAME), 0)
            m2 = ctypes.cast(ptr2, ctypes.POINTER(_DLManagedTensor))
            got2 = _bf16_bytes_to_f32(ctypes.string_at(m2.contents.dl_tensor.data, 8))
            self.assertEqual(got2, [2.0, 5.0, -1.5, 5.75])
            m2.contents.deleter(m2)
            out2.close()
            out.close()

    def test_dlpack_export_lifetime_frees_native_batch_exactly_once(self) -> None:
        a_dl = _MockDLPackTensor(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0), (4,), (2, 32, 1))
        b_dl = _MockDLPackTensor(struct.pack("<4f", 5.0, 6.0, 7.0, 8.0), (4,), (2, 32, 1))

        with InferenceSession(ADD_MLIR, client=self.cf) as sess:
            # Order A: wrapper dropped BEFORE DLPack consumer calls deleter
            out = sess.run([a_dl, b_dl], return_tensors=True)[0]
            self.assertIsInstance(out, CastForgeTensor)
            owner = out._owner
            assert owner is not None
            orig_free = owner._lib.castforge_free_tensors
            free_calls = 0

            class _CountingLib:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal free_calls
                    free_calls += 1
                    orig_free(ptr, count)

            owner._lib = _CountingLib()
            cap = out.__dlpack__()
            raw_ptr = _pycapsule_get_pointer(cap, _DLPACK_CAPSULE_NAME)
            self.assertEqual(_pycapsule_set_name(cap, _DLPACK_USED_CAPSULE_NAME), 0)
            managed_ptr = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensor))
            expected_addr = out._data_ptr

            out.close()
            self.assertEqual(free_calls, 0)
            # Native memory must still be alive and zero-copy until consumer calls deleter
            self.assertEqual(int(managed_ptr.contents.dl_tensor.data or 0), expected_addr)
            vals = list(struct.unpack("<4f", ctypes.string_at(expected_addr, 16)))
            self.assertEqual(vals, [6.0, 8.0, 10.0, 12.0])

            managed_ptr.contents.deleter(managed_ptr)
            self.assertEqual(free_calls, 1)

            # Order B: DLPack consumer calls deleter BEFORE wrapper closes
            out_b = sess.run([a_dl, b_dl], output_format="dlpack")[0]
            self.assertIsInstance(out_b, CastForgeTensor)
            owner_b = out_b._owner
            assert owner_b is not None
            free_calls_b = 0

            class _CountingLibB:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal free_calls_b
                    free_calls_b += 1
                    orig_free(ptr, count)

            owner_b._lib = _CountingLibB()
            cap_b = out_b.__dlpack__()
            raw_ptr_b = _pycapsule_get_pointer(cap_b, _DLPACK_CAPSULE_NAME)
            self.assertEqual(_pycapsule_set_name(cap_b, _DLPACK_USED_CAPSULE_NAME), 0)
            managed_ptr_b = ctypes.cast(raw_ptr_b, ctypes.POINTER(_DLManagedTensor))
            managed_ptr_b.contents.deleter(managed_ptr_b)
            self.assertEqual(free_calls_b, 0)
            out_b.close()
            self.assertEqual(free_calls_b, 1)

            # Order C: unconsumed capsule cleaned up by PyCapsule destructor on GC
            out_c = sess.run([a_dl, b_dl], return_tensors=True)[0]
            owner_c = out_c._owner
            assert owner_c is not None
            free_calls_c = 0

            class _CountingLibC:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal free_calls_c
                    free_calls_c += 1
                    orig_free(ptr, count)

            owner_c._lib = _CountingLibC()
            cap_c = out_c.__dlpack__()
            out_c.close()
            self.assertEqual(free_calls_c, 0)
            del cap_c
            gc.collect()
            self.assertEqual(free_calls_c, 1)

    def test_dlpack_rejects_non_cpu_non_contiguous_and_invalid_inputs_without_leaks(self) -> None:
        raw_2d = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        with InferenceSession(F32_2D_ID_MLIR, client=self.cf) as sess:
            # Non-CPU reported by __dlpack_device__ (never creates capsule)
            cuda_dl = _MockDLPackTensor(raw_2d, (2, 3), (2, 32, 1), device=(2, 0))
            with self.assertRaisesRegex(ValueError, "CPU"):
                sess.run([cuda_dl])
            self.assertEqual(cuda_dl.dlpack_calls, 0)

            # Lying __dlpack_device__ (reports CPU, DLTensor has CUDA=2): must invoke deleter
            lying_dl = _MockDLPackTensor(
                raw_2d, (2, 3), (2, 32, 1), device=(1, 0), tensor_device=(2, 0)
            )
            with self.assertRaisesRegex(ValueError, "CPU"):
                sess.run([lying_dl])
            self.assertEqual(lying_dl.deleter_calls, 1)

            # Non-contiguous (Fortran-ordered) strides: must raise ValueError and invoke deleter
            strided_dl = _MockDLPackTensor(raw_2d, (2, 3), (2, 32, 1), strides=(1, 2))
            with self.assertRaisesRegex(ValueError, "C-contiguous"):
                sess.run([strided_dl])
            self.assertEqual(strided_dl.deleter_calls, 1)

            # Unsupported lanes != 1: must raise ValueError and invoke deleter
            lanes_dl = _MockDLPackTensor(raw_2d, (2, 3), (2, 32, 2))
            with self.assertRaisesRegex(ValueError, "lanes"):
                sess.run([lanes_dl])
            self.assertEqual(lanes_dl.deleter_calls, 1)

            # Already-used capsule name
            used_dl = _MockDLPackTensor(
                raw_2d, (2, 3), (2, 32, 1), capsule_name=_DLPACK_USED_CAPSULE_NAME
            )
            with self.assertRaisesRegex(ValueError, "dltensor"):
                sess.run([used_dl])

            # Invalid output_format
            with self.assertRaisesRegex(ValueError, "output_format"):
                sess.run([_MockDLPackTensor(raw_2d, (2, 3), (2, 32, 1))], output_format="bogus")

    def test_castforge_tensor_to_numpy_and_array_interface_zero_copy(self) -> None:
        a_dl = _MockDLPackTensor(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0), (4,), (2, 32, 1))
        b_dl = _MockDLPackTensor(struct.pack("<4f", 10.0, 20.0, 30.0, 40.0), (4,), (2, 32, 1))

        with InferenceSession(ADD_MLIR, client=self.cf) as sess:
            out = sess.run([a_dl, b_dl], return_tensors=True)[0]
            self.assertIsInstance(out, CastForgeTensor)

            if _NP is not None:
                arr = out.to_numpy()
                self.assertEqual(int(arr.ctypes.data), out._data_ptr)
                self.assertEqual(arr.shape, (4,))
                self.assertEqual(arr.tolist(), [11.0, 22.0, 33.0, 44.0])
                arr_via_proto = _NP.asarray(out)
                self.assertEqual(int(arr_via_proto.ctypes.data), out._data_ptr)
            else:
                # Verify __array_interface__ zero-copy contract with a lightweight NumPy stub.
                captured: list[Any] = []

                class _FakeNumPy:
                    float32 = "float32"

                    @staticmethod
                    def asarray(obj: Any) -> Any:
                        captured.append(obj)
                        return obj

                with mock.patch("castforge._import_numpy", return_value=_FakeNumPy):
                    view = out.to_numpy()
                    self.assertEqual(len(captured), 1)
                    iface = view.__array_interface__
                    self.assertEqual(iface["shape"], (4,))
                    self.assertEqual(iface["data"], (out._data_ptr, False))
                    self.assertEqual(iface["version"], 3)
            out.close()

    def test_dlpack_scalar_empty_multi_output_guards_and_partial_cleanup(self) -> None:
        def _consume_dlpack_bytes(tensor: CastForgeTensor) -> bytes:
            cap = tensor.__dlpack__()
            raw_ptr = _pycapsule_get_pointer(cap, _DLPACK_CAPSULE_NAME)
            self.assertEqual(_pycapsule_set_name(cap, _DLPACK_USED_CAPSULE_NAME), 0)
            managed = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensor))
            data_ptr = int(managed.contents.dl_tensor.data or 0)
            try:
                if tensor.byte_len == 0 or not data_ptr:
                    return b""
                return ctypes.string_at(data_ptr, tensor.byte_len)
            finally:
                managed.contents.deleter(managed)

        # 1. 0-D scalar round-trip.
        scalar_mlir = (
            "module @scalar {\n"
            "  func.func @id(%x: tensor<f32>) -> tensor<f32> {\n"
            "    func.return %x : tensor<f32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(scalar_mlir, client=self.cf) as sess:
            s_in = _MockDLPackTensor(struct.pack("<f", 3.5), (), (2, 32, 1))
            with sess.run([s_in], return_tensors=True)[0] as s_out:
                self.assertEqual(s_out.shape, ())
                self.assertEqual(struct.unpack("<f", _consume_dlpack_bytes(s_out))[0], 3.5)
                with self.assertRaisesRegex(ValueError, "device"):
                    s_out.__dlpack__(dl_device=(2, 0))
                with self.assertRaisesRegex(ValueError, "zero-copy"):
                    s_out.__dlpack__(copy=True)
            with self.assertRaisesRegex(CastForgeError, "closed"):
                s_out.__dlpack__()

        # 2. 0-element tensor (shape=(0, 4), NULL data pointer).
        empty_mlir = (
            "module @empty {\n"
            "  func.func @id(%x: tensor<0x4xf32>) -> tensor<0x4xf32> {\n"
            "    func.return %x : tensor<0x4xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(empty_mlir, client=self.cf) as sess:
            e_in = _MockDLPackTensor(b"", (0, 4), (2, 32, 1))
            with sess.run([e_in], return_tensors=True)[0] as e_out:
                self.assertEqual(e_out.shape, (0, 4))
                self.assertEqual(e_out.byte_len, 0)
                self.assertEqual(_consume_dlpack_bytes(e_out), b"")

        # 3. Multi-output batch refcounting: batch freed only after both outputs close.
        multi_mlir = (
            "module @multi {\n"
            "  func.func @f(%a: tensor<2xf32>, %b: tensor<2xf32>) "
            "-> (tensor<2xf32>, tensor<2xf32>) {\n"
            "    %s = stablehlo.add %a, %b : tensor<2xf32>\n"
            "    %d = stablehlo.subtract %a, %b : tensor<2xf32>\n"
            "    func.return %s, %d : tensor<2xf32>, tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(multi_mlir, client=self.cf) as sess:
            a_dl = _MockDLPackTensor(struct.pack("<2f", 5.0, 7.0), (2,), (2, 32, 1))
            b_dl = _MockDLPackTensor(struct.pack("<2f", 2.0, 3.0), (2,), (2, 32, 1))
            out0, out1 = sess.run([a_dl, b_dl], return_tensors=True)
            owner = out0._owner
            assert owner is not None
            orig_free = owner._lib.castforge_free_tensors
            free_calls = 0

            class _CountingLib:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal free_calls
                    free_calls += 1
                    orig_free(ptr, count)

            owner._lib = _CountingLib()
            out0.close()
            # Double-close must be idempotent and keep out1 alive.
            out0.close()
            self.assertEqual(free_calls, 0)
            self.assertEqual(
                list(struct.unpack("<2f", _consume_dlpack_bytes(out1))),
                [3.0, 4.0],
            )
            self.assertEqual(free_calls, 0)
            out1.close()
            self.assertEqual(free_calls, 1)

        # 4. Partial-failure cleanup: input #0 deleter still runs when input #1 fails.
        with InferenceSession(ADD_MLIR, client=self.cf) as sess:
            good_in = _MockDLPackTensor(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0), (4,), (2, 32, 1))
            bad_in = _MockDLPackTensor(
                struct.pack("<4f", 1.0, 2.0, 3.0, 4.0), (4,), (2, 32, 1), device=(2, 0)
            )
            with self.assertRaisesRegex(ValueError, "CPU"):
                sess.run([good_in, bad_in])
            self.assertEqual(good_in.deleter_calls, 1)

        # 5. output_format='numpy' rejects BF16 instead of silently returning CastForgeTensor.
        bf16_mlir = (
            "module @bf16_id {\n"
            "  func.func @id(%x: tensor<2xbf16>) -> tensor<2xbf16> {\n"
            "    func.return %x : tensor<2xbf16>\n"
            "  }\n"
            "}\n"
        )
        fake_np = type("_FakeNP", (), {"ndarray": ()})()
        with mock.patch("castforge._import_numpy", return_value=fake_np):
            with InferenceSession(bf16_mlir, client=self.cf) as sess:
                bf16_in = _MockDLPackTensor(struct.pack("<2H", 0x3F80, 0x4000), (2,), (4, 16, 1))
                with self.assertRaisesRegex(TypeError, "BF16"):
                    sess.run([bf16_in], output_format="numpy")

    def test_intra_op_num_threads_compile_and_session(self) -> None:
        cfg_par = TargetConfig(intra_op_num_threads=4)
        self.assertEqual(cfg_par.to_dict(), {"intra_op_num_threads": 4})
        code_par = self.cf.compile(GEMM_MLIR, target="c", pipeline="", config=cfg_par)
        self.assertIn("if(cf_num_threads != 1) num_threads(cf_num_threads)", code_par)
        self.assertNotIn("num_threads(4)", code_par)

        cfg_single = TargetConfig(arch="x86_64-avx2", intra_op_num_threads=1)
        code_single = self.cf.compile(GEMM_MLIR, target="c", pipeline="", config=cfg_single)
        self.assertNotIn("#pragma omp parallel for", code_single)

        with self.assertRaises(CastForgeError):
            self.cf.compile(
                GEMM_MLIR,
                target="c",
                pipeline="",
                config=TargetConfig(intra_op_num_threads=0),
            )

        with self.assertRaises(CastForgeError):
            self.cf.create_session(
                GEMM_MLIR,
                execution_mode="compiled",
                intra_op_num_threads=0,
            )

        with self.assertRaises(CastForgeError):
            self.cf.create_session(
                GEMM_MLIR,
                execution_mode="compiled",
                intra_op_num_threads=True,
            )

        a_vals = [1.0 if i // 16 == i % 16 else 0.0 for i in range(256)]
        b_vals = [float(i + 1) for i in range(256)]
        a_mv = memoryview(array.array("f", a_vals)).cast("B").cast("f", shape=(16, 16))
        b_mv = memoryview(array.array("f", b_vals)).cast("B").cast("f", shape=(16, 16))

        for threads in (1, 2):
            with self.cf.create_session(
                GEMM_MLIR,
                execution_mode="compiled",
                intra_op_num_threads=threads,
            ) as sess:
                outs = sess.run([a_mv, b_mv])
                self.assertEqual(len(outs), 1)
                self.assertEqual(tuple(outs[0].shape), (16, 16))
                flat = [float(v) for v in memoryview(outs[0]).cast("B").cast("f")]
                for got, exp in zip(flat, b_vals, strict=True):
                    self.assertAlmostEqual(got, exp, places=4)

    def test_session_compiled_cache_dir_and_from_lib_without_cc(self) -> None:
        a_vals = [float(i) for i in range(1, 9)]
        b_vals = [float(i * 10) for i in range(1, 9)]
        ref = self.cf.run(TENSOR_4D_MLIR, inputs=[a_vals, b_vals])["outputs"][0]

        a_mv = memoryview(array.array("f", a_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))
        b_mv = memoryview(array.array("f", b_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "disk_cache"
            # Cold run populates cache_dir
            with self.cf.create_session(
                TENSOR_4D_MLIR, execution_mode="compiled", cache_dir=cache_dir
            ) as sess1:
                outs1 = sess1.run([a_mv, b_mv])
                flat1 = [float(v) for v in memoryview(outs1[0]).cast("B").cast("f")]
                for got, exp in zip(flat1, ref, strict=True):
                    self.assertAlmostEqual(got, exp, places=5)

            cached_sos = list(cache_dir.glob("*.so"))
            self.assertEqual(len(cached_sos), 1)
            so_file = cached_sos[0]
            self.assertTrue(so_file.is_file())

            # Warm run reuses cached `.so` even with `cc` removed from PATH
            prev_path = os.environ.get("PATH")
            os.environ["PATH"] = ""
            try:
                with self.cf.create_session(
                    TENSOR_4D_MLIR, execution_mode="compiled", cache_dir=cache_dir
                ) as sess2:
                    outs2 = sess2.run([a_mv, b_mv])
                    flat2 = [float(v) for v in memoryview(outs2[0]).cast("B").cast("f")]
                    for got, exp in zip(flat2, ref, strict=True):
                        self.assertAlmostEqual(got, exp, places=5)
            finally:
                if prev_path is None:
                    os.environ.pop("PATH", None)
                else:
                    os.environ["PATH"] = prev_path
            self.assertTrue(so_file.is_file())

            # Build AOT `.so` + JSON sidecar using castforge CLI if available, or reuse cached
            # `.so` with a companion sidecar to test `InferenceSession.from_lib` without `cc`.
            sidecar_path = Path(f"{so_file}.castforge.json")
            meta_obj = {
                "abi_version": SUPPORTED_ABI_VERSION,
                "session_abi_version": 5,
                "host_triple": _current_test_host_triple(),
                "function": sess1.function_name,
                "symbol": sess1.function_name,
                "lib_sha256": __import__("hashlib").sha256(so_file.read_bytes()).hexdigest(),
                "inputs": [
                    {
                        "name": spec.name,
                        "shape": list(spec.shape),
                        "dtype": spec.dtype,
                        "dtype_code": spec.dtype_code,
                        "num_elements": spec.num_elements,
                        "byte_len": spec.byte_len,
                    }
                    for spec in sess1.get_inputs()
                ],
                "outputs": [
                    {
                        "name": spec.name,
                        "shape": list(spec.shape),
                        "dtype": spec.dtype,
                        "dtype_code": spec.dtype_code,
                        "num_elements": spec.num_elements,
                        "byte_len": spec.byte_len,
                    }
                    for spec in sess1.get_outputs()
                ],
            }
            sidecar_path.write_text(json.dumps(meta_obj), encoding="utf-8")

            prev_path = os.environ.get("PATH")
            os.environ["PATH"] = ""
            try:
                with InferenceSession.from_lib(so_file, client=self.cf) as aot_sess:
                    self.assertEqual(aot_sess.execution_mode, "compiled")
                    outs3 = aot_sess.run([a_mv, b_mv])
                    flat3 = [float(v) for v in memoryview(outs3[0]).cast("B").cast("f")]
                    for got, exp in zip(flat3, ref, strict=True):
                        self.assertAlmostEqual(got, exp, places=5)
            finally:
                if prev_path is None:
                    os.environ.pop("PATH", None)
                else:
                    os.environ["PATH"] = prev_path
            self.assertTrue(so_file.is_file())

            # Mismatched ABI version fails cleanly before dlopen
            bad_sidecar = Path(tmpdir) / "bad_abi.json"
            bad_meta = dict(meta_obj)
            bad_meta["abi_version"] = 999
            bad_sidecar.write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(CastForgeError) as ctx:
                InferenceSession.from_lib(
                    Path(tmpdir) / "missing.so", metadata_path=bad_sidecar, client=self.cf
                )
            self.assertIn("ABI version", str(ctx.exception))

    def test_from_lib_runtime_intra_op_num_threads(self) -> None:
        a_vals = [1.0 if i // 16 == i % 16 else 0.0 for i in range(256)]
        b_vals = [float(i + 1) for i in range(256)]
        a_mv = memoryview(array.array("f", a_vals)).cast("B").cast("f", shape=(16, 16))
        b_mv = memoryview(array.array("f", b_vals)).cast("B").cast("f", shape=(16, 16))

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "omp_cache"
            with self.cf.create_session(
                GEMM_MLIR,
                execution_mode="compiled",
                intra_op_num_threads=2,
                cache_dir=cache_dir,
            ) as build_sess:
                omp_enabled = build_sess.openmp_enabled
                fn_name = build_sess.function_name
                in_specs = build_sess.get_inputs()
                out_specs = build_sess.get_outputs()

            cached_sos = list(cache_dir.glob("*.so"))
            self.assertEqual(len(cached_sos), 1)
            so_file = cached_sos[0]
            sidecar_path = Path(f"{so_file}.castforge.json")
            meta_obj = {
                "abi_version": SUPPORTED_ABI_VERSION,
                "session_abi_version": 5,
                "host_triple": _current_test_host_triple(),
                "function": fn_name,
                "symbol": fn_name,
                "lib_sha256": __import__("hashlib").sha256(so_file.read_bytes()).hexdigest(),
                "openmp_enabled": omp_enabled,
                "inputs": [
                    {
                        "name": spec.name,
                        "shape": list(spec.shape),
                        "dtype": spec.dtype,
                        "dtype_code": spec.dtype_code,
                        "num_elements": spec.num_elements,
                        "byte_len": spec.byte_len,
                    }
                    for spec in in_specs
                ],
                "outputs": [
                    {
                        "name": spec.name,
                        "shape": list(spec.shape),
                        "dtype": spec.dtype,
                        "dtype_code": spec.dtype_code,
                        "num_elements": spec.num_elements,
                        "byte_len": spec.byte_len,
                    }
                    for spec in out_specs
                ],
            }
            sidecar_path.write_text(json.dumps(meta_obj), encoding="utf-8")

            # Invalid thread counts fail cleanly.
            with self.assertRaises(CastForgeError):
                InferenceSession.from_lib(so_file, intra_op_num_threads=0, client=self.cf)
            with self.assertRaises(CastForgeError):
                InferenceSession.from_lib(so_file, intra_op_num_threads=True, client=self.cf)

            if omp_enabled:
                for threads in (None, 1, 2, 4):
                    with InferenceSession.from_lib(
                        so_file, intra_op_num_threads=threads, client=self.cf
                    ) as sess:
                        self.assertTrue(sess.openmp_enabled)
                        self.assertEqual(sess.intra_op_num_threads, threads)
                        outs = sess.run([a_mv, b_mv])
                        flat = [float(v) for v in memoryview(outs[0]).cast("B").cast("f")]
                        for got, exp in zip(flat, b_vals, strict=True):
                            self.assertAlmostEqual(got, exp, places=4)

            # Non-OpenMP sidecar rejects intra_op_num_threads >= 2 and accepts None / 1.
            single_meta = dict(meta_obj)
            single_meta["openmp_enabled"] = False
            single_meta["intra_op_num_threads"] = 1
            single_sidecar = Path(tmpdir) / "single.castforge.json"
            single_sidecar.write_text(json.dumps(single_meta), encoding="utf-8")

            with self.assertRaises(CastForgeError) as ctx:
                InferenceSession.from_lib(
                    so_file,
                    metadata_path=single_sidecar,
                    intra_op_num_threads=2,
                    client=self.cf,
                )
            self.assertIn("openmp_enabled: false", str(ctx.exception))

            for threads in (None, 1):
                with InferenceSession.from_lib(
                    so_file,
                    metadata_path=single_sidecar,
                    intra_op_num_threads=threads,
                    client=self.cf,
                ) as sess:
                    self.assertFalse(sess.openmp_enabled)
                    self.assertEqual(sess.intra_op_num_threads, 1)

    def test_session_input_variants_without_numpy_and_numpy_cache(self) -> None:
        import castforge as cf_mod

        a_vals = [1.0, 2.0, 3.0, 4.0]
        b_vals = [10.0, 20.0, 30.0, 40.0]
        expected = [11.0, 22.0, 33.0, 44.0]

        a_arr = array.array("f", a_vals)
        b_arr = array.array("f", b_vals)
        a_mv = memoryview(a_arr)
        b_mv = memoryview(b_arr)
        a_bytes = struct.pack("<4f", *a_vals)
        b_bytes = struct.pack("<4f", *b_vals)
        a_ba = bytearray(a_bytes)
        b_ba = bytearray(b_bytes)
        a_ro_mv = memoryview(a_bytes).cast("f")
        b_ro_mv = memoryview(b_bytes).cast("f")
        a_nc_mv = memoryview(array.array("f", [1.0, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0, 99.0]))[::2]
        b_nc_mv = memoryview(array.array("f", [10.0, -1.0, 20.0, -1.0, 30.0, -1.0, 40.0, -1.0]))[
            ::2
        ]
        # Non-contiguous slice containing 0.0 (embedded NUL bytes) guards c_char_p truncation.
        a_nul_nc_mv = memoryview(array.array("f", [0.0, 99.0, 2.0, 99.0, 0.0, 99.0, 4.0, 99.0]))[
            ::2
        ]
        self.assertFalse(a_nc_mv.c_contiguous)
        self.assertFalse(a_nul_nc_mv.c_contiguous)
        self.assertTrue(a_ro_mv.readonly)

        variants: list[tuple[Any, Any, list[float]]] = [
            (a_mv, b_mv, expected),
            (a_bytes, b_bytes, expected),
            (a_ba, b_ba, expected),
            (a_ro_mv, b_ro_mv, expected),
            (a_nc_mv, b_nc_mv, expected),
            (a_nul_nc_mv, b_mv, [10.0, 22.0, 30.0, 44.0]),
        ]

        # Verify without NumPy installed (explicitly force cached NumPy to None).
        with mock.patch.object(cf_mod, "_NUMPY_CACHE", None):
            for mode in ("interpreter", "compiled"):
                with InferenceSession(ADD_MLIR, execution_mode=mode, client=self.cf) as sess:
                    with mock.patch.object(
                        cf_mod, "_import_numpy", side_effect=AssertionError("should not re-import")
                    ):
                        for lhs, rhs, exp_vals in variants:
                            outs = sess.run([lhs, rhs])
                            self.assertEqual(len(outs), 1)
                            self.assertIsInstance(outs[0], memoryview)
                            self.assertEqual(tuple(outs[0].shape), (4,))
                            got = [float(v) for v in outs[0]]
                            for g, e in zip(got, exp_vals, strict=True):
                                self.assertAlmostEqual(g, e, places=5)

    def test_session_numpy_path_and_single_import_cache(self) -> None:
        import castforge as cf_mod

        class _FakeDType:
            def __init__(self, name: str) -> None:
                self.name = name

        class _FakeCtypes:
            def __init__(self, data: int) -> None:
                self.data = data

        class _FakeNDArray:
            def __init__(
                self,
                buf: bytearray,
                shape: tuple[int, ...],
                dtype: _FakeDType,
                base: Any = None,
            ) -> None:
                self._buf = buf
                self._base = base
                self._c_view = (ctypes.c_char * len(buf)).from_buffer(buf) if len(buf) > 0 else None
                self.shape = shape
                self.dtype = dtype
                self.nbytes = len(buf)
                self.ctypes = _FakeCtypes(
                    ctypes.addressof(self._c_view) if self._c_view is not None else 0
                )

            def to_f32_list(self) -> list[float]:
                return list(struct.unpack(f"<{self.nbytes // 4}f", self._buf))

        class _FakeNumPy:
            ndarray = _FakeNDArray
            float32 = _FakeDType("float32")

            @staticmethod
            def ascontiguousarray(val: Any, dtype: Any = None) -> _FakeNDArray:
                if isinstance(val, _FakeNDArray):
                    return val
                raw = bytearray(struct.pack(f"<{len(val)}f", *val))
                return _FakeNDArray(raw, (len(val),), dtype or _FakeNumPy.float32)

            @staticmethod
            def asarray(val: Any) -> _FakeNDArray:
                if isinstance(val, _FakeNDArray):
                    return val
                iface = val.__array_interface__
                shape = tuple(int(d) for d in iface["shape"])
                elems = 1
                for dim in shape:
                    elems *= dim
                nbytes = elems * 4
                buf = bytearray(nbytes)
                data_ptr = int(iface["data"][0])
                if nbytes > 0 and data_ptr:
                    ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), data_ptr, nbytes)
                return _FakeNDArray(buf, shape, _FakeNumPy.float32, base=val)

            @staticmethod
            def empty(shape: tuple[int, ...], dtype: Any = None) -> _FakeNDArray:
                elems = 1
                for dim in shape:
                    elems *= dim
                return _FakeNDArray(bytearray(elems * 4), shape, dtype or _FakeNumPy.float32)

        fake_np = _FakeNumPy()
        # Verify _import_numpy caches the module after a single importlib.import_module call.
        with (
            mock.patch.object(cf_mod, "_NUMPY_CACHE", cf_mod._UNSET),
            mock.patch.object(importlib, "import_module", return_value=fake_np) as imp_mock,
        ):
            with InferenceSession(ADD_MLIR, execution_mode="compiled", client=self.cf) as sess:
                a_np = fake_np.ascontiguousarray([1.0, 2.0, 3.0, 4.0])
                b_np = fake_np.ascontiguousarray([10.0, 20.0, 30.0, 40.0])
                for _ in range(3):
                    outs = sess.run([a_np, b_np])
                    self.assertEqual(len(outs), 1)
                    self.assertIsInstance(outs[0], _FakeNDArray)
                    self.assertEqual(outs[0].shape, (4,))
                    self.assertEqual(outs[0].to_f32_list(), [11.0, 22.0, 33.0, 44.0])

                # Non-contiguous memoryview and bytes also produce identical NumPy outputs.
                a_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
                b_nc = memoryview(array.array("f", [10.0, 0.0, 20.0, 0.0, 30.0, 0.0, 40.0, 0.0]))[
                    ::2
                ]
                outs_mix = sess.run([a_bytes, b_nc])
                self.assertIsInstance(outs_mix[0], _FakeNDArray)
                self.assertEqual(outs_mix[0].to_f32_list(), [11.0, 22.0, 33.0, 44.0])

            imp_mock.assert_called_once_with("numpy")

    def test_session_native_file_and_bytes_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mlir_path = root / "add.mlir"
            mlir_path.write_text(ADD_MLIR, encoding="utf-8")

            onnx_path = root / "add.onnx"
            self.cf.export_model(ADD_MLIR, onnx_path, format="onnx")

            onnx_json_path = root / "add.onnx.json"
            self.cf.export_model(ADD_MLIR, onnx_json_path, format="onnx-json")

            gguf_path = root / "model.gguf"
            self.cf.export_model(WEIGHTED_MLIR, gguf_path, format="gguf")

            st_path = root / "weights.safetensors"
            _write_safetensors(st_path, {"w": ([2, 2], [1.0, 2.0, 3.0, 4.0])})

            # 1. Single-line file path loading via str and Path
            a1 = array.array("f", [1.0, 2.0, 3.0, 4.0])
            b1 = array.array("f", [10.0, 20.0, 30.0, 40.0])
            for model_arg in (str(onnx_path), onnx_path, str(onnx_json_path), str(mlir_path)):
                with InferenceSession(model_arg, client=self.cf) as sess:
                    outs = sess.run([a1, b1])
                    self.assertEqual(len(outs), 1)
                    got = [float(v) for v in outs[0]]
                    self.assertEqual(got, [11.0, 22.0, 33.0, 44.0])

            # 2. GGUF and SafeTensors file loading via Path and str
            with InferenceSession(gguf_path, client=self.cf) as gguf_sess:
                self.assertTrue(len(gguf_sess.function_name) > 0)
            with InferenceSession(str(st_path), client=self.cf) as st_sess:
                self.assertTrue(len(st_sess.get_outputs()) >= 1)

            # 3. MLIR bytecode (.mlirbc) file and bytes loading + import_model
            cli = _find_cli_binary()
            if cli is not None:
                mlirbc_path = root / "add.mlirbc"
                subprocess.run(
                    [str(cli), "opt", str(mlir_path), "--emit-bytecode", "-o", str(mlirbc_path)],
                    check=True,
                    capture_output=True,
                )
                imported_bc = self.cf.import_model(mlirbc_path)
                self.assertIn("func.func @add", imported_bc)

                a2 = array.array("f", [2.0, 3.0, 4.0, 5.0])
                b2 = array.array("f", [1.0, 1.0, 1.0, 1.0])
                with InferenceSession(str(mlirbc_path), client=self.cf) as bc_sess:
                    outs = bc_sess.run([a2, b2])
                    self.assertEqual([float(v) for v in outs[0]], [3.0, 4.0, 5.0, 6.0])

                bc_bytes = mlirbc_path.read_bytes()
                with InferenceSession(bc_bytes, client=self.cf) as bc_buf_sess:
                    outs = bc_buf_sess.run([a2, b2])
                    self.assertEqual([float(v) for v in outs[0]], [3.0, 4.0, 5.0, 6.0])

            # 4. In-memory bytes loading (auto-detected and explicit from_bytes)
            onnx_bytes = onnx_path.read_bytes()
            mlir_bytes = ADD_MLIR.encode("utf-8")
            gguf_bytes = gguf_path.read_bytes()

            a3 = array.array("f", [1.0, 2.0, 3.0, 4.0])
            b3 = array.array("f", [5.0, 6.0, 7.0, 8.0])
            for buf_sess in (
                InferenceSession(mlir_bytes, client=self.cf),
                InferenceSession(onnx_bytes, client=self.cf),
                InferenceSession.from_bytes(onnx_bytes, format="onnx", client=self.cf),
                InferenceSession.from_file(onnx_path, format="onnx", client=self.cf),
                self.cf.create_session(onnx_path),
                self.cf.create_session(onnx_bytes),
            ):
                with buf_sess:
                    outs = buf_sess.run([a3, b3])
                    self.assertEqual([float(v) for v in outs[0]], [6.0, 8.0, 10.0, 12.0])

            with InferenceSession.from_bytes(gguf_bytes, client=self.cf) as gguf_buf_sess:
                self.assertTrue(len(gguf_buf_sess.function_name) > 0)

    def test_session_missing_file_vs_invalid_mlir_errors(self) -> None:
        # Missing file path string reports file-not-found rather than MLIR parse error
        with self.assertRaises(CastForgeError) as missing_str_ctx:
            InferenceSession("does_not_exist_model.onnx", client=self.cf)
        self.assertIn("Model file not found", str(missing_str_ctx.exception))

        # Missing PathLike routes to castforge_session_create_from_file
        with self.assertRaises(CastForgeError) as missing_path_ctx:
            InferenceSession(Path("/nonexistent/dir/missing.onnx"), client=self.cf)
        self.assertNotIn("MLIR", str(missing_path_ctx.exception))

        # Invalid inline MLIR still routes to castforge_session_create and reports parse error
        with self.assertRaises(CastForgeError) as bad_mlir_ctx:
            InferenceSession("module @broken { ??? }", client=self.cf)
        self.assertNotIn("Model file not found", str(bad_mlir_ctx.exception))

        # Empty bytes and unrecognized bytes return structured CastForgeError
        with self.assertRaises(CastForgeError) as empty_ctx:
            InferenceSession(b"", client=self.cf)
        self.assertIn("Empty byte buffer", str(empty_ctx.exception))

        with self.assertRaises(CastForgeError) as bad_bytes_ctx:
            InferenceSession(b"\x00\xff\xfe\xfdnot a model", client=self.cf)
        self.assertIn("Unable to auto-detect model format", str(bad_bytes_ctx.exception))

    def test_session_free_dim_overrides_and_shape_jit_cache(self) -> None:
        sym_mlir = (
            "module @py_sym {\n"
            "  func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) "
            "-> tensor<batchxseqx4xf32> {\n"
            "    %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n"
            "    func.return %c : tensor<batchxseqx4xf32>\n"
            "  }\n"
            "}\n"
        )
        # 1. Fixed free_dim_overrides on inline MLIR and from_file
        with tempfile.TemporaryDirectory(prefix="castforge_py_sym_") as tmp:
            mlir_path = Path(tmp) / "sym.mlir"
            mlir_path.write_text(sym_mlir, encoding="utf-8")

            for sess in (
                InferenceSession(
                    sym_mlir,
                    execution_mode="compiled",
                    free_dim_overrides={"batch": 2, "seq": 3},
                    client=self.cf,
                ),
                InferenceSession.from_file(
                    mlir_path,
                    execution_mode="compiled",
                    free_dim_overrides={"batch": 2, "seq": 3},
                    client=self.cf,
                ),
            ):
                with sess:
                    self.assertEqual(sess.get_inputs()[0].shape, (2, 3, 4))
                    self.assertEqual(sess.get_outputs()[0].shape, (2, 3, 4))
                    a = array.array("f", [float(i) for i in range(24)])
                    b = array.array("f", [float(i) * 0.5 for i in range(24)])
                    mv_a = memoryview(a).cast("B").cast("f", (2, 3, 4))
                    mv_b = memoryview(b).cast("B").cast("f", (2, 3, 4))
                    outs = sess.run([mv_a, mv_b])
                    self.assertEqual(len(outs), 1)
                    self.assertEqual(
                        list(memoryview(outs[0]).cast("B").cast("f")),
                        [a[i] + b[i] for i in range(24)],
                    )
                    with self.assertRaises(CastForgeError) as mismatch_ctx:
                        bad_a = (
                            memoryview(array.array("f", [1.0] * 36)).cast("B").cast("f", (3, 3, 4))
                        )
                        bad_b = (
                            memoryview(array.array("f", [2.0] * 36)).cast("B").cast("f", (3, 3, 4))
                        )
                        sess.run([bad_a, bad_b])
                    self.assertIn("shape mismatch", str(mismatch_ctx.exception))

        # 2. Dynamic multi-shape JIT cache without overrides
        with InferenceSession(
            sym_mlir,
            execution_mode="compiled",
            shape_cache_size=2,
            client=self.cf,
        ) as jit_sess:
            for shape in ((2, 3, 4), (2, 3, 4), (3, 2, 4), (4, 1, 4)):
                n = shape[0] * shape[1] * shape[2]
                a = array.array("f", [float(i) * 0.25 for i in range(n)])
                b = array.array("f", [float(i) + 1.0 for i in range(n)])
                mv_a = memoryview(a).cast("B").cast("f", shape)
                mv_b = memoryview(b).cast("B").cast("f", shape)
                got = jit_sess.run([mv_a, mv_b])
                with InferenceSession(
                    sym_mlir,
                    execution_mode="interpreter",
                    free_dim_overrides={"batch": shape[0], "seq": shape[1]},
                    client=self.cf,
                ) as ref_sess:
                    ref = ref_sess.run([mv_a, mv_b])
                self.assertEqual(
                    list(memoryview(got[0]).cast("B").cast("f")),
                    list(memoryview(ref[0]).cast("B").cast("f")),
                )

        # 3. Validation errors for invalid overrides and shape_cache_size
        with self.assertRaises(CastForgeError) as zero_ctx:
            InferenceSession(sym_mlir, free_dim_overrides={"batch": 0}, client=self.cf)
        self.assertIn("batch", str(zero_ctx.exception))

        with self.assertRaises(CastForgeError) as bool_ctx:
            InferenceSession(sym_mlir, free_dim_overrides={"seq": True}, client=self.cf)
        self.assertIn("seq", str(bool_ctx.exception))

        with self.assertRaises(CastForgeError) as cache_ctx:
            InferenceSession(sym_mlir, shape_cache_size=0, client=self.cf)
        self.assertIn("shape_cache_size", str(cache_ctx.exception))

        with self.assertRaises(CastForgeError) as max_cache_ctx:
            InferenceSession(sym_mlir, shape_cache_size=257, client=self.cf)
        self.assertIn("shape_cache_size", str(max_cache_ctx.exception))

        # CastForge.create_session forwards free_dim_overrides and shape_cache_size
        with self.cf.create_session(
            sym_mlir,
            execution_mode="compiled",
            pipeline="O3",
            free_dim_overrides={"batch": 2, "seq": 3},
            shape_cache_size=4,
        ) as via_client:
            self.assertEqual(via_client.get_inputs()[0].shape, (2, 3, 4))
            self.assertEqual(via_client.get_outputs()[0].shape, (2, 3, 4))

    def test_list_devices_json_decoding_errors_and_cleanup(self) -> None:
        import castforge as cf_mod

        self.assertIn("list_devices", cf_mod.__all__)

        freed_ptrs: list[int] = []
        keepalive: list[Any] = []
        devices_payload = {
            "devices": [
                {
                    "uri": "vulkan://0",
                    "name": "Mock Vulkan GPU",
                    "backend": "vulkan",
                    "device_type": "discrete_gpu",
                    "is_cpu": False,
                },
                {
                    "uri": "cpu://0",
                    "name": "llvmpipe (LLVM 19.1.1)",
                    "backend": "vulkan",
                    "device_type": "cpu",
                    "is_cpu": True,
                },
            ]
        }

        def _alloc_c_str(text: str) -> int:
            buf = ctypes.create_string_buffer(text.encode("utf-8"))
            keepalive.append(buf)
            return ctypes.addressof(buf)

        class _MockDevicesLib:
            def __init__(self, rc: int, out_json: str | None, err_msg: str | None) -> None:
                self._rc = rc
                self._out_json = out_json
                self._err_msg = err_msg

            def castforge_free_string(self, ptr: ctypes.c_void_p) -> None:
                if ptr.value:
                    freed_ptrs.append(int(ptr.value))

            def castforge_list_devices(
                self,
                out_devices_ptr: Any,
                out_err_ptr: Any,
            ) -> int:
                if self._out_json is not None:
                    out_devices_ptr._obj.value = _alloc_c_str(self._out_json)
                if self._err_msg is not None:
                    out_err_ptr._obj.value = _alloc_c_str(self._err_msg)
                return self._rc

        # 1. Successful JSON decoding frees the native string buffer.
        client = CastForge.__new__(CastForge)
        mock_ok: Any = _MockDevicesLib(0, json.dumps(devices_payload), None)
        client._lib = mock_ok
        client._lib_path = "mock-libcastforge.so"
        result = client.list_devices()
        self.assertEqual(result, devices_payload["devices"])
        self.assertEqual(len(freed_ptrs), 1)

        # 2. Module-level helper delegates to CastForge(lib_path=...).list_devices().
        with mock.patch("castforge.CastForge", return_value=client) as cf_cls:
            top_result = list_devices(lib_path="/tmp/fake-libcastforge.so")
        cf_cls.assert_called_once_with(lib_path="/tmp/fake-libcastforge.so")
        self.assertEqual(top_result, devices_payload["devices"])
        self.assertEqual(len(freed_ptrs), 2)

        # 3. Native error (e.g. built without --features gpu-wgpu) propagates and frees out_err.
        wgpu_err = (
            "WGSL GPU execution requires the `gpu-wgpu` Cargo feature; "
            "rebuild CastForge with `--features gpu-wgpu`"
        )
        mock_err: Any = _MockDevicesLib(1, None, wgpu_err)
        client._lib = mock_err
        with self.assertRaises(CastForgeError) as err_ctx:
            client.list_devices()
        self.assertIn("--features gpu-wgpu", str(err_ctx.exception))
        self.assertEqual(len(freed_ptrs), 3)

        # 4. Malformed payload raises CastForgeError and frees out_devices.
        mock_bad: Any = _MockDevicesLib(0, json.dumps({"devices": "bad"}), None)
        client._lib = mock_bad
        with self.assertRaises(CastForgeError) as bad_ctx:
            client.list_devices()
        self.assertIn("devices", str(bad_ctx.exception))
        self.assertEqual(len(freed_ptrs), 4)

    def test_list_devices_missing_symbol_and_live_library(self) -> None:
        class _FakeFn:
            argtypes: list[Any]
            restype: Any

        class _OldLibWithoutListDevices:
            def __init__(self) -> None:
                for sym in (
                    "castforge_abi_version",
                    "castforge_version",
                    "castforge_free_string",
                    "castforge_optimize_mlir",
                    "castforge_compile_mlir",
                    "castforge_compile_mlir_with_config",
                    "castforge_import_model",
                    "castforge_export_model",
                    "castforge_inspect_mlir",
                    "castforge_run_mlir",
                    "castforge_session_create",
                    "castforge_session_destroy",
                    "castforge_session_metadata",
                    "castforge_session_run",
                    "castforge_free_tensors",
                ):
                    setattr(self, sym, _FakeFn())

        # Older libcastforge without castforge_list_devices still binds cleanly.
        old_client = CastForge.__new__(CastForge)
        old_client._lib = _OldLibWithoutListDevices()  # type: ignore[assignment]
        old_client._lib_path = "old-libcastforge.so"
        old_client._bind_symbols()
        with self.assertRaises(CastForgeError) as missing_ctx:
            old_client.list_devices()
        self.assertIn("castforge_list_devices", str(missing_ctx.exception))

        # Live library: either returns adapter dicts (gpu-wgpu enabled) or rebuild guidance.
        try:
            devices = self.cf.list_devices()
        except CastForgeError as exc:
            self.assertIn("gpu-wgpu", str(exc))
        else:
            self.assertIsInstance(devices, list)
            for dev in devices:
                self.assertIsInstance(dev, dict)
                self.assertIn("uri", dev)
                self.assertIn("name", dev)

    def test_session_device_and_fallback_config_validation_and_forwarding(self) -> None:
        # Omitted device and allow_cpu_fallback preserve existing default config keys.
        default_cfg = InferenceSession._build_session_config(
            execution_mode="interpreter",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir=None,
        )
        self.assertEqual(default_cfg, {"execution_mode": "interpreter"})
        self.assertNotIn("device", default_cfg)
        self.assertNotIn("allow_cpu_fallback", default_cfg)

        # Valid device and allow_cpu_fallback are serialized into config_json dict.
        wgpu_cfg = InferenceSession._build_session_config(
            execution_mode="wgpu",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir=None,
            device="vulkan://0",
            allow_cpu_fallback=False,
        )
        self.assertEqual(
            wgpu_cfg,
            {
                "device": "vulkan://0",
                "allow_cpu_fallback": False,
                "execution_mode": "wgpu",
            },
        )

        # Invalid device and allow_cpu_fallback types fail fast with CastForgeError.
        for bad_device in (123, True, ["vulkan://0"]):
            with self.assertRaises(CastForgeError) as dev_ctx:
                InferenceSession._build_session_config(
                    execution_mode="wgpu",
                    config=None,
                    arch=None,
                    intra_op_num_threads=None,
                    cache_dir=None,
                    device=bad_device,  # type: ignore[arg-type]
                )
            self.assertIn("device", str(dev_ctx.exception))

        for bad_fallback in (0, 1, "false"):
            with self.assertRaises(CastForgeError) as fb_ctx:
                InferenceSession._build_session_config(
                    execution_mode="wgpu",
                    config=None,
                    arch=None,
                    intra_op_num_threads=None,
                    cache_dir=None,
                    allow_cpu_fallback=bad_fallback,  # type: ignore[arg-type]
                )
            self.assertIn("allow_cpu_fallback", str(fb_ctx.exception))

        # Verify forwarding through create_session, __init__, from_file, and from_bytes.
        captured_cfgs: list[dict[str, Any]] = []

        def _capture_text(self_sess: InferenceSession, *args: Any, **kwargs: Any) -> None:
            _ = (self_sess, args)
            captured_cfgs.append(dict(kwargs["cfg_dict"]))

        def _capture_file(self_sess: InferenceSession, *args: Any, **kwargs: Any) -> None:
            _ = (self_sess, args)
            captured_cfgs.append(dict(kwargs["cfg_dict"]))

        def _capture_bytes(self_sess: InferenceSession, *args: Any, **kwargs: Any) -> None:
            _ = (self_sess, args)
            captured_cfgs.append(dict(kwargs["cfg_dict"]))

        with (
            mock.patch.object(InferenceSession, "_init_from_mlir_text", _capture_text),
            mock.patch.object(InferenceSession, "_init_from_file", _capture_file),
            mock.patch.object(InferenceSession, "_init_from_bytes", _capture_bytes),
        ):
            self.cf.create_session(
                ADD_MLIR,
                execution_mode="wgpu",
                device="vulkan://0",
                allow_cpu_fallback=False,
            )
            InferenceSession(
                ADD_MLIR,
                execution_mode="wgpu",
                device="cpu://0",
                allow_cpu_fallback=True,
                client=self.cf,
            )
            InferenceSession.from_file(
                Path("/tmp/model.onnx"),
                execution_mode="wgpu",
                device="vulkan://1",
                allow_cpu_fallback=False,
                client=self.cf,
            )
            InferenceSession.from_bytes(
                ADD_MLIR.encode("utf-8"),
                execution_mode="wgpu",
                device="auto",
                allow_cpu_fallback=True,
                client=self.cf,
            )

        self.assertEqual(
            captured_cfgs,
            [
                {
                    "device": "vulkan://0",
                    "allow_cpu_fallback": False,
                    "execution_mode": "wgpu",
                },
                {
                    "device": "cpu://0",
                    "allow_cpu_fallback": True,
                    "execution_mode": "wgpu",
                },
                {
                    "device": "vulkan://1",
                    "allow_cpu_fallback": False,
                    "execution_mode": "wgpu",
                },
                {
                    "device": "auto",
                    "allow_cpu_fallback": True,
                    "execution_mode": "wgpu",
                },
            ],
        )

    def test_session_metadata_properties_cpu_and_mocked_wgpu(self) -> None:
        # 1. Live interpreter session: device_uri/adapter_name are None, openmp_enabled is False.
        with InferenceSession(ADD_MLIR, execution_mode="interpreter", client=self.cf) as sess:
            self.assertEqual(sess.execution_mode, "interpreter")
            self.assertIsNone(sess.device_uri)
            self.assertIsNone(sess.adapter_name)
            self.assertFalse(sess.openmp_enabled)
            self.assertEqual(sess.intra_op_num_threads, 1)
            for attr in ("device_uri", "adapter_name", "openmp_enabled", "intra_op_num_threads"):
                with self.assertRaises(AttributeError):
                    setattr(sess, attr, "mutated")

        # 2. Live compiled session with intra_op_num_threads exposes threading metadata.
        with self.cf.create_session(
            GEMM_MLIR,
            execution_mode="compiled",
            intra_op_num_threads=2,
        ) as compiled_sess:
            self.assertEqual(compiled_sess.execution_mode, "compiled")
            self.assertIsNone(compiled_sess.device_uri)
            self.assertIsNone(compiled_sess.adapter_name)
            self.assertIsInstance(compiled_sess.openmp_enabled, bool)
            self.assertEqual(compiled_sess.intra_op_num_threads, 2)

        # 3. Mocked wgpu session end-to-end through C ABI config_json and session metadata.
        captured_config_json: list[dict[str, Any]] = []
        keepalive: list[Any] = []
        wgpu_meta = {
            "function": "add",
            "execution_mode": "wgpu",
            "openmp_enabled": False,
            "intra_op_num_threads": 4,
            "device_uri": "vulkan://0",
            "adapter_name": "llvmpipe (LLVM 19.1.1)",
            "inputs": [],
            "outputs": [],
        }

        class _MockWgpuLib:
            def castforge_free_string(self, ptr: ctypes.c_void_p) -> None:
                _ = ptr

            def castforge_session_destroy(self, handle: ctypes.c_void_p) -> None:
                _ = handle

            def castforge_session_create(
                self,
                src: bytes,
                fn: bytes | None,
                pipe: bytes | None,
                weights: bytes | None,
                cfg: bytes,
                out_sess: Any,
                out_err: Any,
            ) -> int:
                _ = (src, fn, pipe, weights, out_err)
                captured_config_json.append(json.loads(cfg.decode("utf-8")))
                out_sess._obj.value = 0x1234
                return 0

            def castforge_session_metadata(
                self,
                handle: ctypes.c_void_p,
                out_meta: Any,
                out_err: Any,
            ) -> int:
                _ = (handle, out_err)
                buf = ctypes.create_string_buffer(json.dumps(wgpu_meta).encode("utf-8"))
                keepalive.append(buf)
                out_meta._obj.value = ctypes.addressof(buf)
                return 0

        mock_client = CastForge.__new__(CastForge)
        mock_client._lib = _MockWgpuLib()  # type: ignore[assignment]
        mock_client._lib_path = "mock-wgpu-libcastforge.so"

        with mock_client.create_session(
            ADD_MLIR,
            execution_mode="wgpu",
            device="vulkan://0",
            allow_cpu_fallback=False,
        ) as wgpu_sess:
            self.assertEqual(wgpu_sess.function_name, "add")
            self.assertEqual(wgpu_sess.execution_mode, "wgpu")
            self.assertEqual(wgpu_sess.device_uri, "vulkan://0")
            self.assertEqual(wgpu_sess.adapter_name, "llvmpipe (LLVM 19.1.1)")
            self.assertFalse(wgpu_sess.openmp_enabled)
            self.assertEqual(wgpu_sess.intra_op_num_threads, 4)

        self.assertEqual(
            captured_config_json,
            [
                {
                    "device": "vulkan://0",
                    "allow_cpu_fallback": False,
                    "execution_mode": "wgpu",
                }
            ],
        )

    def test_allow_lossy_narrowing_config_validation_and_forwarding(self) -> None:
        default_cfg = InferenceSession._build_session_config(
            execution_mode="interpreter",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir=None,
        )
        self.assertNotIn("allow_lossy_narrowing", default_cfg)

        opt_cfg = InferenceSession._build_session_config(
            execution_mode="interpreter",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir=None,
            allow_lossy_narrowing=True,
        )
        self.assertEqual(
            opt_cfg,
            {"allow_lossy_narrowing": True, "execution_mode": "interpreter"},
        )

        for bad_val in (0, 1, "true", ["true"]):
            with self.assertRaises(CastForgeError) as ctx:
                InferenceSession._build_session_config(
                    execution_mode="interpreter",
                    config=None,
                    arch=None,
                    intra_op_num_threads=None,
                    cache_dir=None,
                    allow_lossy_narrowing=bad_val,  # type: ignore[arg-type]
                )
            self.assertIn("allow_lossy_narrowing", str(ctx.exception))

        captured_cfgs: list[dict[str, Any]] = []

        def _capture(self_sess: InferenceSession, *args: Any, **kwargs: Any) -> None:
            _ = (self_sess, args)
            captured_cfgs.append(dict(kwargs["cfg_dict"]))

        with (
            mock.patch.object(InferenceSession, "_init_from_mlir_text", _capture),
            mock.patch.object(InferenceSession, "_init_from_file", _capture),
            mock.patch.object(InferenceSession, "_init_from_bytes", _capture),
        ):
            self.cf.create_session(ADD_MLIR, allow_lossy_narrowing=True)
            InferenceSession(ADD_MLIR, allow_lossy_narrowing=False, client=self.cf)
            InferenceSession.from_file(
                Path("/tmp/model.onnx"),
                allow_lossy_narrowing=True,
                client=self.cf,
            )
            InferenceSession.from_bytes(
                ADD_MLIR.encode("utf-8"),
                allow_lossy_narrowing=False,
                client=self.cf,
            )

        self.assertEqual(
            captured_cfgs,
            [
                {"allow_lossy_narrowing": True, "execution_mode": "interpreter"},
                {"allow_lossy_narrowing": False, "execution_mode": "interpreter"},
                {"allow_lossy_narrowing": True, "execution_mode": "interpreter"},
                {"allow_lossy_narrowing": False, "execution_mode": "interpreter"},
            ],
        )

    def test_interpreter_exactness_guards_f64_and_i64_boundaries(self) -> None:
        f64_mlir = """
module @f64_mod {
  func.func @add_f64(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {
    %c = stablehlo.add %a, %b : tensor<2xf64>
    func.return %c : tensor<2xf64>
  }
}
"""
        # Default interpreter session rejects f64 with actionable error.
        with self.assertRaises(CastForgeError) as f64_ctx:
            self.cf.create_session(f64_mlir)
        f64_err = str(f64_ctx.exception)
        self.assertIn("f64", f64_err)
        self.assertIn('execution_mode: "compiled"', f64_err)
        self.assertIn("allow_lossy_narrowing: true", f64_err)

        # Opt-in interpreter session allows f64.
        with self.cf.create_session(f64_mlir, allow_lossy_narrowing=True) as f64_opt_sess:
            a_f64 = _MockDLPackTensor(struct.pack("<2d", 1.5, -2.25), (2,), (2, 64, 1))
            b_f64 = _MockDLPackTensor(struct.pack("<2d", 0.5, 1.25), (2,), (2, 64, 1))
            outs = f64_opt_sess.run([a_f64, b_f64])
            self.assertEqual(len(outs), 1)
            self.assertEqual(outs[0].tolist(), [2.0, -1.0])

        # Default interpreter enforces exact 24-bit integer boundary (16777216 vs 16777217).
        i64_id_mlir = """
module @i64_id_mod {
  func.func @id_i64(%ids: tensor<2xi64>) -> tensor<2xi64> {
    func.return %ids : tensor<2xi64>
  }
}
"""
        exact_in = _MockDLPackTensor(struct.pack("<2q", 16777216, -16777216), (2,), (0, 64, 1))
        oob_in = _MockDLPackTensor(struct.pack("<2q", 16777216, 16777217), (2,), (0, 64, 1))

        with self.cf.create_session(i64_id_mlir) as i64_sess:
            ok_outs = i64_sess.run([exact_in])
            self.assertEqual(ok_outs[0].tolist(), [16777216, -16777216])

            with self.assertRaises(CastForgeError) as oob_ctx:
                i64_sess.run([oob_in])
            oob_err = str(oob_ctx.exception)
            self.assertIn("input 0", oob_err)
            self.assertIn("element 1", oob_err)
            self.assertIn("16777217", oob_err)
            self.assertIn('execution_mode: "compiled"', oob_err)
            self.assertIn("allow_lossy_narrowing: true", oob_err)

        # Opt-in interpreter allows narrowing beyond 2^24.
        with self.cf.create_session(i64_id_mlir, allow_lossy_narrowing=True) as opt_i64_sess:
            opt_outs = opt_i64_sess.run([oob_in])
            self.assertEqual(len(opt_outs), 1)
            self.assertEqual(opt_outs[0].tolist(), [16777216, 16777216])

        # Compiled mode preserves exact 64-bit values without opt-in.
        with self.cf.create_session(i64_id_mlir, execution_mode="compiled") as comp_sess:
            comp_outs = comp_sess.run([oob_in])
            self.assertEqual(comp_outs[0].tolist(), [16777216, 16777217])

    def test_session_output_names_filtering_reordering_and_validation(self) -> None:
        multi_mlir = (
            "module @multi_out {\n"
            "  func.func @f(%a: tensor<2xf32>, %b: tensor<2xf32>) "
            "-> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {\n"
            "    %s = stablehlo.add %a, %b : tensor<2xf32>\n"
            "    %d = stablehlo.subtract %a, %b : tensor<2xf32>\n"
            "    %p = stablehlo.multiply %a, %b : tensor<2xf32>\n"
            "    func.return %s, %d, %p : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        a_mv = memoryview(array.array("f", [5.0, 7.0]))
        b_mv = memoryview(array.array("f", [2.0, 3.0]))

        with InferenceSession(multi_mlir, client=self.cf) as sess:
            out_specs = sess.get_outputs()
            self.assertEqual(len(out_specs), 3)
            name0, name1, name2 = (spec.name for spec in out_specs)

            # Subset selection decodes only the requested output and cleans up the batch.
            with mock.patch.object(
                InferenceSession,
                "_decode_output_tensor",
                wraps=InferenceSession._decode_output_tensor,
            ) as decode_spy:
                subset = sess.run([a_mv, b_mv], output_names=[name1], return_tensors=True)
                self.assertEqual(decode_spy.call_count, 1)
            self.assertEqual(len(subset), 1)
            sub_owner = subset[0]._owner
            assert sub_owner is not None
            orig_sub_free = sub_owner._lib.castforge_free_tensors
            sub_free_calls = 0

            class _SubCountingLib:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal sub_free_calls
                    sub_free_calls += 1
                    orig_sub_free(ptr, count)

            sub_owner._lib = _SubCountingLib()
            self.assertEqual(
                list(struct.unpack("<2f", ctypes.string_at(subset[0]._data_ptr, 8))),
                [3.0, 4.0],
            )
            self.assertEqual(sub_free_calls, 0)
            subset[0].close()
            self.assertEqual(sub_free_calls, 1)

            # Reordering outputs.
            reordered = sess.run([a_mv, b_mv], output_names=[name2, name0])
            self.assertEqual(len(reordered), 2)
            self.assertEqual(list(reordered[0]), [10.0, 21.0])
            self.assertEqual(list(reordered[1]), [7.0, 10.0])

            # %-stripped output name resolution when metadata names carry '%' prefixes.
            prefixed_specs = (
                TensorSpec("%sum", (2,), "f32", int(CastForgeDType.F32), 2, 8),
                TensorSpec("%diff", (2,), "f32", int(CastForgeDType.F32), 2, 8),
                TensorSpec("%prod", (2,), "f32", int(CastForgeDType.F32), 2, 8),
            )
            with mock.patch.object(sess, "_outputs", prefixed_specs):
                stripped_outs = sess.run([a_mv, b_mv], output_names=["prod", "%sum"])
                self.assertEqual(len(stripped_outs), 2)
                self.assertEqual(list(stripped_outs[0]), [10.0, 21.0])
                self.assertEqual(list(stripped_outs[1]), [7.0, 10.0])

            # Repeated output names retain separate batch_owner refs per returned tensor.
            repeated = sess.run([a_mv, b_mv], output_names=[name1, name1], return_tensors=True)
            self.assertEqual(len(repeated), 2)
            rep_owner = repeated[0]._owner
            assert rep_owner is not None
            self.assertIs(rep_owner, repeated[1]._owner)
            orig_rep_free = rep_owner._lib.castforge_free_tensors
            rep_free_calls = 0

            class _RepCountingLib:
                def castforge_free_tensors(self, ptr: Any, count: int) -> None:
                    nonlocal rep_free_calls
                    rep_free_calls += 1
                    orig_rep_free(ptr, count)

            rep_owner._lib = _RepCountingLib()
            self.assertEqual(
                list(struct.unpack("<2f", ctypes.string_at(repeated[0]._data_ptr, 8))),
                [3.0, 4.0],
            )
            repeated[0].close()
            self.assertEqual(rep_free_calls, 0)
            self.assertEqual(
                list(struct.unpack("<2f", ctypes.string_at(repeated[1]._data_ptr, 8))),
                [3.0, 4.0],
            )
            repeated[1].close()
            self.assertEqual(rep_free_calls, 1)

            # Empty output_names=[] returns [] without decoding and frees native outputs.
            orig_lib_free = sess._client._lib.castforge_free_tensors
            empty_free_calls = 0

            def _counting_free(ptr: Any, count: int) -> None:
                nonlocal empty_free_calls
                empty_free_calls += 1
                orig_lib_free(ptr, count)

            with (
                mock.patch.object(
                    InferenceSession,
                    "_decode_output_tensor",
                    wraps=InferenceSession._decode_output_tensor,
                ) as decode_spy,
                mock.patch.object(
                    sess._client._lib,
                    "castforge_free_tensors",
                    side_effect=_counting_free,
                ),
            ):
                empty_outs = sess.run([a_mv, b_mv], output_names=[])
                self.assertEqual(empty_outs, [])
                self.assertEqual(decode_spy.call_count, 0)
                self.assertEqual(empty_free_calls, 1)

            # Validation errors must reject before native execution.
            with mock.patch.object(
                sess._client._lib,
                "castforge_session_run",
                side_effect=AssertionError("native run should not be invoked"),
            ):
                with self.assertRaises(TypeError):
                    sess.run([a_mv, b_mv], output_names=name0)
                with self.assertRaises(TypeError):
                    sess.run([a_mv, b_mv], output_names=name0.encode())  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    sess.run([a_mv, b_mv], output_names=[123])  # type: ignore[list-item]
                with self.assertRaisesRegex(ValueError, "Unknown output name"):
                    sess.run([a_mv, b_mv], output_names=["does_not_exist"])

            # Ambiguous stripped or exact output names raise ValueError before native execution.
            ambig_specs = (
                TensorSpec("%y", (2,), "f32", int(CastForgeDType.F32), 2, 8),
                TensorSpec("%%y", (2,), "f32", int(CastForgeDType.F32), 2, 8),
                TensorSpec("%dup", (2,), "f32", int(CastForgeDType.F32), 2, 8),
                TensorSpec("%dup", (2,), "f32", int(CastForgeDType.F32), 2, 8),
            )
            with (
                mock.patch.object(sess, "_outputs", ambig_specs),
                mock.patch.object(
                    sess._client._lib,
                    "castforge_session_run",
                    side_effect=AssertionError("native run should not be invoked"),
                ),
            ):
                self.assertEqual(sess._resolve_output_indices(["%y", "%%y"]), [0, 1])
                with self.assertRaisesRegex(ValueError, "Ambiguous output name"):
                    sess.run([a_mv, b_mv], output_names=["y"])
                with self.assertRaisesRegex(ValueError, "Ambiguous output name"):
                    sess.run([a_mv, b_mv], output_names=["%dup"])

    def test_session_dict_input_validation_extra_keys_and_alias_collisions(self) -> None:
        a_mv = memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0]))
        b_mv = memoryview(array.array("f", [10.0, 20.0, 30.0, 40.0]))

        with InferenceSession(ADD_MLIR, client=self.cf) as sess:
            in_specs = sess.get_inputs()
            self.assertEqual(len(in_specs), 2)
            name_a, name_b = in_specs[0].name, in_specs[1].name

            # Valid dict keys work.
            res = sess.run({name_a: a_mv, name_b: b_mv})
            self.assertEqual(list(res[0]), [11.0, 22.0, 33.0, 44.0])

            # Validation errors must reject before native execution.
            with mock.patch.object(
                sess._client._lib,
                "castforge_session_run",
                side_effect=AssertionError("native run should not be invoked"),
            ):
                # Extra / unexpected dictionary key raises ValueError.
                with self.assertRaisesRegex(ValueError, "Unexpected input key"):
                    sess.run({name_a: a_mv, name_b: b_mv, "extra": a_mv})

                # Missing required dictionary key still raises KeyError.
                with self.assertRaises(KeyError):
                    sess.run({name_a: a_mv})

            # When input metadata uses '%' prefixes, exact and stripped keys both work,
            # while supplying both "%x" and "x" raises ValueError instead of shadowing.
            prefixed_in_specs = (
                TensorSpec("%a", (4,), "f32", int(CastForgeDType.F32), 4, 16),
                TensorSpec("%b", (4,), "f32", int(CastForgeDType.F32), 4, 16),
            )
            with mock.patch.object(sess, "_inputs", prefixed_in_specs):
                res_exact = sess.run({"%a": a_mv, "%b": b_mv})
                self.assertEqual(list(res_exact[0]), [11.0, 22.0, 33.0, 44.0])
                res_stripped = sess.run({"a": a_mv, "b": b_mv})
                self.assertEqual(list(res_stripped[0]), [11.0, 22.0, 33.0, 44.0])
                with mock.patch.object(
                    sess._client._lib,
                    "castforge_session_run",
                    side_effect=AssertionError("native run should not be invoked"),
                ):
                    with self.assertRaisesRegex(ValueError, "Duplicate input keys"):
                        sess.run({"%a": a_mv, "a": b_mv, "b": b_mv})
                    with self.assertRaisesRegex(ValueError, "Unexpected input key"):
                        sess.run({"%a": a_mv, "b": b_mv, "extra": a_mv})

        # Zero-input model rejects unexpected dictionary keys with ValueError.
        zero_in_mlir = (
            "module @zero_in {\n"
            "  func.func @const_only() -> tensor<2xf32> {\n"
            "    %c = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>\n"
            "    func.return %c : tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(zero_in_mlir, client=self.cf) as zero_sess:
            self.assertEqual(list(zero_sess.run({})[0]), [3.0, 4.0])
            self.assertEqual(list(zero_sess.run()[0]), [3.0, 4.0])
            with self.assertRaisesRegex(ValueError, "Unexpected input key"):
                zero_sess.run({"unexpected": a_mv})

    def test_iobinding_buffers_dlpack_and_repeated_inplace_updates(self) -> None:
        for mode in ("interpreter", "compiled"):
            with self.cf.create_session(ADD_MLIR, execution_mode=mode) as sess:
                out_spec = sess.get_outputs()[0]
                with sess.io_binding() as io:
                    self.assertIsInstance(io, IOBinding)
                    a_arr = array.array("f", [1.0, 2.0, 3.0, 4.0])
                    b_arr = array.array("f", [10.0, 20.0, 30.0, 40.0])
                    out_buf = bytearray(16)
                    out_mv = memoryview(out_buf).cast("f")

                    io.bind_cpu_input("a", a_arr)
                    io.bind_input("%b", b_arr)
                    io.bind_output(out_spec.name, out_mv)
                    self.assertEqual(io.get_outputs(), [out_mv])

                    # Step 1: initial run writes in-place into out_mv/out_buf.
                    sess.run_with_iobinding(io)
                    self.assertEqual(list(out_mv), [11.0, 22.0, 33.0, 44.0])

                    # Step 2: mutate bound inputs in-place and re-run without re-binding.
                    a_arr[0] = 5.0
                    b_arr[3] = 60.0
                    sess.run_with_iobinding(io)
                    self.assertEqual(list(out_mv), [15.0, 22.0, 33.0, 64.0])

                    # Step 3: bind raw bytearray output directly.
                    raw_out = bytearray(16)
                    io.bind_output(out_spec.name.lstrip("%"), raw_out)
                    sess.run_with_iobinding(io)
                    self.assertEqual(list(struct.unpack("<4f", raw_out)), [15.0, 22.0, 33.0, 64.0])

                    # Step 4: CPU DLPack input and output binding with proper deleter lifecycle.
                    dl_a = _MockDLPackTensor(
                        struct.pack("<4f", 2.0, 4.0, 6.0, 8.0),
                        (4,),
                        (_DL_DTYPE_FLOAT, 32, 1),
                    )
                    dl_out = _MockDLPackTensor(
                        bytes(16),
                        (4,),
                        (_DL_DTYPE_FLOAT, 32, 1),
                    )
                    io.bind_input("a", dl_a)
                    io.bind_output(out_spec.name, dl_out)
                    self.assertEqual(dl_a.deleter_calls, 0)
                    self.assertEqual(dl_out.deleter_calls, 0)

                    sess.run_with_iobinding(io)
                    self.assertEqual(
                        list(struct.unpack("<4f", dl_out._buf.raw)),
                        [12.0, 24.0, 36.0, 68.0],
                    )

                    io.clear_binding_inputs()
                    io.clear_binding_outputs()
                    self.assertEqual(dl_a.deleter_calls, 1)
                    self.assertEqual(dl_out.deleter_calls, 1)

                # User's own memoryview must still be usable after IOBinding closes.
                self.assertEqual(list(out_mv), [15.0, 22.0, 33.0, 64.0])
                out_mv.release()

    def test_iobinding_numpy_arrays_and_readonly_rejection(self) -> None:
        if _NP is None:
            self.skipTest("NumPy is not installed")
        with self.cf.create_session(ADD_MLIR, execution_mode="compiled") as sess:
            out_name = sess.get_outputs()[0].name
            a = _NP.array([1.0, 2.0, 3.0, 4.0], dtype=_NP.float32)
            b = _NP.array([0.5, 1.5, 2.5, 3.5], dtype=_NP.float32)
            out = _NP.zeros((4,), dtype=_NP.float32)
            out_ptr = int(out.ctypes.data)

            with sess.io_binding() as io:
                io.bind_cpu_input("a", a)
                io.bind_cpu_input("b", b)
                io.bind_output(out_name, out)
                sess.run_with_iobinding(io)
                self.assertEqual(out.tolist(), [1.5, 3.5, 5.5, 7.5])
                self.assertEqual(int(out.ctypes.data), out_ptr)

                a[:] = [10.0, 20.0, 30.0, 40.0]
                sess.run_with_iobinding(io)
                self.assertEqual(out.tolist(), [10.5, 21.5, 32.5, 43.5])

                ro = _NP.zeros((4,), dtype=_NP.float32)
                ro.flags.writeable = False
                with self.assertRaisesRegex(ValueError, "writeable"):
                    io.bind_output(out_name, ro)

                non_contig = _NP.zeros((8,), dtype=_NP.float32)[::2]
                with self.assertRaisesRegex(ValueError, "C-contiguous"):
                    io.bind_output(out_name, non_contig)

                wrong_shape = _NP.zeros((2, 2), dtype=_NP.float32)
                with self.assertRaisesRegex(ValueError, "rank mismatch"):
                    io.bind_output(out_name, wrong_shape)

    def test_iobinding_validation_errors_and_missing_symbol_guard(self) -> None:
        with (
            self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess,
            self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as other_sess,
        ):
            out_name = sess.get_outputs()[0].name
            io = sess.io_binding()

            # Read-only bytes and read-only memoryview rejected as outputs.
            with self.assertRaisesRegex(ValueError, "writable"):
                io.bind_output(out_name, bytes(16))
            ro_mv = memoryview(bytearray(16)).cast("f").toreadonly()
            try:
                with self.assertRaisesRegex(ValueError, "writable"):
                    io.bind_output(out_name, ro_mv)
            finally:
                ro_mv.release()

            # Wrong byte length / wrong shape rejected.
            with self.assertRaisesRegex(ValueError, "byte length mismatch"):
                io.bind_output(out_name, bytearray(8))
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                io.bind_output(out_name, array.array("f", [0.0, 0.0]))

            # Non-CPU DLPack and non-contiguous DLPack rejected with ValueError.
            gpu_dl = _MockDLPackTensor(
                bytes(16),
                (4,),
                (_DL_DTYPE_FLOAT, 32, 1),
                device=(2, 0),
            )
            with self.assertRaisesRegex(ValueError, "only CPU"):
                io.bind_output(out_name, gpu_dl)

            non_contig_dl = _MockDLPackTensor(
                bytes(16),
                (4,),
                (_DL_DTYPE_FLOAT, 32, 1),
                strides=(2,),
            )
            with self.assertRaisesRegex(ValueError, "C-contiguous"):
                io.bind_output(out_name, non_contig_dl)
            self.assertEqual(non_contig_dl.deleter_calls, 1)

            # Unbound inputs/outputs rejected.
            with self.assertRaisesRegex(CastForgeError, "not bound"):
                sess.run_with_iobinding(io)

            # Mismatched session rejected.
            with self.assertRaisesRegex(ValueError, "different InferenceSession"):
                other_sess.run_with_iobinding(io)

            # Missing symbol guard on older shared library.
            io.bind_input("a", array.array("f", [1.0, 2.0, 3.0, 4.0]))
            io.bind_input("b", array.array("f", [1.0, 2.0, 3.0, 4.0]))
            io.bind_output(out_name, bytearray(16))

            class _LegacyLib:
                pass

            with mock.patch.object(sess._client, "_lib", _LegacyLib()):
                with self.assertRaisesRegex(CastForgeError, "castforge_session_run_into"):
                    sess.run_with_iobinding(io)

            io.close()
            with self.assertRaisesRegex(CastForgeError, "closed"):
                sess.run_with_iobinding(io)

        # Closed session rejected.
        with self.assertRaisesRegex(CastForgeError, "closed"):
            sess.io_binding()
        with self.assertRaisesRegex(CastForgeError, "closed"):
            sess.run_with_iobinding(io)

    def test_iobinding_index_bytearray_readonly_dlpack_and_ambiguous_names(self) -> None:
        # 1. INDEX buffer-protocol coercion (array.array("q") -> INDEX).
        idx_spec = TensorSpec("idx", (2,), "index", int(CastForgeDType.INDEX), 2, 16)
        out_arr = array.array("q", [0, 0])
        keepalive: list[Any] = []
        ctensor = InferenceSession._prepare_output_tensor(out_arr, idx_spec, None, keepalive)
        try:
            self.assertEqual(ctensor.dtype, int(CastForgeDType.INDEX))
            self.assertEqual(ctensor.byte_len, 16)
            self.assertEqual(ctensor.rank, 1)
        finally:
            from castforge import _release_keepalive

            _release_keepalive(keepalive)

        # 2. Static 2D U8 bytearray succeeds; dynamic-shape bytearray raises clear ValueError.
        u8_2d_mlir = (
            "module @u8_2d {\n"
            "  func.func @id_u8(%x: tensor<2x3xui8>) -> tensor<2x3xui8> {\n"
            "    func.return %x : tensor<2x3xui8>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(u8_2d_mlir, execution_mode="interpreter") as u8_sess:
            raw_in = memoryview(bytearray([1, 2, 3, 4, 5, 6])).cast("B", shape=(2, 3))
            raw_out = bytearray(6)
            try:
                with u8_sess.io_binding() as io:
                    io.bind_input(u8_sess.get_inputs()[0].name, raw_in)
                    io.bind_output(u8_sess.get_outputs()[0].name, raw_out)
                    u8_sess.run_with_iobinding(io)
                self.assertEqual(list(raw_out), [1, 2, 3, 4, 5, 6])
            finally:
                raw_in.release()

        dyn_mlir = (
            "module @dyn_ba {\n"
            "  func.func @id_dyn(%x: tensor<?xf32>) -> tensor<?xf32> {\n"
            "    func.return %x : tensor<?xf32>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(dyn_mlir, execution_mode="interpreter") as dyn_sess:
            with dyn_sess.io_binding() as io:
                with self.assertRaisesRegex(ValueError, "dynamic shape"):
                    io.bind_output(dyn_sess.get_outputs()[0].name, bytearray(16))

        # 3. Read-only DLPack producers (flags.writeable=False or readonly buffer) rejected.
        class _ReadOnlyFlagDLPack(_MockDLPackTensor):
            class _Flags:
                writeable = False

            flags = _Flags()

        class _ReadOnlyBufDLPack(_MockDLPackTensor):
            def __init__(self, data: bytes) -> None:
                super().__init__(data, (4,), (_DL_DTYPE_FLOAT, 32, 1))
                self._ro_data = data

            def __buffer__(self, flags: int) -> memoryview:
                return memoryview(self._ro_data)

        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            out_name = sess.get_outputs()[0].name
            ro_flag = _ReadOnlyFlagDLPack(bytes(16), (4,), (_DL_DTYPE_FLOAT, 32, 1))
            ro_buf = _ReadOnlyBufDLPack(bytes(16))
            with sess.io_binding() as io:
                with self.assertRaisesRegex(ValueError, "writeable"):
                    io.bind_output(out_name, ro_flag)
                with self.assertRaisesRegex(ValueError, "writable"):
                    io.bind_output(out_name, ro_buf)
            self.assertEqual(ro_flag.deleter_calls, 0)
            self.assertEqual(ro_buf.deleter_calls, 0)

            # 4. Non-str and ambiguous IOBinding input/output names rejected.
            ambig_in_specs = (
                TensorSpec("%x", (4,), "f32", int(CastForgeDType.F32), 4, 16),
                TensorSpec("%%x", (4,), "f32", int(CastForgeDType.F32), 4, 16),
            )
            ambig_out_specs = (
                TensorSpec("%y", (4,), "f32", int(CastForgeDType.F32), 4, 16),
                TensorSpec("%%y", (4,), "f32", int(CastForgeDType.F32), 4, 16),
            )
            with (
                mock.patch.object(sess, "_inputs", ambig_in_specs),
                mock.patch.object(sess, "_outputs", ambig_out_specs),
            ):
                with sess.io_binding() as io:
                    with self.assertRaises(TypeError):
                        io.bind_input(123, bytearray(16))  # type: ignore[arg-type]
                    with self.assertRaises(TypeError):
                        io.bind_output(123, bytearray(16))  # type: ignore[arg-type]
                    with self.assertRaisesRegex(ValueError, "Ambiguous input name"):
                        io.bind_input("x", bytearray(16))
                    with self.assertRaisesRegex(ValueError, "Ambiguous output name"):
                        io.bind_output("y", bytearray(16))
                    # Exact matches remain unambiguous.
                    io.bind_input("%x", bytearray(16))
                    io.bind_input("%%x", bytearray(16))
                    io.bind_output("%y", bytearray(16))
                    io.bind_output("%%y", bytearray(16))

    def test_endianness_validation_memoryview_and_numpy(self) -> None:
        from castforge import _dtype_from_format

        # 1. Direct _dtype_from_format validation on both little-endian and big-endian hosts.
        with mock.patch.object(sys, "byteorder", "little"):
            self.assertEqual(_dtype_from_format("<f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("=f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("@f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format(">b", 1), int(CastForgeDType.I8))
            self.assertEqual(_dtype_from_format("<B", 1), int(CastForgeDType.U8))
            self.assertEqual(_dtype_from_format("!?", 1), int(CastForgeDType.I1))
            for fmt, size in ((">f", 4), ("!f", 4), (">q", 8), ("!d", 8)):
                with self.assertRaisesRegex(
                    ValueError, "Input `x`.*non-native big-endian.*native byte order"
                ):
                    _dtype_from_format(fmt, size, role="Input", name="x")

        with mock.patch.object(sys, "byteorder", "big"):
            self.assertEqual(_dtype_from_format(">f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("!f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("=f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("@f", 4), int(CastForgeDType.F32))
            self.assertEqual(_dtype_from_format("<b", 1), int(CastForgeDType.I8))
            self.assertEqual(_dtype_from_format(">B", 1), int(CastForgeDType.U8))
            self.assertEqual(_dtype_from_format("<?", 1), int(CastForgeDType.I1))
            for fmt, size in (("<f", 4), ("<q", 8), ("<d", 8)):
                with self.assertRaisesRegex(
                    ValueError, "Output `y`.*non-native little-endian.*native byte order"
                ):
                    _dtype_from_format(fmt, size, role="Output", name="y")

        # 2. End-to-end memoryview foreign-endian rejection in run, bind_cpu_input, bind_output.
        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            out_name = sess.get_outputs()[0].name
            be_arr = (ctypes.c_float.__ctype_be__ * 4)(1.0, 2.0, 3.0, 4.0)
            le_arr = (ctypes.c_float.__ctype_le__ * 4)(1.0, 2.0, 3.0, 4.0)
            native_b = array.array("f", [10.0, 20.0, 30.0, 40.0])

            with mock.patch.object(sys, "byteorder", "little"):
                with self.assertRaisesRegex(ValueError, "Input `a`.*non-native.*native byte order"):
                    sess.run([be_arr, native_b])
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(
                        ValueError, "Input `a`.*non-native.*native byte order"
                    ):
                        io.bind_cpu_input("a", be_arr)
                    with self.assertRaisesRegex(
                        ValueError, f"Output `{out_name}`.*non-native.*native byte order"
                    ):
                        io.bind_output(out_name, be_arr)

            with mock.patch.object(sys, "byteorder", "big"):
                with self.assertRaisesRegex(ValueError, "Input `a`.*non-native.*native byte order"):
                    sess.run([le_arr, native_b])
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(
                        ValueError, "Input `a`.*non-native.*native byte order"
                    ):
                        io.bind_cpu_input("a", le_arr)
                    with self.assertRaisesRegex(
                        ValueError, f"Output `{out_name}`.*non-native.*native byte order"
                    ):
                        io.bind_output(out_name, le_arr)

        # 3. Single-byte buffers continue to succeed regardless of host byte order.
        u8_mlir = (
            "module @u8_id {\n"
            "  func.func @id_u8(%x: tensor<4xui8>) -> tensor<4xui8> {\n"
            "    func.return %x : tensor<4xui8>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(u8_mlir, execution_mode="interpreter") as u8_sess:
            u8_in = (ctypes.c_uint8 * 4)(1, 2, 3, 4)
            u8_out = (ctypes.c_uint8 * 4)()
            for order in ("little", "big"):
                with mock.patch.object(sys, "byteorder", order):
                    outs = u8_sess.run([u8_in])
                    self.assertEqual(list(outs[0]), [1, 2, 3, 4])
                    with u8_sess.io_binding() as io:
                        io.bind_cpu_input(u8_sess.get_inputs()[0].name, u8_in)
                        io.bind_output(u8_sess.get_outputs()[0].name, u8_out)
                        u8_sess.run_with_iobinding(io)
                        self.assertEqual(list(u8_out), [1, 2, 3, 4])

        # 4. NumPy foreign-endian rejection via mock NumPy (runs even when NumPy is not installed).
        class _MockFlags:
            def __init__(self, *, writeable: bool = True, c_contiguous: bool = True) -> None:
                self.writeable = writeable
                self.c_contiguous = c_contiguous

        class _MockDType:
            def __init__(self, name: str, *, isnative: bool, itemsize: int) -> None:
                self.name = name
                self.isnative = isnative
                self.itemsize = itemsize

            def __str__(self) -> str:
                return f">{self.name}" if not self.isnative else self.name

        class _MockCtypes:
            def __init__(self, data: int) -> None:
                self.data = data

        class _MockNDArray:
            def __init__(
                self,
                buf: bytearray,
                shape: tuple[int, ...],
                dtype: _MockDType,
                *,
                writeable: bool = True,
                c_contiguous: bool = True,
            ) -> None:
                self._buf = buf
                self._c_view = (ctypes.c_char * len(buf)).from_buffer(buf) if buf else None
                self.shape = shape
                self.dtype = dtype
                self.nbytes = len(buf)
                self.flags = _MockFlags(writeable=writeable, c_contiguous=c_contiguous)
                self.ctypes = _MockCtypes(
                    ctypes.addressof(self._c_view) if self._c_view is not None else 0
                )

        class _MockNumPy:
            ndarray = _MockNDArray

            @staticmethod
            def ascontiguousarray(val: Any, dtype: Any = None) -> _MockNDArray:
                if isinstance(val, _MockNDArray):
                    return val
                raise TypeError("unexpected conversion")

        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            out_name = sess.get_outputs()[0].name
            foreign_f32 = _MockNDArray(
                bytearray(16), (4,), _MockDType("float32", isnative=False, itemsize=4)
            )
            native_f32 = _MockNDArray(
                bytearray(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
                (4,),
                _MockDType("float32", isnative=True, itemsize=4),
            )
            with mock.patch.object(sess, "_np_mod", _MockNumPy):
                with self.assertRaisesRegex(
                    ValueError, "Input `a`.*non-native byte order.*native byte order"
                ):
                    sess.run([foreign_f32, native_f32])
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(
                        ValueError, "Input `a`.*non-native byte order.*native byte order"
                    ):
                        io.bind_cpu_input("a", foreign_f32)
                    with self.assertRaisesRegex(
                        ValueError,
                        f"Output `{out_name}`.*non-native byte order.*native byte-order",
                    ):
                        io.bind_output(out_name, foreign_f32)

        if _NP is not None:
            foreign_f4 = ">f4" if sys.byteorder == "little" else "<f4"
            with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
                out_name = sess.get_outputs()[0].name
                a_foreign = _NP.array([1.0, 2.0, 3.0, 4.0], dtype=foreign_f4)
                b_native = _NP.array([10.0, 20.0, 30.0, 40.0], dtype=_NP.float32)
                out_foreign = _NP.zeros((4,), dtype=foreign_f4)
                with self.assertRaisesRegex(ValueError, "Input `a`.*non-native byte order"):
                    sess.run([a_foreign, b_native])
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(ValueError, "Input `a`.*non-native byte order"):
                        io.bind_cpu_input("a", a_foreign)
                    with self.assertRaisesRegex(
                        ValueError, f"Output `{out_name}`.*non-native byte order"
                    ):
                        io.bind_output(out_name, out_foreign)

    def test_iobinding_strict_zero_copy_and_run_non_contiguous(self) -> None:
        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            out_name = sess.get_outputs()[0].name
            nc_mv = memoryview(array.array("f", [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]))[::2]
            ro_mv = memoryview(bytearray(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))).cast("f")
            ro_mv = ro_mv.toreadonly()
            raw_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            b_arr = array.array("f", [10.0, 20.0, 30.0, 40.0])

            try:
                # One-shot InferenceSession.run still accepts non-contiguous and read-only inputs.
                outs_nc = sess.run([nc_mv, b_arr])
                self.assertEqual(list(outs_nc[0]), [11.0, 22.0, 33.0, 44.0])
                outs_ro = sess.run([ro_mv, b_arr])
                self.assertEqual(list(outs_ro[0]), [11.0, 22.0, 33.0, 44.0])

                # IOBinding.bind_cpu_input rejects non-contiguous and read-only views.
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(ValueError, "Input `a`.*C-contiguous"):
                        io.bind_cpu_input("a", nc_mv)
                    with self.assertRaisesRegex(ValueError, "Input `a`.*writable"):
                        io.bind_cpu_input("a", ro_mv)
                    with self.assertRaisesRegex(ValueError, "Input `a`.*writable"):
                        io.bind_cpu_input("a", raw_bytes)

                    # Writable C-contiguous memoryview binds zero-copy; in-place updates take effect
                    # without rebinding.
                    a_mv = memoryview(bytearray(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))).cast("f")
                    out_mv = memoryview(bytearray(16)).cast("f")
                    try:
                        io.bind_cpu_input("a", a_mv)
                        io.bind_cpu_input("b", b_arr)
                        io.bind_output(out_name, out_mv)
                        sess.run_with_iobinding(io)
                        self.assertEqual(list(out_mv), [11.0, 22.0, 33.0, 44.0])

                        a_mv[1] = 20.0
                        sess.run_with_iobinding(io)
                        self.assertEqual(list(out_mv), [11.0, 40.0, 33.0, 44.0])
                    finally:
                        a_mv.release()
                        out_mv.release()
            finally:
                nc_mv.release()
                ro_mv.release()

            # Mock NumPy strict zero-copy validation (runs even when NumPy is not installed).
            class _MockFlags:
                def __init__(self, *, c_contiguous: bool) -> None:
                    self.c_contiguous = c_contiguous

            class _MockDType:
                name = "float32"
                isnative = True
                itemsize = 4

            class _MockCtypes:
                def __init__(self, data: int) -> None:
                    self.data = data

            class _MockNDArray:
                def __init__(self, buf: bytearray, *, c_contiguous: bool) -> None:
                    self._buf = buf
                    self._c_view = (ctypes.c_char * len(buf)).from_buffer(buf)
                    self.shape = (4,)
                    self.dtype = _MockDType()
                    self.nbytes = len(buf)
                    self.flags = _MockFlags(c_contiguous=c_contiguous)
                    self.ctypes = _MockCtypes(ctypes.addressof(self._c_view))

            class _MockNumPy:
                ndarray = _MockNDArray

                @staticmethod
                def ascontiguousarray(val: Any, dtype: Any = None) -> _MockNDArray:
                    raise AssertionError("IOBinding.bind_cpu_input must not copy via NumPy")

            nc_np = _MockNDArray(bytearray(16), c_contiguous=False)
            c_np = _MockNDArray(
                bytearray(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)), c_contiguous=True
            )
            with mock.patch.object(sess, "_np_mod", _MockNumPy):
                with sess.io_binding() as io:
                    with self.assertRaisesRegex(
                        ValueError, "Input `a`.*C-contiguous.*ascontiguousarray"
                    ):
                        io.bind_cpu_input("a", nc_np)
                    with self.assertRaises(TypeError):
                        io.bind_cpu_input("a", [1.0, 2.0, 3.0, 4.0])
                    out_mv2 = memoryview(bytearray(16)).cast("f")
                    try:
                        io.bind_cpu_input("a", c_np)
                        io.bind_cpu_input("b", b_arr)
                        io.bind_output(out_name, out_mv2)
                        sess.run_with_iobinding(io)
                        self.assertEqual(list(out_mv2), [11.0, 22.0, 33.0, 44.0])

                        c_np._buf[:] = struct.pack("<4f", 5.0, 6.0, 7.0, 8.0)
                        sess.run_with_iobinding(io)
                        self.assertEqual(list(out_mv2), [15.0, 26.0, 37.0, 48.0])
                    finally:
                        out_mv2.release()

            if _NP is not None:
                with sess.io_binding() as io:
                    nc_real = _NP.arange(8, dtype=_NP.float32)[::2]
                    with self.assertRaisesRegex(
                        ValueError, "Input `a`.*C-contiguous.*ascontiguousarray"
                    ):
                        io.bind_cpu_input("a", nc_real)

    def test_index_input_i64_promotion_run_and_iobinding(self) -> None:
        from castforge import _release_keepalive

        # 1. Direct _prepare_input_tensor promotion for 1-D INDEX TensorSpec (memoryview & NumPy).
        class _MockFlags:
            writeable = True
            c_contiguous = True

        class _MockDType:
            name = "int64"
            isnative = True
            itemsize = 8

        class _MockCtypes:
            def __init__(self, data: int) -> None:
                self.data = data

        class _MockI64Array:
            def __init__(self, values: list[int], shape: tuple[int, ...]) -> None:
                self._buf = bytearray(struct.pack(f"={len(values)}q", *values))
                self._c_view = (ctypes.c_char * len(self._buf)).from_buffer(self._buf)
                self.shape = shape
                self.dtype = _MockDType()
                self.nbytes = len(self._buf)
                self.flags = _MockFlags()
                self.ctypes = _MockCtypes(ctypes.addressof(self._c_view))

            def to_list(self) -> list[int]:
                return list(struct.unpack(f"={len(self._buf) // 8}q", self._buf))

        class _MockNumPy:
            ndarray = _MockI64Array

            @staticmethod
            def ascontiguousarray(val: Any, dtype: Any = None) -> _MockI64Array:
                if isinstance(val, _MockI64Array):
                    return val
                vals = list(val)
                return _MockI64Array(vals, (len(vals),))

        idx_1d_spec = TensorSpec("idx", (4,), "index", int(CastForgeDType.INDEX), 4, 32)
        for strict in (False, True):
            ka_mv: list[Any] = []
            arr_q = array.array("q", [10, 20, 30, 40])
            ct_mv = InferenceSession._prepare_input_tensor(
                arr_q, idx_1d_spec, None, ka_mv, strict_zero_copy=strict
            )
            try:
                self.assertEqual(ct_mv.dtype, int(CastForgeDType.INDEX))
                self.assertEqual(ct_mv.byte_len, 32)
                self.assertEqual(ct_mv.rank, 1)
            finally:
                _release_keepalive(ka_mv)

            ka_np: list[Any] = []
            mock_1d = _MockI64Array([10, 20, 30, 40], (4,))
            ct_np = InferenceSession._prepare_input_tensor(
                mock_1d, idx_1d_spec, _MockNumPy, ka_np, strict_zero_copy=strict
            )
            try:
                self.assertEqual(ct_np.dtype, int(CastForgeDType.INDEX))
                self.assertEqual(ct_np.byte_len, 32)
                self.assertEqual(ct_np.rank, 1)
            finally:
                _release_keepalive(ka_np)

        # 2. End-to-end execution through native validate_input_tensor_raw for scalar index MLIR.
        idx_mlir = (
            "module @idx_id {\n"
            "  func.func @id_idx(%x: index) -> index {\n"
            "    func.return %x : index\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(idx_mlir, execution_mode="interpreter") as sess:
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name

            idx_arr = array.array("q", [42])
            idx_mv = memoryview(idx_arr).cast("B").cast("q", shape=())
            out_arr = array.array("q", [0])
            out_mv = memoryview(out_arr).cast("B").cast("q", shape=())
            try:
                outs = sess.run([idx_mv])
                self.assertEqual(outs[0].tolist(), 42)

                with sess.io_binding() as io:
                    io.bind_cpu_input(in_name, idx_mv)
                    io.bind_output(out_name, out_mv)
                    sess.run_with_iobinding(io)
                    self.assertEqual(out_arr[0], 42)

                    idx_arr[0] = 99
                    sess.run_with_iobinding(io)
                    self.assertEqual(out_arr[0], 99)
            finally:
                idx_mv.release()
                out_mv.release()

            # Mock NumPy scalar int64 in run() and IOBinding.bind_cpu_input().
            np_in = _MockI64Array([77], ())
            np_out = _MockI64Array([0], ())
            with mock.patch.object(sess, "_np_mod", _MockNumPy):
                outs_np = sess.run([np_in], output_format="dlpack")
                with outs_np[0] as out_tensor:
                    self.assertEqual(out_tensor.dtype, CastForgeDType.INDEX)
                    self.assertEqual(ctypes.c_int64.from_address(out_tensor._data_ptr).value, 77)
                with sess.io_binding() as io:
                    io.bind_cpu_input(in_name, np_in)
                    io.bind_output(out_name, np_out)
                    sess.run_with_iobinding(io)
                    self.assertEqual(np_out.to_list(), [77])

            # Real NumPy int64 array when NumPy is installed.
            if _NP is not None:
                real_in = _NP.array(123, dtype=_NP.int64)
                real_out = _NP.zeros((), dtype=_NP.int64)
                outs_real = sess.run([real_in])
                self.assertEqual(int(outs_real[0]), 123)
                with sess.io_binding() as io:
                    io.bind_cpu_input(in_name, real_in)
                    io.bind_output(out_name, real_out)
                    sess.run_with_iobinding(io)
                    self.assertEqual(int(real_out), 123)

    def test_session_no_cache_config_validation_and_forwarding(self) -> None:
        cfg_true = InferenceSession._build_session_config(
            execution_mode="compiled",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir=None,
            no_cache=True,
        )
        self.assertEqual(cfg_true, {"execution_mode": "compiled", "no_cache": True})

        cfg_false = InferenceSession._build_session_config(
            execution_mode="compiled",
            config=None,
            arch=None,
            intra_op_num_threads=None,
            cache_dir="/tmp/cf_cache",
            no_cache=False,
        )
        self.assertEqual(
            cfg_false,
            {
                "execution_mode": "compiled",
                "cache_dir": "/tmp/cf_cache",
                "no_cache": False,
            },
        )

        # Non-boolean `no_cache` values fail fast.
        for bad_no_cache in (0, 1, "true", ["true"]):
            with self.assertRaises(CastForgeError) as nc_ctx:
                InferenceSession._build_session_config(
                    execution_mode="compiled",
                    config=None,
                    arch=None,
                    intra_op_num_threads=None,
                    cache_dir=None,
                    no_cache=bad_no_cache,  # type: ignore[arg-type]
                )
            self.assertIn("no_cache", str(nc_ctx.exception))

        # Combining `no_cache=True` with a non-empty `cache_dir` fails fast.
        with self.assertRaises(CastForgeError) as conflict_ctx:
            InferenceSession._build_session_config(
                execution_mode="compiled",
                config=None,
                arch=None,
                intra_op_num_threads=None,
                cache_dir="/tmp/cf_cache",
                no_cache=True,
            )
        self.assertIn("no_cache", str(conflict_ctx.exception))
        self.assertIn("cache_dir", str(conflict_ctx.exception))

        # Verify forwarding through create_session, __init__, from_file, and from_bytes.
        captured_cfgs: list[dict[str, Any]] = []

        def _capture(self_sess: InferenceSession, *args: Any, **kwargs: Any) -> None:
            _ = (self_sess, args)
            captured_cfgs.append(dict(kwargs["cfg_dict"]))

        with (
            mock.patch.object(InferenceSession, "_init_from_mlir_text", _capture),
            mock.patch.object(InferenceSession, "_init_from_file", _capture),
            mock.patch.object(InferenceSession, "_init_from_bytes", _capture),
        ):
            self.cf.create_session(TENSOR_4D_MLIR, execution_mode="compiled", no_cache=True)
            InferenceSession(
                TENSOR_4D_MLIR, execution_mode="compiled", no_cache=True, client=self.cf
            )
            InferenceSession.from_file(
                "model.mlir", execution_mode="compiled", no_cache=True, client=self.cf
            )
            InferenceSession.from_bytes(
                TENSOR_4D_MLIR.encode("utf-8"),
                execution_mode="compiled",
                no_cache=True,
                client=self.cf,
            )

        self.assertEqual(len(captured_cfgs), 4)
        for cfg in captured_cfgs:
            self.assertIs(cfg.get("no_cache"), True)

    def test_session_compiled_no_cache_skips_disk_cache_static_and_dynamic(self) -> None:
        a_vals = [float(i) for i in range(1, 9)]
        b_vals = [float(i * 10) for i in range(1, 9)]
        ref = self.cf.run(TENSOR_4D_MLIR, inputs=[a_vals, b_vals])["outputs"][0]

        a_mv = memoryview(array.array("f", a_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))
        b_mv = memoryview(array.array("f", b_vals)).cast("B").cast("f", shape=(1, 2, 2, 2))

        dyn_mlir = (
            "module {\n"
            "  func.func @add_dyn(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {\n"
            "    %c = stablehlo.add %a, %b : tensor<?xf32>\n"
            "    func.return %c : tensor<?xf32>\n"
            "  }\n"
            "}\n"
        )
        dyn_a = memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0]))
        dyn_b = memoryview(array.array("f", [10.0, 20.0, 30.0, 40.0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            env_cache = Path(tmpdir) / "env_cache"
            prev_cache = os.environ.get("CASTFORGE_CACHE_DIR")
            os.environ["CASTFORGE_CACHE_DIR"] = str(env_cache)
            try:
                with self.cf.create_session(
                    TENSOR_4D_MLIR, execution_mode="compiled", no_cache=True
                ) as static_sess:
                    outs = static_sess.run([a_mv, b_mv])
                    flat = [float(v) for v in memoryview(outs[0]).cast("B").cast("f")]
                    for got, exp in zip(flat, ref, strict=True):
                        self.assertAlmostEqual(got, exp, places=5)

                with self.cf.create_session(
                    dyn_mlir, execution_mode="compiled", no_cache=True
                ) as dyn_sess:
                    dyn_outs = dyn_sess.run([dyn_a, dyn_b])
                    dyn_flat = [float(v) for v in memoryview(dyn_outs[0]).cast("B").cast("f")]
                    self.assertEqual(dyn_flat, [11.0, 22.0, 33.0, 44.0])

                self.assertFalse(env_cache.exists())
            finally:
                if prev_cache is None:
                    os.environ.pop("CASTFORGE_CACHE_DIR", None)
                else:
                    os.environ["CASTFORGE_CACHE_DIR"] = prev_cache

    def test_session_profiling_and_chrome_trace_export(self) -> None:
        a = array.array("f", [1.0, 2.0, 3.0, 4.0])
        b = array.array("f", [10.0, 20.0, 30.0, 40.0])

        with tempfile.TemporaryDirectory() as tmpdir:
            interp_prefix = Path(tmpdir) / "py_interp_profile"
            with self.cf.create_session(
                ADD_MLIR,
                execution_mode="interpreter",
                enable_profiling=True,
                profile_file_prefix=interp_prefix,
            ) as sess:
                outs = sess.run([a, b])
                self.assertEqual([float(v) for v in outs[0]], [11.0, 22.0, 33.0, 44.0])
                trace_path = sess.end_profiling()
                self.assertIsInstance(trace_path, str)
                self.assertTrue(trace_path.startswith(str(interp_prefix)))
                self.assertTrue(trace_path.endswith(".json"))

                trace_doc = json.loads(Path(trace_path).read_text(encoding="utf-8"))
                self.assertEqual(trace_doc.get("displayTimeUnit"), "ns")
                events = trace_doc.get("traceEvents")
                self.assertIsInstance(events, list)
                self.assertGreaterEqual(len(events), 1)
                self.assertIn("stablehlo.add", [ev["name"] for ev in events])

                # Calling end_profiling a second time must fail cleanly.
                with self.assertRaisesRegex(CastForgeError, "already ended"):
                    sess.end_profiling()

                # Session remains usable after profiling ends.
                outs_after = sess.run([a, b])
                self.assertEqual([float(v) for v in outs_after[0]], [11.0, 22.0, 33.0, 44.0])

            # Compiled session profiling: default (omitted profile_ops -> per-op spans) and
            # explicit TargetConfig(profile_ops=False / True).
            default_prefix = Path(tmpdir) / "py_compiled_default"
            with self.cf.create_session(
                ADD_MLIR,
                execution_mode="compiled",
                no_cache=True,
                enable_profiling=True,
                profile_file_prefix=default_prefix,
            ) as default_sess:
                outs = default_sess.run([a, b])
                self.assertEqual([float(v) for v in outs[0]], [11.0, 22.0, 33.0, 44.0])
                default_trace = default_sess.end_profiling()
                doc = json.loads(Path(default_trace).read_text(encoding="utf-8"))
                names = [ev["name"] for ev in doc["traceEvents"]]
                self.assertIn("add", names)
                self.assertIn("stablehlo.add", names)

            for profile_ops in (False, True):
                comp_prefix = Path(tmpdir) / f"py_compiled_{int(profile_ops)}"
                cfg = TargetConfig(profile_ops=profile_ops)
                self.assertEqual(cfg.to_dict(), {"profile_ops": profile_ops})
                with self.cf.create_session(
                    ADD_MLIR,
                    execution_mode="compiled",
                    no_cache=True,
                    config=cfg,
                    enable_profiling=True,
                    profile_file_prefix=comp_prefix,
                ) as comp_sess:
                    outs = comp_sess.run([a, b])
                    self.assertEqual([float(v) for v in outs[0]], [11.0, 22.0, 33.0, 44.0])
                    comp_trace = comp_sess.end_profiling()
                    doc = json.loads(Path(comp_trace).read_text(encoding="utf-8"))
                    names = [ev["name"] for ev in doc["traceEvents"]]
                    self.assertIn("add", names)
                    if profile_ops:
                        self.assertIn("stablehlo.add", names)
                    else:
                        self.assertNotIn("stablehlo.add", names)

        # Unprofiled session must reject end_profiling().
        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as unprof:
            with self.assertRaisesRegex(CastForgeError, "not enabled"):
                unprof.end_profiling()

        # Invalid profiling config arguments raise CastForgeError.
        with self.assertRaisesRegex(CastForgeError, "enable_profiling"):
            self.cf.create_session(ADD_MLIR, enable_profiling="yes")  # type: ignore[arg-type]
        with self.assertRaisesRegex(CastForgeError, "profile_file_prefix"):
            self.cf.create_session(ADD_MLIR, enable_profiling=True, profile_file_prefix="   ")

    def test_session_metadata_symbolic_dims_and_tensor_spec(self) -> None:
        # 1. Mixed static, unnamed dynamic, and named symbolic dimensions.
        mixed_mlir = (
            "module @py_mixed_dims {\n"
            "  func.func @forward(%a: tensor<batchx?x4xf32>, %b: tensor<batchx?x4xf32>) "
            "-> tensor<batchx?x4xf32> {\n"
            "    %c = stablehlo.add %a, %b : tensor<batchx?x4xf32>\n"
            "    func.return %c : tensor<batchx?x4xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(
            mixed_mlir, execution_mode="interpreter", client=self.cf
        ) as mixed_sess:
            for spec in (*mixed_sess.get_inputs(), *mixed_sess.get_outputs()):
                self.assertEqual(spec.shape, (-1, -1, 4))
                self.assertEqual(spec.symbolic_shape, ("batch", None, 4))
                self.assertEqual(spec.dim_params, ("batch", None, None))

        # 2. Static dimensions.
        static_mlir = (
            "module @py_static_dims {\n"
            "  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {\n"
            "    %y = stablehlo.add %x, %x : tensor<2x3xf32>\n"
            "    func.return %y : tensor<2x3xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(
            static_mlir, execution_mode="interpreter", client=self.cf
        ) as static_sess:
            in_spec = static_sess.get_inputs()[0]
            self.assertEqual(in_spec.shape, (2, 3))
            self.assertEqual(in_spec.symbolic_shape, (2, 3))
            self.assertEqual(in_spec.dim_params, (None, None))

        # 3. Rank-0 scalar tensor.
        scalar_mlir = (
            "module @py_scalar_dims {\n"
            "  func.func @forward(%x: tensor<f32>) -> tensor<f32> {\n"
            "    %y = stablehlo.add %x, %x : tensor<f32>\n"
            "    func.return %y : tensor<f32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(
            scalar_mlir, execution_mode="interpreter", client=self.cf
        ) as scalar_sess:
            in_spec = scalar_sess.get_inputs()[0]
            out_spec = scalar_sess.get_outputs()[0]
            self.assertEqual(in_spec.shape, ())
            self.assertEqual(in_spec.symbolic_shape, ())
            self.assertEqual(in_spec.dim_params, ())
            self.assertEqual(out_spec.shape, ())
            self.assertEqual(out_spec.symbolic_shape, ())
            self.assertEqual(out_spec.dim_params, ())

        # 4. free_dim_overrides full and partial specialization.
        sym_mlir = (
            "module @py_sym_override_meta {\n"
            "  func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) "
            "-> tensor<batchxseqx4xf32> {\n"
            "    %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n"
            "    func.return %c : tensor<batchxseqx4xf32>\n"
            "  }\n"
            "}\n"
        )
        with InferenceSession(
            sym_mlir,
            execution_mode="compiled",
            free_dim_overrides={"batch": 2, "seq": 3},
            client=self.cf,
        ) as full_sess:
            for spec in (*full_sess.get_inputs(), *full_sess.get_outputs()):
                self.assertEqual(spec.shape, (2, 3, 4))
                self.assertEqual(spec.symbolic_shape, (2, 3, 4))
                self.assertEqual(spec.dim_params, (None, None, None))

        with InferenceSession(
            sym_mlir,
            execution_mode="interpreter",
            free_dim_overrides={"batch": 2},
            client=self.cf,
        ) as partial_sess:
            for spec in (*partial_sess.get_inputs(), *partial_sess.get_outputs()):
                self.assertEqual(spec.shape, (2, -1, 4))
                self.assertEqual(spec.symbolic_shape, (2, "seq", 4))
                self.assertEqual(spec.dim_params, (None, "seq", None))

        # 5. Positional TensorSpec constructor backwards compatibility and _parse_spec fallback.
        legacy_pos = TensorSpec("%x", (2, 3), "f32", int(CastForgeDType.F32), 6, 24)
        self.assertEqual(legacy_pos.symbolic_shape, ())
        self.assertEqual(legacy_pos.dim_params, ())

        fallback_spec = InferenceSession._parse_spec(
            {
                "name": "%x",
                "shape": [-1, 4, -1],
                "dtype": "f32",
                "dtype_code": int(CastForgeDType.F32),
                "num_elements": 0,
                "byte_len": 0,
            }
        )
        self.assertEqual(fallback_spec.shape, (-1, 4, -1))
        self.assertEqual(fallback_spec.symbolic_shape, (None, 4, None))
        self.assertEqual(fallback_spec.dim_params, (None, None, None))

        scalar_fallback = InferenceSession._parse_spec(
            {
                "name": "%s",
                "shape": [],
                "dtype": "f32",
                "dtype_code": int(CastForgeDType.F32),
                "num_elements": 1,
                "byte_len": 4,
            }
        )
        self.assertEqual(scalar_fallback.symbolic_shape, ())
        self.assertEqual(scalar_fallback.dim_params, ())

    def test_get_available_providers_mock_old_lib_and_live(self) -> None:
        import castforge

        self.assertIn("SessionOptions", castforge.__all__)
        self.assertIn("get_available_providers", castforge.__all__)

        kept_buffers: list[ctypes.Array[ctypes.c_char]] = []
        freed_ptrs: list[int] = []

        def _alloc_c_str(text: str) -> int:
            buf = ctypes.create_string_buffer(text.encode("utf-8"))
            kept_buffers.append(buf)
            return ctypes.addressof(buf)

        class _MockProvidersLib:
            def __init__(self, rc: int, out_json: str | None, err_msg: str | None) -> None:
                self._rc = rc
                self._out_json = out_json
                self._err_msg = err_msg

            def castforge_free_string(self, ptr: ctypes.c_void_p) -> None:
                if ptr.value:
                    freed_ptrs.append(int(ptr.value))

            def castforge_available_providers(
                self,
                out_prov_ptr: Any,
                out_err_ptr: Any,
            ) -> int:
                if self._out_json is not None:
                    out_prov_ptr._obj.value = _alloc_c_str(self._out_json)
                if self._err_msg is not None:
                    out_err_ptr._obj.value = _alloc_c_str(self._err_msg)
                return self._rc

        client = CastForge.__new__(CastForge)
        mock_ok: Any = _MockProvidersLib(0, json.dumps(["compiled", "interpreter"]), None)
        client._lib = mock_ok
        client._lib_path = "mock-libcastforge.so"
        self.assertEqual(client.get_available_providers(), ["compiled", "interpreter"])
        self.assertEqual(len(freed_ptrs), 1)

        with mock.patch("castforge.CastForge", return_value=client) as cf_cls:
            top_result = get_available_providers(lib_path="/tmp/fake-libcastforge.so")
        cf_cls.assert_called_once_with(lib_path="/tmp/fake-libcastforge.so")
        self.assertEqual(top_result, ["compiled", "interpreter"])
        self.assertEqual(len(freed_ptrs), 2)

        mock_err: Any = _MockProvidersLib(1, None, "provider probe failed")
        client._lib = mock_err
        with self.assertRaises(CastForgeError) as err_ctx:
            client.get_available_providers()
        self.assertIn("provider probe failed", str(err_ctx.exception))
        self.assertEqual(len(freed_ptrs), 3)

        mock_bad: Any = _MockProvidersLib(0, json.dumps({"providers": ["interpreter"]}), None)
        client._lib = mock_bad
        with self.assertRaises(CastForgeError):
            client.get_available_providers()
        self.assertEqual(len(freed_ptrs), 4)

        # Older libcastforge without castforge_available_providers still binds cleanly.
        class _FakeFn:
            argtypes: list[Any]
            restype: Any

        class _OldLib:
            def __init__(self) -> None:
                for sym in (
                    "castforge_abi_version",
                    "castforge_version",
                    "castforge_free_string",
                    "castforge_optimize_mlir",
                    "castforge_compile_mlir",
                    "castforge_compile_mlir_with_config",
                    "castforge_import_model",
                    "castforge_export_model",
                    "castforge_inspect_mlir",
                    "castforge_run_mlir",
                    "castforge_session_create",
                    "castforge_session_destroy",
                    "castforge_session_metadata",
                    "castforge_session_run",
                    "castforge_free_tensors",
                ):
                    setattr(self, sym, _FakeFn())

        old_client = CastForge.__new__(CastForge)
        old_client._lib = _OldLib()  # type: ignore[assignment]
        old_client._lib_path = "old-libcastforge.so"
        old_client._bind_symbols()
        with self.assertRaises(CastForgeError) as missing_ctx:
            old_client.get_available_providers()
        self.assertIn("castforge_available_providers", str(missing_ctx.exception))

        # Live library call never fails on CPU-only or GPU builds and includes interpreter.
        live = self.cf.get_available_providers()
        self.assertIsInstance(live, list)
        self.assertIn("interpreter", live)

    def test_session_options_to_dict_reuse_and_overrides(self) -> None:
        self.assertEqual(SessionOptions().to_dict(), {})

        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_path = Path(tmp_dir) / "cache"
            opts = SessionOptions(
                providers=["wgpu", "interpreter"],
                config=TargetConfig(simd_width=8),
                intra_op_num_threads=2,
                cache_dir=cache_path,
                enable_profiling=True,
                profile_file_prefix=Path(tmp_dir) / "prof",
                allow_lossy_narrowing=True,
                shape_cache_size=8,
            )
            serialized = opts.to_dict()
            self.assertEqual(serialized["providers"], ["wgpu", "interpreter"])
            self.assertEqual(serialized["simd_width"], 8)
            self.assertEqual(serialized["intra_op_num_threads"], 2)
            self.assertEqual(serialized["cache_dir"], str(cache_path))
            self.assertTrue(serialized["enable_profiling"])
            self.assertEqual(serialized["profile_file_prefix"], str(Path(tmp_dir) / "prof"))
            self.assertTrue(serialized["allow_lossy_narrowing"])
            self.assertEqual(serialized["shape_cache_size"], 8)
            self.assertNotIn("execution_mode", serialized)

            # Explicit kwargs override fields on SessionOptions.
            merged = InferenceSession._build_session_config(
                sess_options=opts,
                intra_op_num_threads=4,
                enable_profiling=False,
                providers=["compiled", "interpreter"],
            )
            self.assertEqual(merged["intra_op_num_threads"], 4)
            self.assertNotIn("enable_profiling", merged)
            self.assertEqual(merged["providers"], ["compiled", "interpreter"])
            self.assertEqual(merged["simd_width"], 8)

            # Invalid sess_options type raises CastForgeError.
            with self.assertRaises(CastForgeError):
                InferenceSession._build_session_config(
                    sess_options={"intra_op_num_threads": 2},  # type: ignore[arg-type]
                )

            # Reuse one SessionOptions across InferenceSession, from_file, from_bytes, and
            # CastForge.create_session.
            mlir = (
                "module {\n"
                "  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n"
                "    %c = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>\n"
                "    %r = stablehlo.add %arg0, %c : tensor<2xf32>\n"
                "    return %r : tensor<2xf32>\n"
                "  }\n"
                "}\n"
            )
            mlir_file = Path(tmp_dir) / "add.mlir"
            mlir_file.write_text(mlir, encoding="utf-8")

            reuse_opts = SessionOptions(
                providers=["interpreter"],
                enable_profiling=True,
                profile_file_prefix=Path(tmp_dir) / "reuse_prof",
            )
            sessions = [
                InferenceSession(mlir, sess_options=reuse_opts, client=self.cf),
                InferenceSession.from_file(mlir_file, sess_options=reuse_opts, client=self.cf),
                InferenceSession.from_bytes(
                    mlir.encode("utf-8"),
                    format="mlir",
                    sess_options=reuse_opts,
                    client=self.cf,
                ),
                self.cf.create_session(mlir, sess_options=reuse_opts),
            ]
            for sess in sessions:
                try:
                    self.assertEqual(sess.get_providers(), ["interpreter"])
                    out = sess.run([array.array("f", [10.0, 20.0])])
                    self.assertEqual(len(out), 1)
                    vals = list(struct.unpack("<2f", out[0].tobytes()))
                    self.assertEqual(vals, [11.0, 22.0])
                    prof_path = sess.end_profiling()
                    self.assertTrue(Path(prof_path).exists())
                finally:
                    sess.close()

    def test_providers_fallback_validation_and_inspection(self) -> None:
        mlir = (
            "module {\n"
            "  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n"
            "    %c = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>\n"
            "    %r = stablehlo.add %arg0, %c : tensor<2xf32>\n"
            "    return %r : tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        available = self.cf.get_available_providers()
        if "wgpu" not in available:
            with InferenceSession(
                mlir,
                providers=["wgpu", "interpreter"],
                client=self.cf,
            ) as sess:
                self.assertEqual(sess.execution_mode, "interpreter")
                self.assertEqual(sess.get_providers(), ["interpreter"])
                self.assertEqual(sess.get_provider_options(), {"interpreter": {}})
                out = sess.run([array.array("f", [1.0, 2.0])])
                self.assertEqual(list(struct.unpack("<2f", out[0].tobytes())), [4.0, 6.0])

        # Tuple and mapping provider-with-options formats.
        with InferenceSession(
            mlir,
            providers=[("interpreter", {"allow_lossy_narrowing": True})],
            client=self.cf,
        ) as sess:
            self.assertEqual(sess.get_providers(), ["interpreter"])
            opts_copy = sess.get_provider_options()
            self.assertEqual(opts_copy, {"interpreter": {"allow_lossy_narrowing": True}})
            opts_copy["interpreter"]["mutated"] = 1
            self.assertNotIn("mutated", sess.get_provider_options()["interpreter"])

        with InferenceSession(
            mlir,
            providers=[{"name": "interpreter", "options": {"allow_lossy_narrowing": True}}],
            client=self.cf,
        ) as sess:
            self.assertEqual(
                sess.get_provider_options(),
                {"interpreter": {"allow_lossy_narrowing": True}},
            )

        # Validation errors: empty list, bare string, invalid name, conflict with execution_mode.
        for bad_providers in ([], "interpreter", ["cuda"], [("interpreter",)], [{"bad": 1}]):
            with self.assertRaises(CastForgeError) as ctx:
                InferenceSession._build_session_config(
                    providers=bad_providers,  # type: ignore[arg-type]
                )
            msg = str(ctx.exception)
            if bad_providers in ([], ["cuda"]):
                self.assertIn("interpreter", msg)
                self.assertIn("compiled", msg)
                self.assertIn("wgpu", msg)

        with self.assertRaises(CastForgeError) as conflict_ctx:
            InferenceSession._build_session_config(
                execution_mode="compiled",
                providers=["wgpu", "interpreter"],
            )
        self.assertIn("execution_mode", str(conflict_ctx.exception))
        self.assertIn("providers", str(conflict_ctx.exception))

        with self.assertRaises(CastForgeError):
            SessionOptions(
                execution_mode="wgpu",
                providers=["wgpu", "interpreter"],
            ).to_dict()

    def test_from_lib_with_session_options_and_providers(self) -> None:
        # Reject providers that exclude `compiled`.
        with self.assertRaises(CastForgeError) as ctx:
            InferenceSession.from_lib(
                "/tmp/nonexistent.so",
                providers=["wgpu", "interpreter"],
                client=self.cf,
            )
        self.assertIn("compiled", str(ctx.exception))

        # Reject invalid sess_options type.
        with self.assertRaises(CastForgeError):
            InferenceSession.from_lib(
                "/tmp/nonexistent.so",
                sess_options="bad",  # type: ignore[arg-type]
                client=self.cf,
            )

        # Verify sess_options + providers forwarding to from_lib_with_config.
        captured_cfg: list[dict[str, Any]] = []

        class _MockFromLib:
            def castforge_free_string(self, _ptr: ctypes.c_void_p) -> None:
                pass

            def castforge_session_destroy(self, _handle: ctypes.c_void_p) -> None:
                pass

            def castforge_session_create_from_lib_with_config(
                self,
                _art: bytes,
                _meta: bytes | None,
                cfg: bytes,
                out_sess: Any,
                _out_err: Any,
            ) -> int:
                captured_cfg.append(json.loads(cfg.decode("utf-8")))
                out_sess._obj.value = 12345
                return 0

            def castforge_session_metadata(
                self,
                _handle: ctypes.c_void_p,
                out_meta: Any,
                _out_err: Any,
            ) -> int:
                payload = json.dumps(
                    {
                        "function": "main",
                        "execution_mode": "compiled",
                        "providers": ["compiled"],
                        "provider_options": {"compiled": {}},
                        "openmp_enabled": True,
                        "intra_op_num_threads": 2,
                        "inputs": [],
                        "outputs": [],
                    }
                ).encode("utf-8")
                self._meta_buf = ctypes.create_string_buffer(payload)
                out_meta._obj.value = ctypes.addressof(self._meta_buf)
                return 0

        mock_client = CastForge.__new__(CastForge)
        mock_client._lib = _MockFromLib()  # type: ignore[assignment]
        mock_client._lib_path = "mock-libcastforge.so"

        opts = SessionOptions(
            providers=["wgpu", ("compiled", {"intra_op_num_threads": 2}), "interpreter"],
            enable_profiling=True,
            profile_file_prefix="/tmp/lib_prof",
        )
        sess = InferenceSession.from_lib(
            "/tmp/fake.so",
            sess_options=opts,
            client=mock_client,
        )
        try:
            self.assertEqual(sess.get_providers(), ["compiled"])
            self.assertEqual(
                captured_cfg,
                [
                    {
                        "intra_op_num_threads": 2,
                        "enable_profiling": True,
                        "profile_file_prefix": "/tmp/lib_prof",
                    }
                ],
            )
        finally:
            sess.close()

    def test_typed_status_codes_and_ffi_exception_subclasses(self) -> None:
        # 1. All subclasses inherit from CastForgeError & RuntimeError and are exported in __all__.
        subclasses = [
            CastForgeInvalidArgumentError,
            CastForgeNotFoundError,
            CastForgeInvalidModelError,
            CastForgeUnsupportedError,
            CastForgeIOError,
            CastForgeCompileError,
            CastForgeRuntimeError,
            CastForgeDeviceError,
            CastForgeInvalidStateError,
            CastForgePanicError,
        ]
        self.assertIn("CastForgeStatus", castforge.__all__)
        for cls in subclasses:
            self.assertTrue(issubclass(cls, CastForgeError))
            self.assertTrue(issubclass(cls, RuntimeError))
            self.assertIn(cls.__name__, castforge.__all__)

        # 2. status_name() matches canonical C enum names for all valid and unknown codes.
        expected_names = {
            CastForgeStatus.OK: "CASTFORGE_OK",
            CastForgeStatus.ERR: "CASTFORGE_ERR",
            CastForgeStatus.ERR_PANIC: "CASTFORGE_ERR_PANIC",
            CastForgeStatus.ERR_INVALID_ARGUMENT: "CASTFORGE_ERR_INVALID_ARGUMENT",
            CastForgeStatus.ERR_NOT_FOUND: "CASTFORGE_ERR_NOT_FOUND",
            CastForgeStatus.ERR_INVALID_MODEL: "CASTFORGE_ERR_INVALID_MODEL",
            CastForgeStatus.ERR_UNSUPPORTED: "CASTFORGE_ERR_UNSUPPORTED",
            CastForgeStatus.ERR_IO: "CASTFORGE_ERR_IO",
            CastForgeStatus.ERR_COMPILE: "CASTFORGE_ERR_COMPILE",
            CastForgeStatus.ERR_RUNTIME: "CASTFORGE_ERR_RUNTIME",
            CastForgeStatus.ERR_DEVICE: "CASTFORGE_ERR_DEVICE",
            CastForgeStatus.ERR_INVALID_STATE: "CASTFORGE_ERR_INVALID_STATE",
        }
        for status, expected in expected_names.items():
            self.assertEqual(self.cf.status_name(status), expected)
            self.assertEqual(self.cf.status_name(int(status)), expected)
        self.assertEqual(self.cf.status_name(999), "CASTFORGE_ERR_UNKNOWN")

        # 3. FFI parse error -> CastForgeInvalidModelError + last_error_code.
        with self.assertRaises(CastForgeInvalidModelError) as ctx_model:
            self.cf.optimize("not valid mlir {{{", "")
        self.assertIsInstance(ctx_model.exception, CastForgeError)
        self.assertEqual(ctx_model.exception.code, CastForgeStatus.ERR_INVALID_MODEL)
        self.assertEqual(ctx_model.exception.code_name, "CASTFORGE_ERR_INVALID_MODEL")
        self.assertEqual(self.cf.last_error_code(), CastForgeStatus.ERR_INVALID_MODEL)

        # 4. FFI missing file -> CastForgeNotFoundError.
        with self.assertRaises(CastForgeNotFoundError) as ctx_nf:
            self.cf.import_model("/tmp/castforge_missing_model_987654321.onnx")
        self.assertEqual(ctx_nf.exception.code, CastForgeStatus.ERR_NOT_FOUND)
        self.assertEqual(ctx_nf.exception.code_name, "CASTFORGE_ERR_NOT_FOUND")
        self.assertEqual(self.cf.last_error_code(), CastForgeStatus.ERR_NOT_FOUND)

        # 5. FFI unsupported format -> CastForgeUnsupportedError.
        with self.assertRaises(CastForgeUnsupportedError) as ctx_unsup:
            self.cf.import_model("/tmp/any.onnx", format="unknown_fmt")
        self.assertEqual(ctx_unsup.exception.code, CastForgeStatus.ERR_UNSUPPORTED)
        self.assertEqual(ctx_unsup.exception.code_name, "CASTFORGE_ERR_UNSUPPORTED")
        self.assertEqual(self.cf.last_error_code(), CastForgeStatus.ERR_UNSUPPORTED)

        # 6. FFI invalid pipeline pass -> CastForgeInvalidArgumentError.
        valid_mlir = (
            "module @ok {\n"
            "  func.func @id(%x: tensor<2xf32>) -> tensor<2xf32> {\n"
            "    return %x : tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        with self.assertRaises(CastForgeInvalidArgumentError) as ctx_arg:
            self.cf.optimize(valid_mlir, "definitely-not-a-pass")
        self.assertEqual(ctx_arg.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)
        self.assertEqual(ctx_arg.exception.code_name, "CASTFORGE_ERR_INVALID_ARGUMENT")
        self.assertEqual(self.cf.last_error_code(), CastForgeStatus.ERR_INVALID_ARGUMENT)

        # 7. Subsequent successful FFI call resets thread-local last_error_code to OK.
        opt_mlir, _ = self.cf.optimize(valid_mlir, "")
        self.assertIn("func.func @id", opt_mlir)
        self.assertEqual(self.cf.last_error_code(), CastForgeStatus.OK)

        # 8. FFI invalid state (end_profiling when profiling is disabled).
        with self.cf.create_session(valid_mlir, execution_mode="interpreter") as sess:
            with self.assertRaises(CastForgeInvalidStateError) as ctx_state:
                sess.end_profiling()
            self.assertEqual(ctx_state.exception.code, CastForgeStatus.ERR_INVALID_STATE)
            self.assertEqual(ctx_state.exception.code_name, "CASTFORGE_ERR_INVALID_STATE")
            self.assertEqual(self.cf.last_error_code(), CastForgeStatus.ERR_INVALID_STATE)

    def test_python_validation_lifecycle_and_legacy_lib_fallbacks(self) -> None:
        # 1. Missing native library -> CastForgeNotFoundError.
        with self.assertRaises(CastForgeNotFoundError) as ctx_lib:
            CastForge(lib_path="/tmp/nonexistent_libcastforge_987654321.so")
        self.assertEqual(ctx_lib.exception.code, CastForgeStatus.ERR_NOT_FOUND)
        self.assertEqual(ctx_lib.exception.code_name, "CASTFORGE_ERR_NOT_FOUND")

        # 2. Missing model path in InferenceSession -> CastForgeNotFoundError.
        with self.assertRaises(CastForgeNotFoundError) as ctx_path:
            self.cf.create_session("/tmp/nonexistent_model_987654321.onnx")
        self.assertEqual(ctx_path.exception.code, CastForgeStatus.ERR_NOT_FOUND)

        # 3. Invalid config arguments -> CastForgeInvalidArgumentError.
        valid_mlir = (
            "module @ok {\n"
            "  func.func @id(%x: tensor<2xf32>) -> tensor<2xf32> {\n"
            "    return %x : tensor<2xf32>\n"
            "  }\n"
            "}\n"
        )
        with self.assertRaises(CastForgeInvalidArgumentError):
            self.cf.create_session(valid_mlir, no_cache=True, cache_dir="/tmp/cf_cache")
        with self.assertRaises(CastForgeInvalidArgumentError):
            self.cf.create_session(valid_mlir, shape_cache_size=0)

        # 4. Closed session, closed IOBinding, unbound IOBinding, and closed tensor -> InvalidState.
        sess = self.cf.create_session(valid_mlir, execution_mode="interpreter")
        io = sess.io_binding()
        with self.assertRaises(CastForgeInvalidStateError):
            sess.run_with_iobinding(io)
        with self.assertRaises(CastForgeInvalidStateError):
            io.get_outputs()
        io.close()
        with self.assertRaises(CastForgeInvalidStateError):
            io.bind_input("x", array.array("f", [1.0, 2.0]))
        with self.assertRaises(CastForgeInvalidStateError):
            io.get_outputs()

        tensors = sess.run([array.array("f", [1.0, 2.0])], return_tensors=True)
        tensor = tensors[0]
        self.assertIsInstance(tensor, CastForgeTensor)
        tensor.close()
        with self.assertRaises(CastForgeInvalidStateError):
            tensor.__dlpack__()

        sess.close()
        with self.assertRaises(CastForgeInvalidStateError):
            sess.run([array.array("f", [1.0, 2.0])])
        with self.assertRaises(CastForgeInvalidStateError):
            sess.end_profiling()
        with self.assertRaises(CastForgeInvalidStateError):
            sess.io_binding()

        # 5. Legacy library fallback when castforge_last_error_code / status_name are absent.
        class _LegacyLib:
            pass

        with mock.patch.object(self.cf, "_lib", _LegacyLib()):
            self.assertEqual(self.cf.last_error_code(), CastForgeStatus.OK)
            self.assertEqual(
                self.cf.status_name(CastForgeStatus.ERR_NOT_FOUND),
                "CASTFORGE_ERR_NOT_FOUND",
            )
            self.assertEqual(self.cf.status_name(999), "CASTFORGE_ERR_UNKNOWN")

        # 6. Unknown/generic status code maps to base CastForgeError with raw code preserved.
        generic_err = _make_error(int(CastForgeStatus.ERR), "generic error")
        self.assertIs(type(generic_err), CastForgeError)
        self.assertEqual(generic_err.code, CastForgeStatus.ERR)
        self.assertEqual(generic_err.code_name, "CASTFORGE_ERR")

        unknown_err = _make_error(99, "future status")
        self.assertIs(type(unknown_err), CastForgeError)
        self.assertEqual(unknown_err.code, 99)
        self.assertEqual(unknown_err.code_name, "CASTFORGE_ERR_UNKNOWN")

    def test_iobinding_bind_cpu_input_validates_dtype_rank_shape_and_byte_len(self) -> None:
        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            with sess.io_binding() as io:
                # 1. Wrong dtype (int32 instead of float32) rejected at bind time.
                bad_dtype = array.array("i", [1, 2, 3, 4])
                for bind_fn in (io.bind_cpu_input, io.bind_input):
                    with self.assertRaises(CastForgeInvalidArgumentError) as ctx_dt:
                        bind_fn("a", bad_dtype)
                    self.assertIsInstance(ctx_dt.exception, ValueError)
                    self.assertIn("dtype mismatch", str(ctx_dt.exception))

                # 2. Wrong rank (2D instead of 1D) rejected at bind time.
                bad_rank = (
                    memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0]))
                    .cast("B")
                    .cast("f", shape=(2, 2))
                )
                try:
                    with self.assertRaises(CastForgeInvalidArgumentError) as ctx_rk:
                        io.bind_cpu_input("a", bad_rank)
                    self.assertIsInstance(ctx_rk.exception, ValueError)
                    self.assertIn("rank mismatch", str(ctx_rk.exception))
                finally:
                    bad_rank.release()

                # 3. Wrong static shape (len 2 instead of 4) rejected at bind time.
                bad_shape = array.array("f", [1.0, 2.0])
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_sh:
                    io.bind_cpu_input("a", bad_shape)
                self.assertIsInstance(ctx_sh.exception, ValueError)
                self.assertIn("shape mismatch", str(ctx_sh.exception))

                # 4. Wrong static byte length for raw bytearray rejected at bind time.
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_bl:
                    io.bind_cpu_input("a", bytearray(8))
                self.assertIsInstance(ctx_bl.exception, ValueError)
                self.assertIn("byte length mismatch", str(ctx_bl.exception))

                # 5. DLPack input mismatch rejected at bind time and deleter runs (no leaks).
                dl_bad_dtype = _MockDLPackTensor(
                    array.array("i", [1, 2, 3, 4]).tobytes(),
                    (4,),
                    (_DL_DTYPE_INT, 32, 1),
                )
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_dl_dt:
                    io.bind_cpu_input("a", dl_bad_dtype)
                self.assertIsInstance(ctx_dl_dt.exception, ValueError)
                self.assertIn("dtype mismatch", str(ctx_dl_dt.exception))
                self.assertEqual(dl_bad_dtype.deleter_calls, 1)

                dl_bad_shape = _MockDLPackTensor(
                    array.array("f", [1.0, 2.0, 3.0, 4.0]).tobytes(),
                    (2, 2),
                    (_DL_DTYPE_FLOAT, 32, 1),
                )
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_dl_sh:
                    io.bind_input("a", dl_bad_shape)
                self.assertIsInstance(ctx_dl_sh.exception, ValueError)
                self.assertIn("rank mismatch", str(ctx_dl_sh.exception))
                self.assertEqual(dl_bad_shape.deleter_calls, 1)

        # 6. Dynamic-shape input allows matching dtype & rank, rejects mismatched dtype/rank.
        dyn_mlir = (
            "module @dyn_in {\n"
            "  func.func @id_dyn(%x: tensor<?xf32>) -> tensor<?xf32> {\n"
            "    func.return %x : tensor<?xf32>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(dyn_mlir, execution_mode="interpreter") as dyn_sess:
            in_name = dyn_sess.get_inputs()[0].name
            out_name = dyn_sess.get_outputs()[0].name
            with dyn_sess.io_binding() as io:
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_dyn_dt:
                    io.bind_cpu_input(in_name, array.array("i", [1, 2, 3, 4]))
                self.assertIsInstance(ctx_dyn_dt.exception, ValueError)
                self.assertIn("dtype mismatch", str(ctx_dyn_dt.exception))

                bad_2d = (
                    memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0]))
                    .cast("B")
                    .cast("f", shape=(2, 2))
                )
                try:
                    with self.assertRaises(CastForgeInvalidArgumentError) as ctx_dyn_rk:
                        io.bind_cpu_input(in_name, bad_2d)
                    self.assertIsInstance(ctx_dyn_rk.exception, ValueError)
                    self.assertIn("rank mismatch", str(ctx_dyn_rk.exception))
                finally:
                    bad_2d.release()

                ok_in = array.array("f", [1.0, 2.0, 3.0, 4.0])
                ok_out = array.array("f", [0.0, 0.0, 0.0, 0.0])
                io.bind_cpu_input(in_name, ok_in)
                io.bind_output(out_name, ok_out)
                dyn_sess.run_with_iobinding(io)
                self.assertEqual(list(ok_out), [1.0, 2.0, 3.0, 4.0])

    def test_raw_bytes_dynamic_shape_input_rejected_in_python(self) -> None:
        dyn_f32_mlir = (
            "module @dyn_bytes {\n"
            "  func.func @id_dyn(%x: tensor<?xf32>) -> tensor<?xf32> {\n"
            "    func.return %x : tensor<?xf32>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(dyn_f32_mlir, execution_mode="interpreter") as sess:
            in_name = sess.get_inputs()[0].name
            for payload in (bytes(16), bytearray(16)):
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_run:
                    sess.run([payload])
                self.assertIsInstance(ctx_run.exception, ValueError)
                self.assertIn("dynamic shape", str(ctx_run.exception))
                self.assertIn("static input shape", str(ctx_run.exception))

            with sess.io_binding() as io:
                with self.assertRaises(CastForgeInvalidArgumentError) as ctx_bind:
                    io.bind_cpu_input(in_name, bytearray(16))
                self.assertIsInstance(ctx_bind.exception, ValueError)
                self.assertIn("dynamic shape", str(ctx_bind.exception))

        # Dynamic 1D U8 raw bytes/bytearray remain supported because shape is inferred from len.
        dyn_u8_mlir = (
            "module @dyn_u8 {\n"
            "  func.func @id_u8(%x: tensor<?xui8>) -> tensor<?xui8> {\n"
            "    func.return %x : tensor<?xui8>\n"
            "  }\n"
            "}\n"
        )
        with self.cf.create_session(dyn_u8_mlir, execution_mode="interpreter") as u8_sess:
            outs = u8_sess.run([bytes([7, 8, 9])])
            self.assertEqual(list(memoryview(outs[0]).cast("B")), [7, 8, 9])
            raw_in = bytearray([4, 5, 6])
            raw_out = memoryview(bytearray(3))
            try:
                with u8_sess.io_binding() as io:
                    io.bind_cpu_input(u8_sess.get_inputs()[0].name, raw_in)
                    io.bind_output(u8_sess.get_outputs()[0].name, raw_out)
                    u8_sess.run_with_iobinding(io)
                self.assertEqual(list(raw_out), [4, 5, 6])
            finally:
                raw_out.release()

    def test_python_validation_dual_inheritance_and_typed_config_errors(self) -> None:
        with self.cf.create_session(ADD_MLIR, execution_mode="interpreter") as sess:
            in_spec = sess.get_inputs()[0]
            out_spec = sess.get_outputs()[0]

            # 1. _prepare_input_tensor raises dual-inheritance TypeError / ValueError.
            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_in_type:
                InferenceSession._prepare_input_tensor(
                    object(), in_spec, None, [], strict_zero_copy=True
                )
            self.assertIsInstance(ctx_in_type.exception, TypeError)
            self.assertIsInstance(ctx_in_type.exception, CastForgeError)
            self.assertEqual(ctx_in_type.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)

            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_in_val:
                InferenceSession._prepare_input_tensor(
                    bytes(16), in_spec, None, [], strict_zero_copy=True
                )
            self.assertIsInstance(ctx_in_val.exception, ValueError)
            self.assertEqual(ctx_in_val.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)

            # 2. run() raises dual-inheritance ValueError on unsupported output_format.
            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_fmt:
                sess.run(
                    [array.array("f", [1.0, 2.0, 3.0, 4.0])] * 2,
                    output_format="unsupported_fmt",
                )
            self.assertIsInstance(ctx_fmt.exception, ValueError)
            self.assertEqual(ctx_fmt.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)

            # 3. _validate_output_binding & _validate_tensor_binding raise dual-inheritance errors.
            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_neg:
                InferenceSession._validate_output_binding(out_spec, out_spec.dtype_code, (-1,), 16)
            self.assertIsInstance(ctx_neg.exception, ValueError)
            self.assertIn("negative dimension", str(ctx_neg.exception))

            # 4. _prepare_output_tensor raises dual-inheritance TypeError / ValueError.
            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_out_type:
                InferenceSession._prepare_output_tensor(object(), out_spec, None, [])
            self.assertIsInstance(ctx_out_type.exception, TypeError)
            self.assertEqual(ctx_out_type.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)

            with self.assertRaises(CastForgeInvalidArgumentError) as ctx_out_val:
                InferenceSession._prepare_output_tensor(bytes(16), out_spec, None, [])
            self.assertIsInstance(ctx_out_val.exception, ValueError)
            self.assertEqual(ctx_out_val.exception.code, CastForgeStatus.ERR_INVALID_ARGUMENT)

        # 5. Typed session config and from_lib errors (no bare CastForgeError).
        with self.assertRaises(CastForgeInvalidArgumentError):
            InferenceSession._resolve_pipeline(None, "bad")  # type: ignore[arg-type]
        with self.assertRaises(CastForgeInvalidArgumentError):
            InferenceSession._build_session_config(sess_options="bad")  # type: ignore[arg-type]
        with self.assertRaises(CastForgeInvalidArgumentError):
            InferenceSession.from_lib(
                "/tmp/nonexistent.so",
                sess_options="bad",  # type: ignore[arg-type]
                client=self.cf,
            )
        with self.assertRaises(CastForgeUnsupportedError):
            InferenceSession.from_lib(
                "/tmp/nonexistent.so",
                providers=["interpreter"],
                client=self.cf,
            )

    def test_profile_max_spans_validation_and_forwarding(self) -> None:
        # 1. SessionOptions serialization and validation.
        opts = SessionOptions(enable_profiling=True, profile_max_spans=64)
        self.assertEqual(opts.to_dict()["profile_max_spans"], 64)

        for bad in (True, False, 0, -1, 1.5, "64"):
            with self.assertRaises(CastForgeInvalidArgumentError):
                SessionOptions(profile_max_spans=bad).to_dict()  # type: ignore[arg-type]
            with self.assertRaises(CastForgeInvalidArgumentError):
                self.cf.create_session(
                    ADD_MLIR,
                    enable_profiling=True,
                    profile_max_spans=bad,  # type: ignore[arg-type]
                )
            with self.assertRaises(CastForgeInvalidArgumentError):
                InferenceSession.from_lib(
                    "/tmp/nonexistent.so",
                    profile_max_spans=bad,  # type: ignore[arg-type]
                    client=self.cf,
                )

        # 2. Config precedence: explicit profile_max_spans overrides SessionOptions.
        cfg_from_opts = InferenceSession._build_session_config(sess_options=opts)
        self.assertEqual(cfg_from_opts["profile_max_spans"], 64)
        cfg_override = InferenceSession._build_session_config(
            sess_options=opts,
            profile_max_spans=128,
        )
        self.assertEqual(cfg_override["profile_max_spans"], 128)

        # 3. Forwarding in from_lib (both via SessionOptions and explicit override).
        captured_cfg: list[dict[str, Any]] = []

        class _MockLibSpans:
            def castforge_free_string(self, _ptr: ctypes.c_void_p) -> None:
                pass

            def castforge_session_destroy(self, _handle: ctypes.c_void_p) -> None:
                pass

            def castforge_session_create_from_lib_with_config(
                self,
                _art: bytes,
                _meta: bytes | None,
                cfg: bytes,
                out_sess: Any,
                _out_err: Any,
            ) -> int:
                captured_cfg.append(json.loads(cfg.decode("utf-8")))
                out_sess._obj.value = 54321
                return 0

            def castforge_session_metadata(
                self,
                _handle: ctypes.c_void_p,
                out_meta: Any,
                _out_err: Any,
            ) -> int:
                payload = json.dumps(
                    {
                        "function": "main",
                        "execution_mode": "compiled",
                        "providers": ["compiled"],
                        "provider_options": {"compiled": {}},
                        "inputs": [],
                        "outputs": [],
                    }
                ).encode("utf-8")
                self._meta_buf = ctypes.create_string_buffer(payload)
                out_meta._obj.value = ctypes.addressof(self._meta_buf)
                return 0

        mock_client = CastForge.__new__(CastForge)
        mock_client._lib = _MockLibSpans()  # type: ignore[assignment]
        mock_client._lib_path = "mock-libcastforge.so"

        with InferenceSession.from_lib(
            "/tmp/fake.so",
            sess_options=opts,
            client=mock_client,
        ):
            pass
        with InferenceSession.from_lib(
            "/tmp/fake.so",
            sess_options=opts,
            profile_max_spans=256,
            client=mock_client,
        ):
            pass
        self.assertEqual(
            captured_cfg,
            [
                {"enable_profiling": True, "profile_max_spans": 64},
                {"enable_profiling": True, "profile_max_spans": 256},
            ],
        )

        # 4. End-to-end live session with profile_max_spans across __init__, from_file, from_bytes.
        with tempfile.TemporaryDirectory() as tmp_dir:
            mlir_file = Path(tmp_dir) / "add.mlir"
            mlir_file.write_text(ADD_MLIR, encoding="utf-8")
            prefix = Path(tmp_dir) / "bounded_prof"
            a = array.array("f", [1.0, 2.0, 3.0, 4.0])
            b = array.array("f", [5.0, 6.0, 7.0, 8.0])

            for sess in (
                self.cf.create_session(
                    ADD_MLIR,
                    enable_profiling=True,
                    profile_file_prefix=prefix,
                    profile_max_spans=10,
                ),
                InferenceSession.from_file(
                    mlir_file,
                    enable_profiling=True,
                    profile_file_prefix=prefix,
                    profile_max_spans=10,
                    client=self.cf,
                ),
                InferenceSession.from_bytes(
                    ADD_MLIR.encode("utf-8"),
                    format="mlir",
                    enable_profiling=True,
                    profile_file_prefix=prefix,
                    profile_max_spans=10,
                    client=self.cf,
                ),
            ):
                with sess:
                    outs = sess.run([a, b])
                    self.assertEqual(
                        list(memoryview(outs[0]).cast("B").cast("f")), [6.0, 8.0, 10.0, 12.0]
                    )
                    trace_path = Path(sess.end_profiling())
                    self.assertTrue(trace_path.exists())

    def test_provider_fallbacks_and_dynamic_wgpu_metadata(self) -> None:
        dyn_mlir = (
            "module {\n"
            "  func.func @main(%arg0: tensor<nxf32>, %arg1: tensor<nxf32>) -> tensor<nxf32> {\n"
            "    %r = stablehlo.add %arg0, %arg1 : tensor<nxf32>\n"
            "    return %r : tensor<nxf32>\n"
            "  }\n"
            "}\n"
        )

        # 1. Single succeeding provider returns an empty fallback list.
        with InferenceSession(dyn_mlir, providers=["interpreter"], client=self.cf) as sess:
            self.assertEqual(sess.execution_mode, "interpreter")
            self.assertEqual(sess.get_provider_fallbacks(), [])

        # 2. Dynamic model with invalid wgpu device URI falls back to interpreter at creation
        #    time and records the skipped wgpu failure in get_provider_fallbacks().
        with InferenceSession(
            dyn_mlir,
            providers=[("wgpu", {"device": "vulkan://9"}), "interpreter"],
            client=self.cf,
        ) as sess:
            self.assertEqual(sess.execution_mode, "interpreter")
            self.assertEqual(sess.get_providers(), ["interpreter"])
            fallbacks = sess.get_provider_fallbacks()
            self.assertEqual(len(fallbacks), 1)
            self.assertEqual(fallbacks[0]["provider"], "wgpu")
            self.assertIn(
                fallbacks[0]["status"],
                ("CASTFORGE_ERR_DEVICE", "CASTFORGE_ERR_UNSUPPORTED"),
            )
            self.assertIn(
                fallbacks[0]["status_code"],
                (int(CastForgeStatus.ERR_DEVICE), int(CastForgeStatus.ERR_UNSUPPORTED)),
            )
            self.assertIsInstance(fallbacks[0]["error"], str)
            self.assertTrue(len(fallbacks[0]["error"]) > 0)

            # Defensive copy: mutating returned list or dict must not mutate session state.
            fallbacks[0]["provider"] = "mutated"
            fallbacks.append({"provider": "extra"})
            fresh = sess.get_provider_fallbacks()
            self.assertEqual(len(fresh), 1)
            self.assertEqual(fresh[0]["provider"], "wgpu")

        # 2b. Dynamic model falling back from invalid wgpu to compiled runs inference cleanly.
        if "compiled" in self.cf.get_available_providers():
            with InferenceSession(
                dyn_mlir,
                providers=[("wgpu", {"device": "vulkan://9"}), "compiled", "interpreter"],
                client=self.cf,
            ) as dyn_compiled:
                self.assertEqual(dyn_compiled.execution_mode, "compiled")
                fb = dyn_compiled.get_provider_fallbacks()
                self.assertEqual(len(fb), 1)
                self.assertEqual(fb[0]["provider"], "wgpu")
                out = dyn_compiled.run(
                    [array.array("f", [1.0, 2.0, 3.0]), array.array("f", [4.0, 5.0, 6.0])]
                )
                self.assertEqual(list(struct.unpack("<3f", out[0].tobytes())), [5.0, 7.0, 9.0])

        # 3. Mocked dynamic wgpu session exposes device_uri, adapter_name, and provider_fallbacks
        #    immediately after creation before any run() call.
        keepalive: list[Any] = []
        mock_meta = {
            "function": "main",
            "execution_mode": "wgpu",
            "providers": ["wgpu"],
            "provider_options": {"wgpu": {"device": "vulkan://0"}},
            "provider_fallbacks": [
                {
                    "provider": "compiled",
                    "status": "CASTFORGE_ERR_UNSUPPORTED",
                    "status_code": int(CastForgeStatus.ERR_UNSUPPORTED),
                    "error": "host compiler unavailable",
                }
            ],
            "openmp_enabled": False,
            "device_uri": "vulkan://0",
            "adapter_name": "Test GPU (vulkan)",
            "inputs": [],
            "outputs": [],
        }

        class _MockDynWgpuLib:
            def castforge_free_string(self, ptr: ctypes.c_void_p) -> None:
                _ = ptr

            def castforge_session_destroy(self, handle: ctypes.c_void_p) -> None:
                _ = handle

            def castforge_session_create(
                self,
                src: bytes,
                fn: bytes | None,
                pipe: bytes | None,
                weights: bytes | None,
                cfg: bytes,
                out_sess: Any,
                out_err: Any,
            ) -> int:
                _ = (src, fn, pipe, weights, cfg, out_err)
                out_sess._obj.value = 0x5678
                return 0

            def castforge_session_metadata(
                self,
                handle: ctypes.c_void_p,
                out_meta: Any,
                out_err: Any,
            ) -> int:
                _ = (handle, out_err)
                buf = ctypes.create_string_buffer(json.dumps(mock_meta).encode("utf-8"))
                keepalive.append(buf)
                out_meta._obj.value = ctypes.addressof(buf)
                return 0

        mock_client = CastForge.__new__(CastForge)
        mock_client._lib = _MockDynWgpuLib()  # type: ignore[assignment]
        mock_client._lib_path = "mock-dyn-wgpu-libcastforge.so"

        with mock_client.create_session(
            dyn_mlir,
            providers=["compiled", ("wgpu", {"device": "vulkan://0"})],
        ) as wgpu_sess:
            self.assertEqual(wgpu_sess.execution_mode, "wgpu")
            self.assertEqual(wgpu_sess.device_uri, "vulkan://0")
            self.assertEqual(wgpu_sess.adapter_name, "Test GPU (vulkan)")
            self.assertEqual(
                wgpu_sess.get_provider_fallbacks(),
                [
                    {
                        "provider": "compiled",
                        "status": "CASTFORGE_ERR_UNSUPPORTED",
                        "status_code": int(CastForgeStatus.ERR_UNSUPPORTED),
                        "error": "host compiler unavailable",
                    }
                ],
            )


def _current_test_host_triple() -> str:
    import platform

    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    sysname = platform.system().lower()
    if sysname == "linux":
        return f"{arch}-unknown-linux-gnu"
    if sysname == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-{sysname}"


if __name__ == "__main__":
    unittest.main()
