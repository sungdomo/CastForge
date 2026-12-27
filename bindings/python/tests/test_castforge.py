"""Integration tests for the CastForge Python ctypes SDK."""

from __future__ import annotations

import array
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

# Allow running directly from the repository without pre-installing the wheel.
_PY_ROOT = Path(__file__).resolve().parents[1]
if str(_PY_ROOT) not in sys.path:
    sys.path.append(str(_PY_ROOT))

from castforge import (  # noqa: E402
    SUPPORTED_ABI_VERSION,
    CastForge,
    CastForgeDType,
    CastForgeError,
    InferenceSession,
    TargetConfig,
    TensorSpec,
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


if __name__ == "__main__":
    unittest.main()
