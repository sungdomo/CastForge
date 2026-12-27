"""Integration tests for the CastForge Python ctypes SDK."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Allow running directly from the repository without pre-installing the wheel.
_PY_ROOT = Path(__file__).resolve().parents[1]
if str(_PY_ROOT) not in sys.path:
    sys.path.append(str(_PY_ROOT))

from castforge import SUPPORTED_ABI_VERSION, CastForge, CastForgeError, TargetConfig  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
