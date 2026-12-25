"""Unit tests for the CastForge Python SDK (`bindings/python/castforge.py`)."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import _build_backend
from castforge import (
    BUILD_CAPI_COMMAND,
    EXPECTED_ABI_VERSION,
    CastForge,
    CastForgeError,
    CastForgeLibraryNotFoundError,
    PassInfo,
    PassTelemetry,
    TargetConfig,
    TargetInfo,
)

SAMPLE_GEMM_MLIR = (
    "module @m {\n"
    "  func.func @gemm(%a: tensor<32x32xf32>, %b: tensor<32x32xf32>) -> tensor<32x32xf32> {\n"
    "    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : "
    "(tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>\n"
    "    func.return %c : tensor<32x32xf32>\n"
    "  }\n"
    "}\n"
)


class TestPackagingBackend(unittest.TestCase):
    def test_build_wheel_and_editable_wheel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            whl_name = _build_backend.build_wheel(tmpdir)
            with zipfile.ZipFile(Path(tmpdir) / whl_name) as zf:
                names = set(zf.namelist())
                self.assertIn("castforge.py", names)
                self.assertIn("castforge-1.0.0.dist-info/METADATA", names)
                self.assertIn("castforge-1.0.0.dist-info/WHEEL", names)
                self.assertIn("castforge-1.0.0.dist-info/RECORD", names)

            edit_name = _build_backend.build_editable(tmpdir)
            with zipfile.ZipFile(Path(tmpdir) / edit_name) as zf:
                names = set(zf.namelist())
                self.assertIn("castforge.pth", names)
                pth_text = zf.read("castforge.pth").decode("utf-8").strip()
                self.assertEqual(Path(pth_text), Path(__file__).resolve().parent)


class TestLoaderAndAbiGuards(unittest.TestCase):
    def test_missing_library_raises_structured_error(self) -> None:
        missing = "/nonexistent/path/libcastforge.so"
        with self.assertRaises(CastForgeLibraryNotFoundError) as ctx:
            CastForge(lib_path=missing)
        err = ctx.exception
        self.assertIsInstance(err, CastForgeError)
        self.assertEqual(err.searched_paths, [missing])
        msg = str(err)
        self.assertIn(missing, msg)
        self.assertIn("CASTFORGE_LIB_PATH", msg)
        self.assertIn(BUILD_CAPI_COMMAND, msg)

    def test_abi_version_mismatch_raises_castforge_error(self) -> None:
        fake_lib = mock.MagicMock()
        fake_lib.castforge_abi_version.return_value = EXPECTED_ABI_VERSION + 99
        with mock.patch("castforge.ctypes.CDLL", return_value=fake_lib):
            with self.assertRaises(CastForgeError) as ctx:
                CastForge(lib_path="/fake/libcastforge.so")
        msg = str(ctx.exception)
        self.assertIn(str(EXPECTED_ABI_VERSION), msg)
        self.assertIn(str(EXPECTED_ABI_VERSION + 99), msg)


class TestCastForgeIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cf = CastForge()

    def test_abi_and_version(self) -> None:
        self.assertEqual(self.cf.abi_version(), EXPECTED_ABI_VERSION)
        self.assertTrue(self.cf.version())

    def test_list_targets(self) -> None:
        targets = self.cf.list_targets()
        self.assertTrue(all(isinstance(t, TargetInfo) for t in targets))
        names = [t.name for t in targets]
        self.assertEqual(names, ["rust", "c", "wgsl", "cuda", "msl", "hip", "opencl"])

    def test_list_passes(self) -> None:
        passes = self.cf.list_passes()
        self.assertGreater(len(passes), 50)
        self.assertTrue(all(isinstance(p, PassInfo) for p in passes))
        names = {p.name for p in passes}
        self.assertIn("O2", names)
        self.assertIn("dce", names)

    def test_optimize_returns_typed_and_dict_compatible_telemetry(self) -> None:
        opt_mlir, telemetry = self.cf.optimize(SAMPLE_GEMM_MLIR, pipeline="O1")
        self.assertIn("func.func @gemm", opt_mlir)
        self.assertGreater(len(telemetry), 0)
        first = telemetry[0]
        self.assertIsInstance(first, PassTelemetry)
        self.assertIsInstance(first.pass_name, str)
        self.assertEqual(first["pass_name"], first.pass_name)
        self.assertEqual(first.get("elapsed_us"), first.elapsed_us)
        self.assertIn("changed", first)
        self.assertIn("pass_name", first.to_dict())

    def test_compile_with_target_config_differs_from_default(self) -> None:
        default_code = self.cf.compile(SAMPLE_GEMM_MLIR, target="rust", pipeline="")
        avx2_code = self.cf.compile(
            SAMPLE_GEMM_MLIR,
            target="rust",
            pipeline="",
            config=TargetConfig(arch="x86_64-avx2"),
        )
        self.assertNotEqual(default_code, avx2_code)

    def test_invalid_target_lists_available_targets_and_sets_return_code(self) -> None:
        with self.assertRaises(CastForgeError) as ctx:
            self.cf.compile(SAMPLE_GEMM_MLIR, target="invalid-target", pipeline="")
        err = ctx.exception
        self.assertEqual(err.return_code, 1)
        self.assertIn("rust, c, wgsl, cuda, msl, hip, opencl", str(err))

    def test_unknown_config_key_rejected_with_return_code(self) -> None:
        with self.assertRaises(CastForgeError) as ctx:
            self.cf.compile(
                SAMPLE_GEMM_MLIR,
                target="rust",
                pipeline="",
                config={"unknown_knob": 42},
            )
        self.assertEqual(ctx.exception.return_code, 1)
        self.assertIn("unknown field", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
