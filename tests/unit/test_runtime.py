import json
import unittest

from agent_tool_reliability.utils.runtime import (
    RuntimeSelection,
    choose_runtime,
    collect_runtime_diagnostics,
    matches_python_target,
    run_tensor_smoke,
)


class _FakeMPS:
    def __init__(self, *, built: bool, available: bool) -> None:
        self._built = built
        self._available = available

    def is_built(self) -> bool:
        return self._built

    def is_available(self) -> bool:
        return self._available


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


class _FakeBackends:
    def __init__(self, mps: _FakeMPS | None) -> None:
        if mps is not None:
            self.mps = mps


class _FakeTensor:
    def __init__(self, *, device: str, dtype: str, value: float) -> None:
        self.device = device
        self.dtype = f"torch.{dtype}"
        self._value = value

    def __add__(self, value: int) -> "_FakeTensor":
        return _FakeTensor(
            device=self.device,
            dtype=self.dtype.removeprefix("torch."),
            value=self._value + value,
        )

    def to(self, *, device: str, dtype: str) -> "_FakeTensor":
        return _FakeTensor(device=device, dtype=dtype, value=self._value)

    def item(self) -> float:
        return self._value


class _FakeTorch:
    __version__ = "test"
    float16 = "float16"
    float32 = "float32"
    cuda = _FakeCuda()

    def __init__(self, mps: _FakeMPS | None) -> None:
        self.backends = _FakeBackends(mps)
        self.ones_calls: list[dict[str, str]] = []

    @staticmethod
    def are_deterministic_algorithms_enabled() -> bool:
        return False

    def ones(self, shape: tuple[int, ...], *, device: str, dtype: str) -> _FakeTensor:
        self.ones_calls.append({"shape": str(shape), "device": device, "dtype": dtype})
        return _FakeTensor(device=device, dtype=dtype, value=1.0)


class _FailingTorch(_FakeTorch):
    def ones(self, shape: tuple[int, ...], *, device: str, dtype: str) -> _FakeTensor:
        self.ones_calls.append({"shape": str(shape), "device": device, "dtype": dtype})
        if device == "mps":
            raise RuntimeError("synthetic allocation failure")
        return _FakeTensor(device=device, dtype=dtype, value=1.0)


class RuntimeSelectionTest(unittest.TestCase):
    def test_selects_mps_float16_only_when_built_and_available(self) -> None:
        selection = choose_runtime(
            mps_backend_present=True,
            mps_built=True,
            mps_available=True,
        )

        self.assertEqual(selection.device, "mps")
        self.assertEqual(selection.dtype, "float16")
        self.assertEqual(selection.reason, "mps_available")

    def test_falls_back_to_cpu_float32_when_mps_is_unavailable(self) -> None:
        selection = choose_runtime(
            mps_backend_present=True,
            mps_built=True,
            mps_available=False,
        )

        self.assertEqual(selection.device, "cpu")
        self.assertEqual(selection.dtype, "float32")
        self.assertEqual(selection.reason, "mps_not_available")

    def test_records_absent_and_inconsistent_mps_capabilities(self) -> None:
        absent = choose_runtime(
            mps_backend_present=False,
            mps_built=False,
            mps_available=False,
        )
        inconsistent = choose_runtime(
            mps_backend_present=True,
            mps_built=False,
            mps_available=True,
        )

        self.assertEqual(absent.reason, "mps_backend_absent")
        self.assertEqual(inconsistent.device, "cpu")
        self.assertEqual(inconsistent.dtype, "float32")
        self.assertEqual(inconsistent.reason, "mps_capabilities_inconsistent")


class RuntimeDiagnosticsTest(unittest.TestCase):
    def test_only_python_3_11_matches_the_runtime_target(self) -> None:
        self.assertTrue(matches_python_target((3, 11, 15)))
        self.assertFalse(matches_python_target((3, 12, 0)))

    def test_diagnostics_are_json_serializable(self) -> None:
        fake_torch = _FakeTorch(_FakeMPS(built=True, available=True))
        diagnostics = collect_runtime_diagnostics(
            fake_torch,
            package_versions={"torch": "test"},
        )

        encoded = json.dumps(diagnostics.to_dict())

        self.assertIn('"device": "mps"', encoded)
        self.assertEqual(diagnostics.torch_version, "test")

    def test_backend_absence_uses_cpu(self) -> None:
        diagnostics = collect_runtime_diagnostics(
            _FakeTorch(None),
            package_versions={"torch": "test"},
        )

        self.assertFalse(diagnostics.mps_backend_present)
        self.assertEqual(diagnostics.selection.device, "cpu")
        self.assertEqual(diagnostics.selection.dtype, "float32")


class TensorSmokeTest(unittest.TestCase):
    def test_uses_exact_selected_device_and_dtype(self) -> None:
        fake_torch = _FakeTorch(_FakeMPS(built=True, available=True))
        selection = RuntimeSelection("mps", "float16", "mps_available")

        result = run_tensor_smoke(selection, fake_torch)

        self.assertTrue(result.passed)
        self.assertEqual(result.observed_device, "mps")
        self.assertEqual(result.observed_dtype, "float16")
        self.assertEqual(fake_torch.ones_calls[0]["device"], "mps")
        self.assertEqual(fake_torch.ones_calls[0]["dtype"], "float16")

    def test_preserves_failure_without_silent_cpu_fallback(self) -> None:
        fake_torch = _FailingTorch(_FakeMPS(built=True, available=True))
        selection = RuntimeSelection("mps", "float16", "mps_available")

        result = run_tensor_smoke(selection, fake_torch)

        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "RuntimeError")
        self.assertIn("synthetic allocation failure", result.error_message or "")
        self.assertEqual(len(fake_torch.ones_calls), 1)
        self.assertEqual(fake_torch.ones_calls[0]["device"], "mps")


if __name__ == "__main__":
    unittest.main()
