"""Runtime capability detection for the local engineering smoke test.

This module intentionally imports PyTorch lazily. Importing the project package
must stay cheap, and unit tests must be able to exercise the selection policy
without requiring a real accelerator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module, metadata
import platform
import sys
from typing import Any, Literal, Mapping, Sequence


PYTHON_TARGET = "3.11"
RUNTIME_DISTRIBUTIONS = {
    "numpy": "numpy",
    "safetensors": "safetensors",
    "torch": "torch",
    "transformers": "transformers",
}


@dataclass(frozen=True, slots=True)
class RuntimeSelection:
    """The device and dtype chosen by the Phase 1-A local policy."""

    device: Literal["mps", "cpu"]
    dtype: Literal["float16", "float32"]
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TensorSmokeResult:
    """Result of one tiny tensor operation on the selected runtime."""

    ran: bool
    passed: bool
    observed_device: str | None
    observed_dtype: str | None
    error_type: str | None
    error_message: str | None

    def to_dict(self) -> dict[str, bool | str | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RuntimeDiagnostics:
    """Serializable facts used to explain a runtime selection."""

    python_version: str
    python_target: str
    python_matches_target: bool
    platform_system: str
    platform_machine: str
    package_versions: Mapping[str, str]
    torch_version: str
    mps_backend_present: bool
    mps_built: bool
    mps_available: bool
    cuda_available: bool
    deterministic_algorithms_enabled: bool
    selection: RuntimeSelection

    def to_dict(self) -> dict[str, object]:
        return {
            "python": {
                "version": self.python_version,
                "target": self.python_target,
                "matches_target": self.python_matches_target,
            },
            "platform": {
                "system": self.platform_system,
                "machine": self.platform_machine,
            },
            "packages": dict(self.package_versions),
            "torch": {
                "version": self.torch_version,
                "mps_backend_present": self.mps_backend_present,
                "mps_built": self.mps_built,
                "mps_available": self.mps_available,
                "cuda_available": self.cuda_available,
                "deterministic_algorithms_enabled": self.deterministic_algorithms_enabled,
            },
            "selection": self.selection.to_dict(),
        }


def choose_runtime(
    *,
    mps_backend_present: bool,
    mps_built: bool,
    mps_available: bool,
) -> RuntimeSelection:
    """Choose MPS/FP16 only when every MPS capability check succeeds."""

    if mps_backend_present and mps_built and mps_available:
        return RuntimeSelection(
            device="mps",
            dtype="float16",
            reason="mps_available",
        )

    if mps_available and not mps_built:
        reason = "mps_capabilities_inconsistent"
    elif not mps_backend_present:
        reason = "mps_backend_absent"
    elif not mps_built:
        reason = "mps_not_built"
    else:
        reason = "mps_not_available"

    return RuntimeSelection(device="cpu", dtype="float32", reason=reason)


def collect_dependency_versions() -> dict[str, str]:
    """Import each direct runtime dependency and return installed versions."""

    versions: dict[str, str] = {}
    for distribution, module_name in RUNTIME_DISTRIBUTIONS.items():
        import_module(module_name)
        versions[distribution] = metadata.version(distribution)
    return versions


def collect_runtime_diagnostics(
    torch_module: Any | None = None,
    *,
    package_versions: Mapping[str, str] | None = None,
) -> RuntimeDiagnostics:
    """Inspect Python, PyTorch, and accelerator capabilities without mutation."""

    if torch_module is None:
        torch_module = import_module("torch")
    if package_versions is None:
        package_versions = collect_dependency_versions()

    backends = getattr(torch_module, "backends", None)
    mps_backend = getattr(backends, "mps", None)
    mps_backend_present = mps_backend is not None
    mps_built = _call_bool(mps_backend, "is_built")
    mps_available = _call_bool(mps_backend, "is_available")
    cuda_available = _call_bool(getattr(torch_module, "cuda", None), "is_available")
    deterministic_algorithms_enabled = _call_bool(
        torch_module,
        "are_deterministic_algorithms_enabled",
    )

    return RuntimeDiagnostics(
        python_version=platform.python_version(),
        python_target=PYTHON_TARGET,
        python_matches_target=matches_python_target(sys.version_info),
        platform_system=platform.system(),
        platform_machine=platform.machine(),
        package_versions=dict(package_versions),
        torch_version=str(getattr(torch_module, "__version__", "unknown")),
        mps_backend_present=mps_backend_present,
        mps_built=mps_built,
        mps_available=mps_available,
        cuda_available=cuda_available,
        deterministic_algorithms_enabled=deterministic_algorithms_enabled,
        selection=choose_runtime(
            mps_backend_present=mps_backend_present,
            mps_built=mps_built,
            mps_available=mps_available,
        ),
    )


def run_tensor_smoke(
    selection: RuntimeSelection,
    torch_module: Any | None = None,
) -> TensorSmokeResult:
    """Allocate and add one tensor without silently changing the selection."""

    if torch_module is None:
        torch_module = import_module("torch")
    try:
        dtype = getattr(torch_module, selection.dtype)
        result = torch_module.ones(
            (1,),
            device=selection.device,
            dtype=dtype,
        ) + 1
        observed_device = str(result.device)
        observed_dtype = str(result.dtype).removeprefix("torch.")
        value = float(result.to(device="cpu", dtype=torch_module.float32).item())
        passed = (
            observed_device.startswith(selection.device)
            and observed_dtype == selection.dtype
            and value == 2.0
        )
        return TensorSmokeResult(
            ran=True,
            passed=passed,
            observed_device=observed_device,
            observed_dtype=observed_dtype,
            error_type=None,
            error_message=None,
        )
    except Exception as error:  # The diagnostic must preserve the actual failure.
        return TensorSmokeResult(
            ran=True,
            passed=False,
            observed_device=None,
            observed_dtype=None,
            error_type=type(error).__name__,
            error_message=str(error),
        )


def _call_bool(target: Any, method_name: str) -> bool:
    if target is None:
        return False
    method = getattr(target, method_name, None)
    if not callable(method):
        return False
    return bool(method())


def matches_python_target(version_info: Sequence[int]) -> bool:
    """Return whether a version tuple matches the pinned 3.11 runtime line."""

    return tuple(version_info[:2]) == (3, 11)
