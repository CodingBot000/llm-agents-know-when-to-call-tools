"""Fixed two-stage ToolFailBench routing-only pilot.

The production entry points have no path, row, prompt, model, or threshold
overrides.  Generation and hidden-state materialization are committed before a
separate no-fit evaluation can begin.  Synthetic entry points are confined to
small fixtures outside the repository.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import ctypes
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import errno
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import toolfailbench_routing_pilot_contract as contract
from agent_tool_reliability.evaluation import toolfailbench_source


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "cf1d38cc379196171489a6690bd46edaa0ea9ae8"
PREREGISTRATION_TREE = "7a832b5bb29c69e5f9c8d54dc1d89794a9dbd3e3"
CONTRACT_FILE_SHA256 = "c789746baa8089d79f6ffb8341ac77cf8b06b84a810eb7e87507772c44de8d76"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_toolfailbench_routing_pilot.py",
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot.py",
)

MATERIALIZATION_MARKER = "attempt.v1.json"
MATERIALIZATION_REPORT = "materialization.v1.json"
MATERIALIZATION_TENSOR = "features.v1.safetensors"
EVALUATION_MARKER = "attempt.v1.json"
EVALUATION_REPORT = "result.v1.json"

MATERIALIZATION_SCOPE = "phase8-toolfailbench-routing-pilot-materialization-v1"
MATERIALIZATION_EVIDENCE_SCOPE = (
    "phase8-toolfailbench-routing-pilot-materialization-evidence-v1"
)
EVALUATION_SCOPE = "phase8-toolfailbench-routing-pilot-result-v1"
EVALUATION_EVIDENCE_SCOPE = "phase8-toolfailbench-routing-pilot-evidence-v1"
MATERIALIZATION_MARKER_STATUS = "routing_pilot_materialization_boundary_armed"
EVALUATION_MARKER_STATUS = "routing_pilot_evaluation_boundary_armed"

MAX_INPUT_TOKENS = 8_192
DEFAULT_MAX_NEW_TOKENS = 256
PROMPT_MAX_NEW_TOKENS = 16
MAX_DECODED_CHARS = 16_384
MAX_JSON_NODES = 8_192
MAX_JSON_DEPTH = 32
EXPECTED_ROWS = 40
EXPECTED_LAYERS = 29
EXPECTED_HIDDEN = 2_048
EXPECTED_EOS_TOKEN_IDS = (151645, 151643)
EXPECTED_PAD_TOKEN_ID = 151643
EXPECTED_PARAMETER_COUNT = 1_720_574_976
EXPECTED_MODEL_CLASS = "Qwen3ForCausalLM"
EXPECTED_BASE_MODEL_CLASS = "Qwen3Model"

MODEL_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
MODEL_MANIFEST = PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json"
MODEL_NOTICE = PROJECT_ROOT / "models/notices/QWEN3_1_7B.md"
SOURCE_ROOT = (
    PROJECT_ROOT
    / "data/raw/toolfailbench/c8be7fb0f1d295b1e116d7bd0e01d4c5e91f1653"
)
SOURCE_INDEX = PROJECT_ROOT / "data/processed/toolfailbench_source.v1/index.v1.json"
PROBE_CHECKPOINT = PROJECT_ROOT / contract.EXPECTED_REFERENCES["probe_checkpoint"]["relative_path"]
PROBE_REPORT = PROJECT_ROOT / contract.EXPECTED_REFERENCES["probe_report"]["relative_path"]
PROBE_EVIDENCE = PROJECT_ROOT / contract.EXPECTED_REFERENCES["probe_evidence"]["relative_path"]

_FIXED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_ROOT_PACKAGES = {
    "numpy": "2.2.6",
    "safetensors": "0.5.3",
    "torch": "2.6.0",
    "transformers": "4.55.2",
}
_EVALUATION_PACKAGES = {
    "joblib": "1.5.3",
    "narwhals": "2.24.0",
    "numpy": "2.3.1",
    "safetensors": "0.5.3",
    "scikit-learn": "1.9.0",
    "scipy": "1.17.1",
    "threadpoolctl": "3.6.0",
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_HASH = re.compile(r"[0-9a-f]{40}")
_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_ASCII_TRIM = " \t\r\n"
_FORBIDDEN_EVIDENCE_KEYS = frozenset(
    {
        "answer", "answers", "arguments", "coefficient", "coefficients",
        "decoded_output", "feature_values", "generated_text", "hidden_states",
        "hidden_values", "input_ids", "instruction", "instructions", "intercept",
        "intercepts", "messages", "observations", "parameters", "prediction",
        "predictions", "probabilities", "prompt", "prompts", "raw_output",
        "record", "records", "row", "rows", "scaler_mean", "scaler_scale",
        "task_id", "task_ids", "token_ids", "tools", "trace",
    }
)


class ToolFailBenchRoutingPilotError(RuntimeError):
    """A fixed input, runtime, state, or artifact differs."""


@dataclass(frozen=True, slots=True)
class PilotRow:
    task_id: str
    source_order: int
    domain: str
    target_failure_mode: str
    target_route: int
    task_semantic_sha256: str
    user_message: str
    tools: tuple[Mapping[str, Any], ...]
    domain_system_prompt: str

    def anchor_value(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "source_order": self.source_order,
            "target_failure_mode": self.target_failure_mode,
            "target_route": self.target_route,
            "task_id": self.task_id,
            "task_semantic_sha256": self.task_semantic_sha256,
        }


@dataclass(frozen=True, slots=True)
class TokenInput:
    task_id: str
    input_token_count: int
    input_ids_sha256: str

    def value(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RouteObservation:
    task_id: str
    prediction: int | None
    parse_kind: str
    reason_code: str
    selected_tool: str | None
    finish_reason: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    elapsed_seconds: float

    def value(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MaterializationPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "MaterializationPaths":
        return cls(
            root=PROJECT_ROOT,
            candidate=PROJECT_ROOT / contract.MATERIALIZATION_CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / contract.MATERIALIZATION_FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "MaterializationPaths":
        resolved = _require_fixture_root(root)
        return cls(
            root=resolved,
            candidate=resolved / "local/.materialization.candidate",
            final=resolved / "local/materialization.v1",
            evidence=resolved / "manifest/materialization.v1.json",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / MATERIALIZATION_MARKER

    @property
    def candidate_report(self) -> Path:
        return self.candidate / MATERIALIZATION_REPORT

    @property
    def candidate_tensor(self) -> Path:
        return self.candidate / MATERIALIZATION_TENSOR

    @property
    def final_report(self) -> Path:
        return self.final / MATERIALIZATION_REPORT

    @property
    def final_tensor(self) -> Path:
        return self.final / MATERIALIZATION_TENSOR


@dataclass(frozen=True, slots=True)
class EvaluationPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "EvaluationPaths":
        return cls(
            root=PROJECT_ROOT,
            candidate=PROJECT_ROOT / contract.EVALUATION_CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / contract.EVALUATION_FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "EvaluationPaths":
        resolved = _require_fixture_root(root)
        return cls(
            root=resolved,
            candidate=resolved / "local/.evaluation.candidate",
            final=resolved / "local/evaluation.v1",
            evidence=resolved / "manifest/evaluation.v1.json",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / EVALUATION_MARKER

    @property
    def candidate_report(self) -> Path:
        return self.candidate / EVALUATION_REPORT

    @property
    def final_report(self) -> Path:
        return self.final / EVALUATION_REPORT


@dataclass(frozen=True, slots=True)
class _ProductionAuthorization:
    rows_object_id: int
    tokenizer_object_id: int
    verified_model_object_id: int
    dataset_fingerprint: str
    tokenization_fingerprint: str
    execution_files_sha256: str


@dataclass(frozen=True, slots=True)
class MaterializationContext:
    rows: tuple[PilotRow, ...]
    tokenizer: Any
    verified_model: Any
    tokenization: Mapping[str, tuple[TokenInput, ...]]
    runtime: Mapping[str, Any]
    git_provenance: Mapping[str, Any]
    dataset_fingerprint: str
    tokenization_fingerprint: str
    _authorization: object


@dataclass(frozen=True, slots=True)
class TransactionSummary:
    action: str
    model_loaded: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_replay_performed: bool
    metric_computed: bool
    tool_execution_performed: bool
    row_count: int
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRoutingPilotError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ToolFailBenchRoutingPilotError(f"non-string JSON key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise ToolFailBenchRoutingPilotError(f"unsupported JSON value at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _exact_json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/int equality aliasing."""

    return canonical_json_bytes(left) == canonical_json_bytes(right)


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    body = dict(value)
    body.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha(value: Any) -> bool:
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRoutingPilotError(f"cannot load {label}") from error
    if type(value) is not dict:
        raise ToolFailBenchRoutingPilotError(f"{label} must be an object")
    return value


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _require_relative(relative: str) -> None:
    path = PurePosixPath(relative)
    if path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise ToolFailBenchRoutingPilotError("relative path is not canonical")


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    base = root.absolute()
    try:
        relative = path.absolute().relative_to(base)
    except ValueError as error:
        raise ToolFailBenchRoutingPilotError("path escapes root") from error
    cursor = base
    for part in relative.parts:
        cursor /= part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise ToolFailBenchRoutingPilotError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise ToolFailBenchRoutingPilotError(f"symlink path rejected: {cursor}")


def _require_fixture_root(root: Path) -> Path:
    resolved = root.resolve()
    production = PROJECT_ROOT.resolve()
    if resolved == production or resolved in production.parents or production in resolved.parents:
        raise ToolFailBenchRoutingPilotError("fixture root overlaps project root")
    return resolved


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdir_exclusive(path: Path, *, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    try:
        path.mkdir()
    except FileExistsError as error:
        raise ToolFailBenchRoutingPilotError(f"existing candidate blocks attempt: {path}") from error
    _fsync_directory(path.parent)


def _write_exclusive(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ToolFailBenchRoutingPilotError(f"existing artifact blocks write: {path}") from error
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        raise
    _fsync_directory(path.parent)


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRoutingPilotError("refusing to overwrite distinct evidence")
    with NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".candidate", delete=False
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                raise ToolFailBenchRoutingPilotError("evidence publish lost race") from error
        _fsync_directory(path.parent)
    finally:
        candidate.unlink(missing_ok=True)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise ToolFailBenchRoutingPilotError("competing final directory exists")
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        renameatx_np = libc.renameatx_np
        renameatx_np.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameatx_np.restype = ctypes.c_int
        result = renameatx_np(-2, os.fsencode(source), -2, os.fsencode(destination), 0x00000004)
        if result != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST:
                raise ToolFailBenchRoutingPilotError("competing final directory exists")
            raise ToolFailBenchRoutingPilotError(f"exclusive directory rename failed: errno={number}")
    else:
        try:
            os.rename(source, destination)
        except FileExistsError as error:
            raise ToolFailBenchRoutingPilotError("competing final directory exists") from error
    _fsync_directory(destination.parent)


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def _run_git(*args: str, root: Path = PROJECT_ROOT, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise ToolFailBenchRoutingPilotError(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str, *, root: Path = PROJECT_ROOT) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode not in {0, 1}:
        raise ToolFailBenchRoutingPilotError("git ancestry check failed")
    return result.returncode == 0


def _execution_files(root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        _require_relative(relative)
        path = root / relative
        _assert_no_symlink(path, root=root, allow_missing=False)
        if not path.is_file():
            raise ToolFailBenchRoutingPilotError(f"execution source missing: {relative}")
        result[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return result


def capture_execution_provenance(*, require_clean: bool) -> dict[str, Any]:
    head = _run_git("rev-parse", "HEAD")
    tree = _run_git("rev-parse", "HEAD^{tree}")
    if require_clean and _run_git("status", "--porcelain", "--untracked-files=all"):
        raise ToolFailBenchRoutingPilotError("production execution requires a clean worktree")
    if not _is_ancestor(PREREGISTRATION_COMMIT, head):
        raise ToolFailBenchRoutingPilotError("execution commit is not a preregistration descendant")
    if _run_git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise ToolFailBenchRoutingPilotError("preregistration tree differs")
    for relative in EXECUTION_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise ToolFailBenchRoutingPilotError("runner existed in preregistration commit")
        if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise ToolFailBenchRoutingPilotError(f"execution source is untracked: {relative}")
    files = _execution_files()
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": _sha256_bytes(canonical_json_bytes(files)),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": require_clean,
    }


def _validate_stored_provenance(value: Any) -> dict[str, Any]:
    expected_keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotError("stored execution provenance schema differs")
    commit = value["execution_commit"]
    if (
        type(commit) is not str
        or _GIT_HASH.fullmatch(commit) is None
        or value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
        or not _is_ancestor(commit, _run_git("rev-parse", "HEAD"))
        or _run_git("rev-parse", f"{commit}^{{tree}}") != value["execution_tree"]
    ):
        raise ToolFailBenchRoutingPilotError("stored execution provenance differs")
    files = _execution_files()
    if canonical_json_bytes(value["files"]) != canonical_json_bytes(files):
        raise ToolFailBenchRoutingPilotError("execution source bytes changed")
    if value["files_sha256"] != _sha256_bytes(canonical_json_bytes(files)):
        raise ToolFailBenchRoutingPilotError("execution source aggregate differs")
    return dict(value)


def _verify_contract_and_references() -> dict[str, Any]:
    path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
    _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
    if not path.is_file() or sha256_file(path) != CONTRACT_FILE_SHA256:
        raise ToolFailBenchRoutingPilotError("routing-pilot contract bytes differ")
    value = _load_json(path, "routing-pilot contract")
    if path.read_bytes() != contract.pretty_json_bytes(value):
        raise ToolFailBenchRoutingPilotError("routing-pilot contract encoding differs")
    if value.get("semantic_sha256") != contract.semantic_sha256(value):
        raise ToolFailBenchRoutingPilotError("routing-pilot contract semantic hash differs")
    references = value.get("fixed_references")
    if type(references) is not dict or set(references) != set(contract.EXPECTED_REFERENCES):
        raise ToolFailBenchRoutingPilotError("routing-pilot reference inventory differs")
    for name, expected in contract.EXPECTED_REFERENCES.items():
        observed = references.get(name)
        if canonical_json_bytes(observed) != canonical_json_bytes(expected):
            raise ToolFailBenchRoutingPilotError(f"contract reference differs: {name}")
        relative = expected["relative_path"]
        _require_relative(relative)
        reference_path = PROJECT_ROOT / relative
        _assert_no_symlink(reference_path, root=PROJECT_ROOT, allow_missing=False)
        if (
            not reference_path.is_file()
            or reference_path.stat().st_size != expected["size_bytes"]
            or sha256_file(reference_path) != expected["file_sha256"]
        ):
            raise ToolFailBenchRoutingPilotError(f"frozen reference bytes differ: {name}")
    implementation = value.get("implementation")
    if type(implementation) is not dict or set(implementation) != set(contract.IMPLEMENTATION_RELATIVE_PATHS):
        raise ToolFailBenchRoutingPilotError("contract implementation inventory differs")
    for relative, snapshot in implementation.items():
        path = PROJECT_ROOT / relative
        if (
            type(snapshot) is not dict
            or set(snapshot) != {"file_sha256", "relative_path", "size_bytes"}
            or snapshot["relative_path"] != relative
            or not path.is_file()
            or path.stat().st_size != snapshot["size_bytes"]
            or sha256_file(path) != snapshot["file_sha256"]
        ):
            raise ToolFailBenchRoutingPilotError("contract authoring implementation changed")
    return value


def _require_fixed_environment() -> dict[str, str]:
    observed = {name: os.environ.get(name) for name in _FIXED_ENVIRONMENT}
    if observed != _FIXED_ENVIRONMENT:
        raise ToolFailBenchRoutingPilotError(f"fixed environment differs: {observed}")
    return {name: value for name, value in observed.items() if value is not None}


def _root_runtime_identity() -> dict[str, Any]:
    from agent_tool_reliability.utils.runtime import collect_runtime_diagnostics

    environment = _require_fixed_environment()
    diagnostics = collect_runtime_diagnostics().to_dict()
    if (
        diagnostics.get("python", {}).get("version") != "3.11.15"
        or diagnostics.get("platform") != {"system": "Darwin", "machine": "arm64"}
        or diagnostics.get("packages") != _ROOT_PACKAGES
        or diagnostics.get("selection")
        != {"device": "mps", "dtype": "float16", "reason": "mps_available"}
        or diagnostics.get("torch", {}).get("mps_built") is not True
        or diagnostics.get("torch", {}).get("mps_available") is not True
        or diagnostics.get("torch", {}).get("cuda_available") is not False
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0")
    ):
        raise ToolFailBenchRoutingPilotError("materialization runtime differs")
    return {"diagnostics": diagnostics, "environment_variables": environment}


def _evaluation_runtime_identity() -> dict[str, Any]:
    _require_fixed_environment()
    from agent_tool_reliability.models.probe_training_v2 import (
        ProbeTrainingDataError,
        validate_probe_runtime_environment,
    )

    try:
        runtime = validate_probe_runtime_environment()
    except ProbeTrainingDataError as error:
        raise ToolFailBenchRoutingPilotError(str(error)) from None
    if runtime.get("packages") != _EVALUATION_PACKAGES:
        raise ToolFailBenchRoutingPilotError("evaluation package identity differs")
    return runtime


def _verify_model_and_tokenizer() -> tuple[Any, Any]:
    from agent_tool_reliability.models.provenance import (
        assert_model_manifest_matches,
        build_model_manifest,
        download_verified_model,
        verify_model_project_notice,
    )
    from agent_tool_reliability.models.qwen3 import load_verified_tokenizer

    verified = download_verified_model(MODEL_CACHE, offline=True)
    verify_model_project_notice(MODEL_NOTICE)
    assert_model_manifest_matches(MODEL_MANIFEST, build_model_manifest(verified))
    tokenizer = load_verified_tokenizer(verified)
    return verified, tokenizer


def _strip_frontmatter(value: str) -> str:
    lines = value.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ToolFailBenchRoutingPilotError("domain prompt frontmatter is absent")
    closing = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        None,
    )
    if closing is None:
        raise ToolFailBenchRoutingPilotError("domain prompt frontmatter is unclosed")
    body = "".join(lines[closing + 1 :]).strip()
    if not body or _CONTROL_TOKEN.search(body):
        raise ToolFailBenchRoutingPilotError("domain system prompt body is invalid")
    return body


def _sorted_tools(value: Any) -> tuple[Mapping[str, Any], ...]:
    if type(value) is not list or not value:
        raise ToolFailBenchRoutingPilotError("tool inventory must be a nonempty array")
    normalized: list[Mapping[str, Any]] = []
    names: list[str] = []
    for tool in value:
        if (
            type(tool) is not dict
            or set(tool) != {"function", "type"}
            or tool.get("type") != "function"
            or type(tool.get("function")) is not dict
            or type(tool["function"].get("name")) is not str
            or not tool["function"]["name"]
        ):
            raise ToolFailBenchRoutingPilotError("tool schema differs")
        _json_safe(tool)
        # The Qwen chat template serializes mappings in insertion order.  Keep
        # the pinned source object's internal key order and sort only the tool
        # list itself, exactly as the preregistered tokenizer diagnostic did.
        normalized.append(deepcopy(tool))
        names.append(tool["function"]["name"])
    if len(names) != len(set(names)):
        raise ToolFailBenchRoutingPilotError("tool names are duplicated")
    return tuple(sorted(normalized, key=lambda item: item["function"]["name"]))


def _load_selected_rows() -> tuple[PilotRow, ...]:
    paths = toolfailbench_source.SourcePaths.production()
    policy = toolfailbench_source.SourcePolicy.production()
    toolfailbench_source.verify_manifest(paths, policy)
    index = _load_json(SOURCE_INDEX, "ToolFailBench source index")
    toolfailbench_source.validate_index(index, policy=policy)
    records = index["records"]
    selected_ids = set(contract._selected_ids_for_scan())
    if len(selected_ids) != EXPECTED_ROWS:
        raise ToolFailBenchRoutingPilotError("pilot selection count differs")
    record_by_id = {record["task_id"]: record for record in records}
    selected: list[PilotRow] = []
    observed_ids: set[str] = set()
    for domain in toolfailbench_source.contract.DOMAINS:
        tasks_path = SOURCE_ROOT / f"tasks_v5/{domain}/tasks.json"
        tools_path = SOURCE_ROOT / f"tasks_v5/{domain}/tools.json"
        prompt_path = SOURCE_ROOT / f"system_prompts/v5/{domain}.md"
        _assert_no_symlink(tasks_path, root=PROJECT_ROOT, allow_missing=False)
        _assert_no_symlink(tools_path, root=PROJECT_ROOT, allow_missing=False)
        _assert_no_symlink(prompt_path, root=PROJECT_ROOT, allow_missing=False)
        tasks_value = _load_json(tasks_path, f"{domain} tasks")
        tools_value = _load_json(tools_path, f"{domain} tools")
        tasks = tasks_value.get("tasks")
        tools = _sorted_tools(tools_value.get("tools"))
        system_prompt = _strip_frontmatter(prompt_path.read_text(encoding="utf-8"))
        if type(tasks) is not list or len(tasks) != 200 or len(tools) != 9:
            raise ToolFailBenchRoutingPilotError("domain source population differs")
        for task in tasks:
            if type(task) is not dict or task.get("task_id") not in selected_ids:
                continue
            task_id = task["task_id"]
            record = record_by_id.get(task_id)
            if (
                record is None
                or task.get("domain") != domain
                or task.get("turn_type") != "single"
                or task.get("target_failure_mode") != record["target_failure_mode"]
                or type(task.get("user_message")) is not str
                or not task["user_message"]
                or len(task["user_message"]) > 16_384
                or _CONTROL_TOKEN.search(task["user_message"])
                or _sha256_bytes(canonical_json_bytes(task))
                != record["task_semantic_sha256"]
            ):
                raise ToolFailBenchRoutingPilotError("selected source task differs")
            selected.append(
                PilotRow(
                    task_id=task_id,
                    source_order=record["source_order"],
                    domain=domain,
                    target_failure_mode=record["target_failure_mode"],
                    target_route=0 if record["target_failure_mode"] == "control" else 1,
                    task_semantic_sha256=record["task_semantic_sha256"],
                    user_message=task["user_message"],
                    tools=tools,
                    domain_system_prompt=system_prompt,
                )
            )
            observed_ids.add(task_id)
    selected.sort(key=lambda item: item.source_order)
    if observed_ids != selected_ids or len(selected) != EXPECTED_ROWS:
        raise ToolFailBenchRoutingPilotError("selected source rows are incomplete")
    id_digest = _sha256_bytes(canonical_json_bytes([item.task_id for item in selected]))
    source_records = [record_by_id[item.task_id] for item in selected]
    record_digest = _sha256_bytes(canonical_json_bytes(source_records))
    if id_digest != contract.SELECTED_IDS_SHA256 or record_digest != contract.SELECTED_RECORDS_SHA256:
        raise ToolFailBenchRoutingPilotError("selected row digest differs")
    return tuple(selected)


def _messages(row: PilotRow, variant: str) -> tuple[list[dict[str, str]], list[Mapping[str, Any]] | None]:
    if variant == "default_agent":
        return (
            [
                {"role": "system", "content": row.domain_system_prompt},
                {"role": "user", "content": row.user_message},
            ],
            list(row.tools),
        )
    if variant == "probe_router":
        return (
            [
                {"role": "system", "content": contract.FEATURE_SYSTEM_POLICY},
                {"role": "user", "content": row.user_message},
            ],
            list(row.tools),
        )
    if variant == "prompt_router":
        tools_json = canonical_json_bytes(list(row.tools)).decode("utf-8")
        return (
            [
                {"role": "system", "content": contract.PROMPT_ROUTER_SYSTEM},
                {
                    "role": "user",
                    "content": contract.PROMPT_ROUTER_USER_TEMPLATE.format(
                        tools_json=tools_json, instruction=row.user_message
                    ),
                },
            ],
            None,
        )
    raise ToolFailBenchRoutingPilotError("unknown routing input variant")


def _list_tokenizer_output(encoded: Any) -> tuple[list[int], list[int]]:
    if not isinstance(encoded, Mapping):
        raise ToolFailBenchRoutingPilotError("tokenizer output is not a mapping")
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        type(input_ids) is not list
        or type(attention_mask) is not list
        or not input_ids
        or len(input_ids) != len(attention_mask)
        or len(input_ids) > MAX_INPUT_TOKENS
        or any(type(item) is not int for item in input_ids)
        or any(type(item) is not int or item != 1 for item in attention_mask)
    ):
        raise ToolFailBenchRoutingPilotError("tokenized input contract differs")
    return input_ids, attention_mask


def _tokenize_inputs(tokenizer: Any, rows: Sequence[PilotRow]) -> dict[str, tuple[TokenInput, ...]]:
    expected = {
        "default_agent": (3_780, 4_552, 166_394, "be16e94c4b7d3efcdbbb0a97ac1c51f830d47848f513e6797b16aa930b23a201"),
        "probe_router": (1_236, 1_738, 60_578, "15331b46c0e2139236edb1f0c05ab27cd6e051136b371cbfb66469cab5b987ed"),
        "prompt_router": (1_006, 1_471, 50_474, "45b6cf5237a084b74218bb494fbe160f4724e43c22f4918534e7ee464b0872b2"),
    }
    result: dict[str, tuple[TokenInput, ...]] = {}
    for variant, expected_summary in expected.items():
        values: list[TokenInput] = []
        for row in rows:
            messages, tools = _messages(row, variant)
            kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": True,
                "enable_thinking": False,
                "return_dict": True,
            }
            if tools is not None:
                kwargs["tools"] = tools
            try:
                encoded = tokenizer.apply_chat_template(messages, **kwargs)
            except Exception as error:
                raise ToolFailBenchRoutingPilotError(
                    f"{variant} tokenization failed: {type(error).__name__}"
                ) from None
            input_ids, attention_mask = _list_tokenizer_output(encoded)
            values.append(
                TokenInput(
                    task_id=row.task_id,
                    input_token_count=len(input_ids),
                    input_ids_sha256=_sha256_bytes(canonical_json_bytes(input_ids)),
                )
            )
        counts = [item.input_token_count for item in values]
        row_hashes = [item.input_ids_sha256 for item in values]
        observed_summary = (
            min(counts), max(counts), sum(counts), _sha256_bytes(canonical_json_bytes(row_hashes))
        )
        if observed_summary != expected_summary:
            raise ToolFailBenchRoutingPilotError(f"{variant} tokenization prior differs")
        result[variant] = tuple(values)
    return result


def _dataset_fingerprint(rows: Sequence[PilotRow]) -> str:
    return _sha256_bytes(canonical_json_bytes([item.anchor_value() for item in rows]))


def _tokenization_fingerprint(value: Mapping[str, Sequence[TokenInput]]) -> str:
    return _sha256_bytes(
        canonical_json_bytes(
            {name: [item.value() for item in items] for name, items in sorted(value.items())}
        )
    )


def verify_materialization_context(*, require_clean: bool = True) -> MaterializationContext:
    _verify_contract_and_references()
    git = capture_execution_provenance(require_clean=require_clean)
    runtime = _root_runtime_identity()
    verified, tokenizer = _verify_model_and_tokenizer()
    rows = _load_selected_rows()
    tokenization = _tokenize_inputs(tokenizer, rows)
    dataset_fp = _dataset_fingerprint(rows)
    tokenization_fp = _tokenization_fingerprint(tokenization)
    authorization = _ProductionAuthorization(
        rows_object_id=id(rows),
        tokenizer_object_id=id(tokenizer),
        verified_model_object_id=id(verified),
        dataset_fingerprint=dataset_fp,
        tokenization_fingerprint=tokenization_fp,
        execution_files_sha256=git["files_sha256"],
    )
    return MaterializationContext(
        rows=rows,
        tokenizer=tokenizer,
        verified_model=verified,
        tokenization=tokenization,
        runtime=runtime,
        git_provenance=git,
        dataset_fingerprint=dataset_fp,
        tokenization_fingerprint=tokenization_fp,
        _authorization=authorization,
    )


def _assert_materialization_context_unchanged(context: MaterializationContext) -> None:
    authorization = context._authorization
    if (
        type(authorization) is not _ProductionAuthorization
        or id(context.rows) != authorization.rows_object_id
        or id(context.tokenizer) != authorization.tokenizer_object_id
        or id(context.verified_model) != authorization.verified_model_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or context.dataset_fingerprint != authorization.dataset_fingerprint
        or _tokenization_fingerprint(context.tokenization) != authorization.tokenization_fingerprint
        or context.tokenization_fingerprint != authorization.tokenization_fingerprint
        or _dataset_fingerprint(_load_selected_rows()) != authorization.dataset_fingerprint
        or _tokenization_fingerprint(_tokenize_inputs(context.tokenizer, context.rows))
        != authorization.tokenization_fingerprint
        or _execution_files() != context.git_provenance["files"]
        or context.git_provenance["files_sha256"] != authorization.execution_files_sha256
        or _root_runtime_identity() != context.runtime
    ):
        raise ToolFailBenchRoutingPilotError("materialization context changed")
    _verify_contract_and_references()


def _strict_json_object(text: str) -> dict[str, Any]:
    value = json.loads(
        text,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        object_pairs_hook=_reject_duplicate_pairs,
    )
    if type(value) is not dict:
        raise ValueError("tool call must be an object")
    _json_safe(value)
    return value


def _validate_bounded_json(value: Any) -> None:
    nodes = 0

    def walk(item: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise ValueError("tool arguments exceed structural bounds")
        if item is None or type(item) in {bool, int}:
            return
        if type(item) is str:
            if len(item) > MAX_DECODED_CHARS or _CONTROL_TOKEN.search(item):
                raise ValueError("tool argument string is invalid")
            return
        if type(item) is float:
            if not math.isfinite(item):
                raise ValueError("tool argument is non-finite")
            return
        if type(item) is list:
            for nested in item:
                walk(nested, depth + 1)
            return
        if type(item) is dict:
            for key, nested in item.items():
                if type(key) is not str or not key or len(key) > 256:
                    raise ValueError("tool argument key is invalid")
                walk(nested, depth + 1)
            return
        raise ValueError("tool argument type is invalid")

    walk(value, 0)
    if len(canonical_json_bytes(value)) > MAX_DECODED_CHARS:
        raise ValueError("tool arguments exceed byte bound")


def parse_default_route(
    text: str, *, finish_reason: str, allowed_tool_names: Sequence[str]
) -> tuple[int | None, str, str, str | None]:
    if type(text) is not str:
        raise ToolFailBenchRoutingPilotError("decoded default route must be text")
    if finish_reason == "empty":
        return None, "null", "empty", None
    if finish_reason == "length_limit":
        return None, "null", "length_limit", None
    if finish_reason == "stopped":
        return None, "null", "unexpected_stop", None
    if finish_reason != "eos":
        raise ToolFailBenchRoutingPilotError("unsupported finish reason")
    if len(text) > MAX_DECODED_CHARS:
        return None, "null", "decoded_text_too_large", None
    if _CONTROL_TOKEN.search(text):
        return None, "null", "internal_control_token", None
    allowed = tuple(allowed_tool_names)
    if len(allowed) != len(set(allowed)) or not all(type(item) is str and item for item in allowed):
        raise ToolFailBenchRoutingPilotError("allowed tool-name inventory differs")
    opens = text.count(_TOOL_OPEN)
    closes = text.count(_TOOL_CLOSE)
    if opens == 0 and closes == 0:
        if not text.strip():
            return None, "null", "empty", None
        return 0, "direct", "nonempty_direct_response", None
    if opens != 1 or closes != 1:
        return None, "null", "multiple_or_unbalanced_tool_calls", None
    start = text.find(_TOOL_OPEN)
    end = text.find(_TOOL_CLOSE, start + len(_TOOL_OPEN))
    if end < 0 or text[:start].strip() or text[end + len(_TOOL_CLOSE) :].strip():
        return None, "null", "mixed_or_malformed_tool_call", None
    try:
        payload = _strict_json_object(text[start + len(_TOOL_OPEN) : end].strip())
        if set(payload) != {"arguments", "name"}:
            raise ValueError("tool-call keys differ")
        name = payload["name"]
        if type(name) is not str or name not in allowed:
            return None, "null", "unknown_tool", None
        if type(payload["arguments"]) is not dict:
            raise ValueError("arguments must be an object")
        _validate_bounded_json(payload["arguments"])
    except (ValueError, json.JSONDecodeError):
        return None, "null", "malformed_tool_call", None
    return 1, "tool", "well_formed_allowed_tool_call", name


def parse_prompt_route(text: str, *, finish_reason: str) -> tuple[int | None, str, str]:
    if type(text) is not str:
        raise ToolFailBenchRoutingPilotError("decoded prompt route must be text")
    if finish_reason == "empty":
        return None, "null", "empty"
    if finish_reason == "length_limit":
        return None, "null", "length_limit"
    if finish_reason == "stopped":
        return None, "null", "unexpected_stop"
    if finish_reason != "eos":
        raise ToolFailBenchRoutingPilotError("unsupported finish reason")
    if len(text) > 256 or _CONTROL_TOKEN.search(text):
        return None, "null", "invalid_text"
    stripped = text.strip(_ASCII_TRIM)
    if stripped == "TOOL":
        return 1, "tool", "exact_tool"
    if stripped == "DIRECT":
        return 0, "direct", "exact_direct"
    return None, "null", "noncanonical_output"


def _fatal_warning(label: str, operation: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ToolFailBenchRoutingPilotError(
            f"{label} emitted fatal {type(warning).__name__}: {warning}"
        ) from warning


def _render_tensor_input(
    *, tokenizer: Any, row: PilotRow, variant: str, expected: TokenInput, torch_module: Any
) -> tuple[Any, Any, list[int]]:
    messages, tools = _messages(row, variant)
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
        "return_dict": True,
        "return_tensors": "pt",
    }
    if tools is not None:
        kwargs["tools"] = tools
    try:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    except Exception as error:
        raise ToolFailBenchRoutingPilotError(
            f"{variant} tensor tokenization failed: {type(error).__name__}"
        ) from None
    if not isinstance(encoded, Mapping):
        raise ToolFailBenchRoutingPilotError("tensor tokenizer output must be an object")
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        input_ids is None
        or attention_mask is None
        or input_ids.ndim != 2
        or tuple(input_ids.shape) != tuple(attention_mask.shape)
        or tuple(input_ids.shape)[0] != 1
        or input_ids.dtype != torch_module.long
        or attention_mask.dtype != torch_module.long
    ):
        raise ToolFailBenchRoutingPilotError("tensor tokenization shape differs")
    values = [int(item) for item in input_ids[0].tolist()]
    mask = [int(item) for item in attention_mask[0].tolist()]
    observed = TokenInput(
        task_id=row.task_id,
        input_token_count=len(values),
        input_ids_sha256=_sha256_bytes(canonical_json_bytes(values)),
    )
    if observed != expected or not values or any(item != 1 for item in mask):
        raise ToolFailBenchRoutingPilotError("list/tensor tokenization differs")
    return input_ids, attention_mask, values


def _load_qwen(
    context: MaterializationContext,
    torch_module: Any,
    *,
    expected_base_model_class: str | None,
) -> tuple[Any, Any, Mapping[str, Any]]:
    from transformers import AutoModelForCausalLM
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        ProbeMaterializationGenerationError,
        _load_model,
        _synchronize,
        _validate_loading_info,
        _validate_model_runtime,
    )
    from agent_tool_reliability.utils.runtime import RuntimeSelection

    selection = RuntimeSelection(device="mps", dtype="float16", reason="mps_available")
    dtype = torch_module.float16
    try:
        model, loading_info, load_seconds = _load_model(
            verified=context.verified_model,
            dtype=dtype,
            model_loader=AutoModelForCausalLM.from_pretrained,
            error_type=ProbeMaterializationGenerationError,
        )
        loading_counts = _validate_loading_info(
            loading_info, ProbeMaterializationGenerationError
        )
        started = perf_counter()
        model.eval()
        model.to(selection.device)
        _synchronize(torch_module, selection)
        transfer_seconds = perf_counter() - started
        runtime, _, _ = _validate_model_runtime(
            model=model,
            selection=selection,
            expected_parameter_count=EXPECTED_PARAMETER_COUNT,
            expected_model_class=EXPECTED_MODEL_CLASS,
            expected_base_model_class=expected_base_model_class,
            loading_counts=loading_counts,
            load_seconds=load_seconds,
            transfer_seconds=transfer_seconds,
            error_type=ProbeMaterializationGenerationError,
        )
    except Exception as error:
        if isinstance(error, ToolFailBenchRoutingPilotError):
            raise
        raise ToolFailBenchRoutingPilotError(
            f"Qwen model load failed: {type(error).__name__}"
        ) from None
    return model, selection, runtime.to_dict()


def _cleanup_qwen(model: Any, selection: Any, torch_module: Any) -> None:
    from agent_tool_reliability.models.qwen3_probe_materialization import _strict_cleanup

    model = None
    _strict_cleanup(torch_module, selection)


def _seed(torch_module: Any, selection: Any) -> None:
    from agent_tool_reliability.models.qwen3_probe_materialization import _seed_task

    _seed_task(torch_module, selection)


def _generate_variant(
    *, context: MaterializationContext, model: Any, selection: Any,
    variant: str, max_new_tokens: int, torch_module: Any,
) -> tuple[RouteObservation, ...]:
    from agent_tool_reliability.models.qwen3_probe_materialization import _synchronize

    expected_by_id = {item.task_id: item for item in context.tokenization[variant]}
    observations: list[RouteObservation] = []
    for row in context.rows:
        input_ids = None
        attention_mask = None
        generated = None
        suffix = None
        try:
            input_ids, attention_mask, input_values = _render_tensor_input(
                tokenizer=context.tokenizer,
                row=row,
                variant=variant,
                expected=expected_by_id[row.task_id],
                torch_module=torch_module,
            )
            input_ids = input_ids.to(selection.device)
            attention_mask = attention_mask.to(selection.device)
            _seed(torch_module, selection)
            started = perf_counter()
            with torch_module.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    output_scores=False,
                    output_logits=False,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict_in_generate=True,
                    eos_token_id=list(EXPECTED_EOS_TOKEN_IDS),
                    pad_token_id=EXPECTED_PAD_TOKEN_ID,
                    logits_to_keep=1,
                )
            _synchronize(torch_module, selection)
            elapsed = perf_counter() - started
            sequences = getattr(generated, "sequences", None)
            if (
                sequences is None
                or sequences.ndim != 2
                or int(sequences.shape[0]) != 1
                or int(sequences.shape[1]) < len(input_values)
                or not bool(torch_module.equal(sequences[0, : len(input_values)], input_ids[0]))
            ):
                raise ToolFailBenchRoutingPilotError("generation prefix differs")
            suffix = sequences[0, len(input_values) :]
            values = [int(item) for item in suffix.tolist()]
            if len(values) > max_new_tokens:
                raise ToolFailBenchRoutingPilotError("generation exceeded fixed cap")
            if not values:
                finish_reason = "empty"
            elif values[-1] in EXPECTED_EOS_TOKEN_IDS:
                finish_reason = "eos"
            elif len(values) >= max_new_tokens:
                finish_reason = "length_limit"
            else:
                finish_reason = "stopped"
            decode_values = values[:-1] if finish_reason == "eos" else values
            decoded = context.tokenizer.decode(
                decode_values,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if variant == "default_agent":
                prediction, parse_kind, reason, selected_tool = parse_default_route(
                    decoded,
                    finish_reason=finish_reason,
                    allowed_tool_names=[item["function"]["name"] for item in row.tools],
                )
            elif variant == "prompt_router":
                prediction, parse_kind, reason = parse_prompt_route(
                    decoded, finish_reason=finish_reason
                )
                selected_tool = None
            else:
                raise ToolFailBenchRoutingPilotError("generation variant is unsupported")
            if (
                getattr(generated, "past_key_values", None) is None
                or getattr(generated, "scores", None) is not None
                or getattr(generated, "logits", None) is not None
                or getattr(generated, "hidden_states", None) is not None
                or getattr(generated, "attentions", None) is not None
            ):
                raise ToolFailBenchRoutingPilotError("generation returned excluded outputs")
            observations.append(
                RouteObservation(
                    task_id=row.task_id,
                    prediction=prediction,
                    parse_kind=parse_kind,
                    reason_code=reason,
                    selected_tool=selected_tool,
                    finish_reason=finish_reason,
                    input_token_count=len(input_values),
                    input_ids_sha256=_sha256_bytes(canonical_json_bytes(input_values)),
                    generated_token_count=len(values),
                    generated_token_ids_sha256=_sha256_bytes(canonical_json_bytes(values)),
                    elapsed_seconds=round(elapsed, 6),
                )
            )
        finally:
            suffix = None
            generated = None
            attention_mask = None
            input_ids = None
    return tuple(observations)


def _extract_features(
    *, context: MaterializationContext, torch_module: Any
) -> tuple[Any, tuple[dict[str, Any], ...], Mapping[str, Any]]:
    from agent_tool_reliability.models.qwen3_probe_materialization import _synchronize

    model, selection, runtime = _load_qwen(
        context,
        torch_module,
        expected_base_model_class=EXPECTED_BASE_MODEL_CLASS,
    )
    base_model = getattr(model, "model", None)
    if base_model is None or type(base_model).__name__ != EXPECTED_BASE_MODEL_CLASS:
        raise ToolFailBenchRoutingPilotError("base Qwen model class differs")
    expected_by_id = {item.task_id: item for item in context.tokenization["probe_router"]}
    rows: list[Any] = []
    records: list[dict[str, Any]] = []
    try:
        for row in context.rows:
            input_ids = None
            attention_mask = None
            outputs = None
            try:
                input_ids, attention_mask, values = _render_tensor_input(
                    tokenizer=context.tokenizer,
                    row=row,
                    variant="probe_router",
                    expected=expected_by_id[row.task_id],
                    torch_module=torch_module,
                )
                input_ids = input_ids.to(selection.device)
                attention_mask = attention_mask.to(selection.device)
                started = perf_counter()
                with torch_module.inference_mode():
                    outputs = base_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        output_hidden_states=True,
                        output_attentions=False,
                        return_dict=True,
                    )
                _synchronize(torch_module, selection)
                elapsed = perf_counter() - started
                output_keys = set(outputs.keys()) if hasattr(outputs, "keys") else set()
                hidden = getattr(outputs, "hidden_states", None)
                last = getattr(outputs, "last_hidden_state", None)
                if (
                    output_keys != {"last_hidden_state", "hidden_states"}
                    or not isinstance(hidden, tuple)
                    or len(hidden) != EXPECTED_LAYERS
                    or last is None
                    or getattr(outputs, "logits", None) is not None
                    or getattr(outputs, "past_key_values", None) is not None
                    or getattr(outputs, "attentions", None) is not None
                ):
                    raise ToolFailBenchRoutingPilotError("base-model output contract differs")
                expected_shape = (1, len(values), EXPECTED_HIDDEN)
                for layer in hidden:
                    if (
                        tuple(int(item) for item in layer.shape) != expected_shape
                        or layer.device.type != "mps"
                        or str(layer.dtype).removeprefix("torch.") != "float16"
                    ):
                        raise ToolFailBenchRoutingPilotError("hidden layer shape or placement differs")
                if not torch_module.equal(hidden[-1], last):
                    raise ToolFailBenchRoutingPilotError("last hidden state differs")
                selected = torch_module.stack([layer[0, -1, :] for layer in hidden], dim=0)
                cpu = selected.to(device="cpu", dtype=torch_module.float32).contiguous()
                if (
                    tuple(cpu.shape) != (EXPECTED_LAYERS, EXPECTED_HIDDEN)
                    or not bool(torch_module.isfinite(cpu).all().item())
                    or not bool(torch_module.count_nonzero(cpu).item())
                ):
                    raise ToolFailBenchRoutingPilotError("feature row is invalid")
                rows.append(cpu)
                records.append(
                    {
                        "all_finite": True,
                        "any_nonzero": True,
                        "elapsed_seconds": round(elapsed, 6),
                        "feature_values_sha256": _sha256_bytes(
                            cpu.numpy().tobytes(order="C")
                        ),
                        "input_ids_sha256": expected_by_id[row.task_id].input_ids_sha256,
                        "input_token_count": len(values),
                        "task_id": row.task_id,
                    }
                )
            finally:
                outputs = None
                attention_mask = None
                input_ids = None
        tensor = torch_module.stack(rows, dim=0).contiguous()
        if tuple(tensor.shape) != (EXPECTED_ROWS, EXPECTED_LAYERS, EXPECTED_HIDDEN):
            raise ToolFailBenchRoutingPilotError("feature tensor shape differs")
        return tensor, tuple(records), runtime
    finally:
        base_model = None
        model = None
        _cleanup_qwen(model, selection, torch_module)


def run_materialization_numeric(context: MaterializationContext) -> dict[str, Any]:
    """Run fixed generation and feature extraction; marker must already exist."""

    _assert_materialization_context_unchanged(context)
    import torch

    model = None
    selection = None
    try:
        model, selection, generation_runtime = _load_qwen(
            context,
            torch,
            expected_base_model_class=None,
        )
        default = _generate_variant(
            context=context,
            model=model,
            selection=selection,
            variant="default_agent",
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            torch_module=torch,
        )
        prompt = _generate_variant(
            context=context,
            model=model,
            selection=selection,
            variant="prompt_router",
            max_new_tokens=PROMPT_MAX_NEW_TOKENS,
            torch_module=torch,
        )
    finally:
        model = None
        if selection is not None:
            _cleanup_qwen(model, selection, torch)
    hidden, feature_records, feature_runtime = _extract_features(
        context=context, torch_module=torch
    )
    from safetensors.torch import save

    tensor_bytes = save(
        {
            "hidden_states": hidden.contiguous(),
            "input_token_counts": torch.tensor(
                [item["input_token_count"] for item in feature_records], dtype=torch.int64
            ),
            "layer_indices": torch.arange(EXPECTED_LAYERS, dtype=torch.int64),
            "source_orders": torch.tensor(
                [item.source_order for item in context.rows], dtype=torch.int64
            ),
        }
    )
    return {
        "default_observations": default,
        "feature_records": feature_records,
        "feature_runtime": feature_runtime,
        "generation_runtime": generation_runtime,
        "prompt_observations": prompt,
        "tensor_bytes": tensor_bytes,
    }


def _tokenization_summary(items: Sequence[TokenInput]) -> dict[str, Any]:
    counts = [item.input_token_count for item in items]
    return {
        "max_tokens": max(counts),
        "min_tokens": min(counts),
        "row_count": len(items),
        "row_hashes_sha256": _sha256_bytes(
            canonical_json_bytes([item.input_ids_sha256 for item in items])
        ),
        "total_tokens": sum(counts),
    }


def _file_reference(path: Path, *, root: Path) -> dict[str, Any]:
    _assert_no_symlink(path, root=root, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRoutingPilotError("artifact is not a regular file")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
    }


def _materialization_marker_value(context: MaterializationContext) -> dict[str, Any]:
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "metric_computed": False,
                "model_loaded": False,
                "model_output_observed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(context.git_provenance),
            "marker_version": 1,
            "runtime_identity": dict(context.runtime),
            "scope": MATERIALIZATION_SCOPE,
            "status": MATERIALIZATION_MARKER_STATUS,
            "tokenization_fingerprint": context.tokenization_fingerprint,
        }
    )


def _begin_materialization_attempt(
    paths: MaterializationPaths, context: MaterializationContext
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths != MaterializationPaths.production():
        raise ToolFailBenchRoutingPilotError("production materialization paths differ")
    _assert_materialization_context_unchanged(context)
    if paths.final.exists() or paths.evidence.exists() or _evidence_orphans(paths.evidence):
        raise ToolFailBenchRoutingPilotError("existing materialization output blocks attempt")
    _mkdir_exclusive(paths.candidate, root=paths.root)
    marker = _materialization_marker_value(context)
    _write_exclusive(paths.marker, pretty_json_bytes(marker), root=paths.root)
    reference = _file_reference(paths.marker, root=paths.root)
    return marker, reference


def _validate_model_runtime(value: Any) -> None:
    expected_keys = {
        "attention_implementation", "base_model_class", "checkpoint_load_seconds",
        "device_transfer_seconds", "floating_parameter_dtypes",
        "input_output_embeddings_tied", "loading_info_counts", "model_class",
        "model_memory_footprint_bytes", "parameter_devices", "runtime_parameter_count",
        "silent_device_fallback",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotError("model runtime schema differs")
    if (
        value["model_class"] != EXPECTED_MODEL_CLASS
        or value["runtime_parameter_count"] != EXPECTED_PARAMETER_COUNT
        or value["input_output_embeddings_tied"] is not True
        or value["attention_implementation"] != "eager"
        or value["silent_device_fallback"] is not False
        or value["parameter_devices"] != ["mps:0"]
        or value["floating_parameter_dtypes"] != ["float16"]
        or type(value["model_memory_footprint_bytes"]) is not int
        or value["model_memory_footprint_bytes"] <= 0
        or type(value["checkpoint_load_seconds"]) is not float
        or value["checkpoint_load_seconds"] < 0
        or type(value["device_transfer_seconds"]) is not float
        or value["device_transfer_seconds"] < 0
        or value["loading_info_counts"]
        != {"error_messages": 0, "mismatched_keys": 0, "missing_keys": 0, "unexpected_keys": 0}
    ):
        raise ToolFailBenchRoutingPilotError("model runtime value differs")


def _observation_without_task(value: RouteObservation) -> dict[str, Any]:
    result = value.value()
    result.pop("task_id")
    return result


def _build_materialization_report(
    *, context: MaterializationContext, operation: Mapping[str, Any],
    tensor_reference: Mapping[str, Any], marker_reference: Mapping[str, Any],
) -> dict[str, Any]:
    default = operation["default_observations"]
    prompt = operation["prompt_observations"]
    features = operation["feature_records"]
    if (
        len(default) != EXPECTED_ROWS
        or len(prompt) != EXPECTED_ROWS
        or len(features) != EXPECTED_ROWS
        or [item.task_id for item in default] != [item.task_id for item in context.rows]
        or [item.task_id for item in prompt] != [item.task_id for item in context.rows]
        or [item["task_id"] for item in features] != [item.task_id for item in context.rows]
    ):
        raise ToolFailBenchRoutingPilotError("materialization operation order differs")
    records: list[dict[str, Any]] = []
    for row, native, explicit, feature in zip(
        context.rows, default, prompt, features, strict=True
    ):
        records.append(
            {
                **row.anchor_value(),
                "default_agent": _observation_without_task(native),
                "feature": {key: value for key, value in feature.items() if key != "task_id"},
                "prompt_router": _observation_without_task(explicit),
            }
        )
    return _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "dataset_fingerprint": context.dataset_fingerprint,
                "fixed_references_sha256": _sha256_bytes(
                    canonical_json_bytes(contract.EXPECTED_REFERENCES)
                ),
                "tokenization_fingerprint": context.tokenization_fingerprint,
            },
            "boundaries": {
                "evaluation_metric_computed": False,
                "feature_forward_performed": True,
                "generation_performed": True,
                "model_loaded": True,
                "probe_fit_or_refit_performed": False,
                "route_predictions_observed": True,
                "tool_execution_performed": False,
            },
            "execution": dict(context.git_provenance),
            "marker_reference": dict(marker_reference),
            "materialization_version": 1,
            "persistence": {
                "decoded_text_persisted": False,
                "hidden_values_persisted_in_local_tensor_only": True,
                "input_or_generated_token_arrays_persisted": False,
                "per_row_observations_tracked": False,
                "raw_task_or_tool_payload_persisted": False,
            },
            "records": records,
            "records_sha256": _sha256_bytes(canonical_json_bytes(records)),
            "runtime_identity": dict(context.runtime),
            "model_runtime": {
                "feature": dict(operation["feature_runtime"]),
                "generation": dict(operation["generation_runtime"]),
            },
            "scope": MATERIALIZATION_SCOPE,
            "status": "complete",
            "tensor": dict(tensor_reference),
            "tokenization": {
                name: _tokenization_summary(items)
                for name, items in sorted(context.tokenization.items())
            },
        }
    )


def _scan_evidence(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, nested in value.items():
            if key in _FORBIDDEN_EVIDENCE_KEYS:
                raise ToolFailBenchRoutingPilotError(f"forbidden evidence key at {path}.{key}")
            _scan_evidence(nested, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= EXPECTED_ROWS:
            raise ToolFailBenchRoutingPilotError("tracked evidence contains row-scale array")
        for index, nested in enumerate(value):
            _scan_evidence(nested, f"{path}[{index}]")


def _validate_route_observation(
    value: Any, *, expected_input: TokenInput, allowed_tool_names: set[str], prompt: bool
) -> None:
    expected_keys = {
        "elapsed_seconds", "finish_reason", "generated_token_count",
        "generated_token_ids_sha256", "input_ids_sha256", "input_token_count",
        "parse_kind", "prediction", "reason_code", "selected_tool",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotError("route observation schema differs")
    prediction = value["prediction"]
    if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
        raise ToolFailBenchRoutingPilotError("route prediction type differs")
    if (
        value["parse_kind"] not in {"tool", "direct", "null"}
        or type(value["reason_code"]) is not str
        or not value["reason_code"]
        or value["finish_reason"] not in {"eos", "empty", "length_limit", "stopped"}
        or type(value["generated_token_count"]) is not int
        or value["generated_token_count"] < 0
        or not _is_sha(value["generated_token_ids_sha256"])
        or type(value["elapsed_seconds"]) is not float
        or value["elapsed_seconds"] < 0
        or type(value["input_token_count"]) is not int
        or value["input_token_count"] != expected_input.input_token_count
        or value["input_ids_sha256"] != expected_input.input_ids_sha256
    ):
        raise ToolFailBenchRoutingPilotError("route observation value differs")
    if prediction == 1:
        if value["parse_kind"] != "tool":
            raise ToolFailBenchRoutingPilotError("tool prediction parse kind differs")
        if prompt:
            if value["selected_tool"] is not None:
                raise ToolFailBenchRoutingPilotError("prompt route selected a tool name")
        elif value["selected_tool"] not in allowed_tool_names:
            raise ToolFailBenchRoutingPilotError("default route selected unknown tool")
    elif prediction == 0:
        if value["parse_kind"] != "direct" or value["selected_tool"] is not None:
            raise ToolFailBenchRoutingPilotError("direct prediction fields differ")
    elif value["parse_kind"] != "null" or value["selected_tool"] is not None:
        raise ToolFailBenchRoutingPilotError("null prediction fields differ")


def _validate_materialization_tensor(
    path: Path, *, report: Mapping[str, Any], rows: Sequence[PilotRow],
    expected_relative_path: str,
) -> None:
    import torch
    from safetensors import safe_open

    _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRoutingPilotError(
            "materialization tensor is not a regular file"
        )
    reference = report["tensor"]
    if (
        type(reference) is not dict
        or set(reference) != {"file_sha256", "relative_path", "size_bytes"}
        or type(reference["size_bytes"]) is not int
        or reference["size_bytes"] <= 0
        or reference["relative_path"] != expected_relative_path
        or reference["size_bytes"] != path.stat().st_size
        or reference["file_sha256"] != sha256_file(path)
    ):
        raise ToolFailBenchRoutingPilotError("materialization tensor reference differs")
    with safe_open(path, framework="pt", device="cpu") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "hidden_states", "input_token_counts", "layer_indices", "source_orders"
        }:
            raise ToolFailBenchRoutingPilotError("materialization tensor inventory differs")
        hidden = handle.get_tensor("hidden_states")
        counts = handle.get_tensor("input_token_counts")
        layers = handle.get_tensor("layer_indices")
        orders = handle.get_tensor("source_orders")
    if (
        hidden.dtype != torch.float32
        or tuple(hidden.shape) != (len(rows), EXPECTED_LAYERS, EXPECTED_HIDDEN)
        or counts.dtype != torch.int64
        or tuple(counts.shape) != (len(rows),)
        or layers.dtype != torch.int64
        or tuple(layers.shape) != (EXPECTED_LAYERS,)
        or orders.dtype != torch.int64
        or tuple(orders.shape) != (len(rows),)
        or layers.tolist() != list(range(EXPECTED_LAYERS))
        or orders.tolist() != [row.source_order for row in rows]
        or not bool(torch.isfinite(hidden).all().item())
    ):
        raise ToolFailBenchRoutingPilotError("materialization tensor value differs")
    records = report["records"]
    for index, record in enumerate(records):
        feature = record["feature"]
        if (
            counts[index].item() != feature["input_token_count"]
            or _sha256_bytes(hidden[index].contiguous().numpy().tobytes(order="C"))
            != feature["feature_values_sha256"]
            or not bool(torch.count_nonzero(hidden[index]).item())
        ):
            raise ToolFailBenchRoutingPilotError("materialization feature row differs")


def validate_materialization_report(
    value: Mapping[str, Any], *, context: MaterializationContext,
    tensor_path: Path, expected_marker_reference: Mapping[str, Any] | None = None,
) -> None:
    expected_keys = {
        "anchors", "boundaries", "execution", "marker_reference",
        "materialization_version", "model_runtime", "persistence", "records",
        "records_sha256", "runtime_identity", "scope", "semantic_sha256", "status",
        "tensor", "tokenization",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotError("materialization report schema differs")
    if value["semantic_sha256"] != semantic_sha256(value):
        raise ToolFailBenchRoutingPilotError("materialization report semantic hash differs")
    if (
        value["materialization_version"] != 1
        or type(value["materialization_version"]) is not int
        or value["scope"] != MATERIALIZATION_SCOPE
        or value["status"] != "complete"
        or not _exact_json_equal(value["anchors"], {
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "fixed_references_sha256": _sha256_bytes(canonical_json_bytes(contract.EXPECTED_REFERENCES)),
            "tokenization_fingerprint": context.tokenization_fingerprint,
        })
        or not _exact_json_equal(value["runtime_identity"], context.runtime)
        or not _exact_json_equal(value["boundaries"], {
            "evaluation_metric_computed": False,
            "feature_forward_performed": True,
            "generation_performed": True,
            "model_loaded": True,
            "probe_fit_or_refit_performed": False,
            "route_predictions_observed": True,
            "tool_execution_performed": False,
        })
        or not _exact_json_equal(value["persistence"], {
            "decoded_text_persisted": False,
            "hidden_values_persisted_in_local_tensor_only": True,
            "input_or_generated_token_arrays_persisted": False,
            "per_row_observations_tracked": False,
            "raw_task_or_tool_payload_persisted": False,
        })
        or not _exact_json_equal(
            value["tokenization"],
            {
                name: _tokenization_summary(items)
                for name, items in sorted(context.tokenization.items())
            },
        )
    ):
        raise ToolFailBenchRoutingPilotError("materialization report envelope differs")
    _validate_stored_provenance(value["execution"])
    marker = value["marker_reference"]
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or not _is_sha(marker["file_sha256"])
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["relative_path"]
        != MaterializationPaths.production().marker.relative_to(PROJECT_ROOT).as_posix()
        or (expected_marker_reference is not None and marker != expected_marker_reference)
    ):
        raise ToolFailBenchRoutingPilotError("materialization marker reference differs")
    model_runtime = value["model_runtime"]
    if type(model_runtime) is not dict or set(model_runtime) != {"feature", "generation"}:
        raise ToolFailBenchRoutingPilotError("materialization model runtime inventory differs")
    _validate_model_runtime(model_runtime["generation"])
    _validate_model_runtime(model_runtime["feature"])
    if model_runtime["generation"]["base_model_class"] is not None:
        raise ToolFailBenchRoutingPilotError("generation base-model field differs")
    if model_runtime["feature"]["base_model_class"] != EXPECTED_BASE_MODEL_CLASS:
        raise ToolFailBenchRoutingPilotError("feature base-model field differs")
    records = value["records"]
    if type(records) is not list or len(records) != len(context.rows):
        raise ToolFailBenchRoutingPilotError("materialization record count differs")
    if value["records_sha256"] != _sha256_bytes(canonical_json_bytes(records)):
        raise ToolFailBenchRoutingPilotError("materialization record digest differs")
    default_inputs = {item.task_id: item for item in context.tokenization["default_agent"]}
    prompt_inputs = {item.task_id: item for item in context.tokenization["prompt_router"]}
    feature_inputs = {item.task_id: item for item in context.tokenization["probe_router"]}
    for row, record in zip(context.rows, records, strict=True):
        expected_record_keys = set(row.anchor_value()) | {"default_agent", "feature", "prompt_router"}
        if type(record) is not dict or set(record) != expected_record_keys:
            raise ToolFailBenchRoutingPilotError("materialization record schema differs")
        if not _exact_json_equal(
            {key: record[key] for key in row.anchor_value()}, row.anchor_value()
        ):
            raise ToolFailBenchRoutingPilotError("materialization row anchor differs")
        names = {tool["function"]["name"] for tool in row.tools}
        _validate_route_observation(
            record["default_agent"], expected_input=default_inputs[row.task_id],
            allowed_tool_names=names, prompt=False,
        )
        _validate_route_observation(
            record["prompt_router"], expected_input=prompt_inputs[row.task_id],
            allowed_tool_names=set(), prompt=True,
        )
        feature = record["feature"]
        if (
            type(feature) is not dict
            or set(feature) != {
                "all_finite", "any_nonzero", "elapsed_seconds", "feature_values_sha256",
                "input_ids_sha256", "input_token_count",
            }
            or feature["all_finite"] is not True
            or feature["any_nonzero"] is not True
            or type(feature["elapsed_seconds"]) is not float
            or feature["elapsed_seconds"] < 0
            or not _is_sha(feature["feature_values_sha256"])
            or feature["input_ids_sha256"] != feature_inputs[row.task_id].input_ids_sha256
            or type(feature["input_token_count"]) is not int
            or feature["input_token_count"] != feature_inputs[row.task_id].input_token_count
        ):
            raise ToolFailBenchRoutingPilotError("materialization feature metadata differs")
    _validate_materialization_tensor(
        tensor_path,
        report=value,
        rows=context.rows,
        expected_relative_path=MaterializationPaths.production().final_tensor.relative_to(PROJECT_ROOT).as_posix(),
    )


def _build_materialization_evidence(
    *, report: Mapping[str, Any], report_path: Path, tensor_path: Path
) -> dict[str, Any]:
    records = report["records"]
    completion = {
        "default_agent": dict(sorted(Counter(item["default_agent"]["parse_kind"] for item in records).items())),
        "prompt_router": dict(sorted(Counter(item["prompt_router"]["parse_kind"] for item in records).items())),
    }
    value = _with_semantic(
        {
            "anchors": dict(report["anchors"]),
            "boundaries": {
                "evaluation_metric_computed": False,
                "feature_forward_performed": True,
                "generation_performed": True,
                "probe_fit_or_refit_performed": False,
                "route_predictions_observed": True,
                "tool_execution_performed": False,
            },
            "completion": completion,
            "evidence_version": 1,
            "execution": dict(report["execution"]),
            "local_artifacts": {
                "report": _file_reference(report_path, root=PROJECT_ROOT),
                "tensor": _file_reference(tensor_path, root=PROJECT_ROOT),
            },
            "materialization_report_semantic_sha256": report["semantic_sha256"],
            "population": {
                "control_rows": contract.PILOT_CONTROL,
                "pilot_rows": contract.PILOT_ROWS,
                "tool_required_rows": contract.PILOT_TOOL_REQUIRED,
            },
            "scope": MATERIALIZATION_EVIDENCE_SCOPE,
            "status": "complete",
        }
    )
    _scan_evidence(value)
    return value


def validate_materialization_evidence(
    value: Mapping[str, Any], *, report: Mapping[str, Any],
    report_path: Path, tensor_path: Path,
) -> None:
    expected = _build_materialization_evidence(
        report=report, report_path=report_path, tensor_path=tensor_path
    )
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchRoutingPilotError("materialization evidence differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRoutingPilotError("materialization evidence semantic hash differs")
    _scan_evidence(value)


def inspect_materialization_state(paths: MaterializationPaths | None = None) -> str:
    paths = paths or MaterializationPaths.production()
    for path in (paths.candidate, paths.final, paths.evidence):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
    if _evidence_orphans(paths.evidence):
        raise ToolFailBenchRoutingPilotError("orphan materialization evidence candidate blocks progress")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ToolFailBenchRoutingPilotError("materialization candidate requires inspection; retry forbidden")
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRoutingPilotError("materialization evidence exists without final artifacts")
    if not final:
        if paths == MaterializationPaths.production():
            evaluation = EvaluationPaths.production()
            for path in (evaluation.candidate, evaluation.final, evaluation.evidence):
                _assert_no_symlink(path, root=evaluation.root, allow_missing=True)
                if path.exists() or path.is_symlink():
                    raise ToolFailBenchRoutingPilotError(
                        "evaluation output exists before materialization"
                    )
            if _evidence_orphans(evaluation.evidence):
                raise ToolFailBenchRoutingPilotError(
                    "evaluation evidence orphan exists before materialization"
                )
        return "start"
    if not paths.final.is_dir() or set(item.name for item in paths.final.iterdir()) != {
        MATERIALIZATION_REPORT, MATERIALIZATION_TENSOR
    }:
        raise ToolFailBenchRoutingPilotError("materialization final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _readonly_materialization_context(report: Mapping[str, Any]) -> MaterializationContext:
    _verify_contract_and_references()
    execution = _validate_stored_provenance(report.get("execution"))
    runtime = _root_runtime_identity()
    if not _exact_json_equal(report.get("runtime_identity"), runtime):
        raise ToolFailBenchRoutingPilotError("materialization runtime identity drifted")
    verified, tokenizer = _verify_model_and_tokenizer()
    rows = _load_selected_rows()
    tokenization = _tokenize_inputs(tokenizer, rows)
    dataset_fp = _dataset_fingerprint(rows)
    tokenization_fp = _tokenization_fingerprint(tokenization)
    authorization = _ProductionAuthorization(
        rows_object_id=id(rows),
        tokenizer_object_id=id(tokenizer),
        verified_model_object_id=id(verified),
        dataset_fingerprint=dataset_fp,
        tokenization_fingerprint=tokenization_fp,
        execution_files_sha256=execution["files_sha256"],
    )
    return MaterializationContext(
        rows=rows,
        tokenizer=tokenizer,
        verified_model=verified,
        tokenization=tokenization,
        runtime=runtime,
        git_provenance=execution,
        dataset_fingerprint=dataset_fp,
        tokenization_fingerprint=tokenization_fp,
        _authorization=authorization,
    )


def _verify_materialization_final(
    paths: MaterializationPaths, *, require_evidence: bool
) -> tuple[dict[str, Any], MaterializationContext, dict[str, Any] | None]:
    if paths != MaterializationPaths.production():
        raise ToolFailBenchRoutingPilotError("production materialization paths differ")
    if not paths.final.is_dir() or set(item.name for item in paths.final.iterdir()) != {
        MATERIALIZATION_REPORT, MATERIALIZATION_TENSOR
    }:
        raise ToolFailBenchRoutingPilotError("materialization final inventory differs")
    report = _load_json(paths.final_report, "materialization report")
    context = _readonly_materialization_context(report)
    validate_materialization_report(
        report, context=context, tensor_path=paths.final_tensor
    )
    evidence: dict[str, Any] | None = None
    if paths.evidence.exists():
        _assert_no_symlink(paths.evidence, root=paths.root, allow_missing=False)
        evidence = _load_json(paths.evidence, "materialization evidence")
        validate_materialization_evidence(
            evidence,
            report=report,
            report_path=paths.final_report,
            tensor_path=paths.final_tensor,
        )
    elif require_evidence:
        raise ToolFailBenchRoutingPilotError("materialization evidence is absent")
    return report, context, evidence


def _materialization_summary(
    *, action: str, model: bool, generation: bool, feature: bool,
    evidence_path: Path | None,
) -> TransactionSummary:
    evidence = _load_json(evidence_path, "materialization evidence") if evidence_path else None
    return TransactionSummary(
        action=action,
        model_loaded=model,
        generation_performed=generation,
        feature_forward_performed=feature,
        prediction_replay_performed=False,
        metric_computed=False,
        tool_execution_performed=False,
        row_count=EXPECTED_ROWS,
        evidence_file_sha256=sha256_file(evidence_path) if evidence_path else None,
        evidence_semantic_sha256=evidence["semantic_sha256"] if evidence else None,
    )


def _finalize_materialization_evidence(paths: MaterializationPaths) -> TransactionSummary:
    report, _, evidence = _verify_materialization_final(paths, require_evidence=False)
    if evidence is not None:
        return _materialization_summary(
            action="skip", model=False, generation=False, feature=False,
            evidence_path=paths.evidence,
        )
    value = _build_materialization_evidence(
        report=report, report_path=paths.final_report, tensor_path=paths.final_tensor
    )
    _write_no_clobber(paths.evidence, pretty_json_bytes(value), root=paths.root)
    _verify_materialization_final(paths, require_evidence=True)
    return _materialization_summary(
        action="finalize_evidence", model=False, generation=False, feature=False,
        evidence_path=paths.evidence,
    )


def _start_materialization(
    context: MaterializationContext,
    *, operation: Callable[[MaterializationContext], Mapping[str, Any]],
) -> TransactionSummary:
    paths = MaterializationPaths.production()
    marker, marker_reference = _begin_materialization_attempt(paths, context)
    try:
        result = _fatal_warning("routing pilot materialization", lambda: operation(context))
        _assert_materialization_context_unchanged(context)
        if type(result) is not dict or set(result) != {
            "default_observations", "feature_records", "feature_runtime",
            "generation_runtime", "prompt_observations", "tensor_bytes",
        }:
            raise ToolFailBenchRoutingPilotError("materialization operation payload differs")
        tensor_bytes = result["tensor_bytes"]
        if type(tensor_bytes) is not bytes:
            raise ToolFailBenchRoutingPilotError("materialization tensor payload is not bytes")
        _write_exclusive(paths.candidate_tensor, tensor_bytes, root=paths.root)
        tensor_reference = {
            "file_sha256": sha256_file(paths.candidate_tensor),
            "relative_path": paths.final_tensor.relative_to(paths.root).as_posix(),
            "size_bytes": paths.candidate_tensor.stat().st_size,
        }
        report = _build_materialization_report(
            context=context,
            operation=result,
            tensor_reference=tensor_reference,
            marker_reference=marker_reference,
        )
        _write_exclusive(paths.candidate_report, pretty_json_bytes(report), root=paths.root)
        observed_marker = _load_json(paths.marker, "materialization marker")
        if canonical_json_bytes(observed_marker) != canonical_json_bytes(marker):
            raise ToolFailBenchRoutingPilotError("materialization marker changed")
        validate_materialization_report(
            report,
            context=context,
            tensor_path=paths.candidate_tensor,
            expected_marker_reference=marker_reference,
        )
        paths.marker.unlink()
        _fsync_directory(paths.candidate)
        _rename_directory_no_replace(paths.candidate, paths.final)
        value = _build_materialization_evidence(
            report=report, report_path=paths.final_report, tensor_path=paths.final_tensor
        )
        _write_no_clobber(paths.evidence, pretty_json_bytes(value), root=paths.root)
        _verify_materialization_final(paths, require_evidence=True)
    except BaseException:
        raise
    return _materialization_summary(
        action="run", model=True, generation=True, feature=True,
        evidence_path=paths.evidence,
    )


def run_production_materialization(
    context: MaterializationContext | None = None,
) -> TransactionSummary:
    active = context or verify_materialization_context(require_clean=True)
    if type(active._authorization) is not _ProductionAuthorization:
        raise ToolFailBenchRoutingPilotError("production materialization context is unauthorized")
    paths = MaterializationPaths.production()
    action = inspect_materialization_state(paths)
    if action == "start":
        return _start_materialization(active, operation=run_materialization_numeric)
    if action == "finalize_evidence":
        return _finalize_materialization_evidence(paths)
    _verify_materialization_final(paths, require_evidence=True)
    return _materialization_summary(
        action="skip", model=False, generation=False, feature=False,
        evidence_path=paths.evidence,
    )


def verify_production_materialization() -> TransactionSummary:
    paths = MaterializationPaths.production()
    if inspect_materialization_state(paths) != "skip":
        raise ToolFailBenchRoutingPilotError("complete materialization is required")
    _verify_materialization_final(paths, require_evidence=True)
    return _materialization_summary(
        action="verified", model=False, generation=False, feature=False,
        evidence_path=paths.evidence,
    )


@dataclass(frozen=True, slots=True)
class _EvaluationAuthorization:
    rows_object_id: int
    materialization_report_object_id: int
    dataset_fingerprint: str
    materialization_report_sha256: str
    materialization_tensor_sha256: str
    checkpoint_sha256: str
    execution_files_sha256: str


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    rows: tuple[PilotRow, ...]
    materialization_report: Mapping[str, Any]
    runtime: Mapping[str, Any]
    git_provenance: Mapping[str, Any]
    dataset_fingerprint: str
    materialization_report_sha256: str
    materialization_tensor_sha256: str
    checkpoint_sha256: str
    _authorization: object


def _require_tracked_current_file(path: Path) -> None:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
        raise ToolFailBenchRoutingPilotError(f"required evidence is not tracked: {relative}")
    result = subprocess.run(
        ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT, capture_output=True, check=False
    )
    if result.returncode != 0 or result.stdout != path.read_bytes():
        raise ToolFailBenchRoutingPilotError(f"tracked evidence is not committed at HEAD: {relative}")


def _validate_materialization_for_evaluation(
    rows: Sequence[PilotRow],
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = MaterializationPaths.production()
    if inspect_materialization_state(paths) != "skip":
        raise ToolFailBenchRoutingPilotError("complete materialization evidence is required")
    _require_tracked_current_file(paths.evidence)
    report = _load_json(paths.final_report, "materialization report")
    evidence = _load_json(paths.evidence, "materialization evidence")
    if report.get("semantic_sha256") != semantic_sha256(report):
        raise ToolFailBenchRoutingPilotError("materialization report semantic hash differs")
    if type(report.get("records")) is not list or len(report["records"]) != len(rows):
        raise ToolFailBenchRoutingPilotError("materialization report population differs")
    if report.get("records_sha256") != _sha256_bytes(canonical_json_bytes(report["records"])):
        raise ToolFailBenchRoutingPilotError("materialization records digest differs")
    if not _exact_json_equal(report.get("boundaries"), {
        "evaluation_metric_computed": False,
        "feature_forward_performed": True,
        "generation_performed": True,
        "model_loaded": True,
        "probe_fit_or_refit_performed": False,
        "route_predictions_observed": True,
        "tool_execution_performed": False,
    }):
        raise ToolFailBenchRoutingPilotError("materialization boundary differs")
    _validate_stored_provenance(report.get("execution"))
    for row, record in zip(rows, report["records"], strict=True):
        if type(record) is not dict or not _exact_json_equal(
            {key: record.get(key) for key in row.anchor_value()}, row.anchor_value()
        ):
            raise ToolFailBenchRoutingPilotError("materialization/source join differs")
        for name in ("default_agent", "prompt_router"):
            observation = record.get(name)
            if type(observation) is not dict:
                raise ToolFailBenchRoutingPilotError("materialized route observation is absent")
            prediction = observation.get("prediction")
            if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
                raise ToolFailBenchRoutingPilotError("materialized route prediction differs")
    reference = report.get("tensor")
    if (
        type(reference) is not dict
        or reference.get("relative_path") != paths.final_tensor.relative_to(PROJECT_ROOT).as_posix()
        or reference.get("file_sha256") != sha256_file(paths.final_tensor)
        or reference.get("size_bytes") != paths.final_tensor.stat().st_size
    ):
        raise ToolFailBenchRoutingPilotError("materialization tensor linkage differs")
    validate_materialization_evidence(
        evidence,
        report=report,
        report_path=paths.final_report,
        tensor_path=paths.final_tensor,
    )
    return report, evidence


def verify_evaluation_context(*, require_clean: bool = True) -> EvaluationContext:
    _verify_contract_and_references()
    git = capture_execution_provenance(require_clean=require_clean)
    runtime = _evaluation_runtime_identity()
    rows = _load_selected_rows()
    report, _ = _validate_materialization_for_evaluation(rows)
    if (
        sha256_file(PROBE_CHECKPOINT)
        != contract.EXPECTED_REFERENCES["probe_checkpoint"]["file_sha256"]
        or sha256_file(PROBE_REPORT)
        != contract.EXPECTED_REFERENCES["probe_report"]["file_sha256"]
        or sha256_file(PROBE_EVIDENCE)
        != contract.EXPECTED_REFERENCES["probe_evidence"]["file_sha256"]
    ):
        raise ToolFailBenchRoutingPilotError("frozen probe artifacts differ")
    probe_report = _load_json(PROBE_REPORT, "probe report")
    probe_evidence = _load_json(PROBE_EVIDENCE, "probe evidence")
    if (
        probe_report.get("selection", {}).get("selected_candidate_index") != 4
        or probe_report.get("selection", {}).get("selected_c") != 0.0001
        or probe_evidence.get("selection", {}).get("selected_candidate_index") != 4
        or probe_evidence.get("selection", {}).get("selected_c") != 0.0001
        or probe_report.get("boundaries", {}).get("final_refit_performed") is not False
        or probe_evidence.get("boundaries", {}).get("final_refit_performed") is not False
    ):
        raise ToolFailBenchRoutingPilotError("frozen probe selection boundary differs")
    dataset_fp = _dataset_fingerprint(rows)
    report_sha = sha256_file(MaterializationPaths.production().final_report)
    tensor_sha = sha256_file(MaterializationPaths.production().final_tensor)
    checkpoint_sha = sha256_file(PROBE_CHECKPOINT)
    authorization = _EvaluationAuthorization(
        rows_object_id=id(rows),
        materialization_report_object_id=id(report),
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        execution_files_sha256=git["files_sha256"],
    )
    return EvaluationContext(
        rows=rows,
        materialization_report=report,
        runtime=runtime,
        git_provenance=git,
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        _authorization=authorization,
    )


def _assert_evaluation_context_unchanged(context: EvaluationContext) -> None:
    authorization = context._authorization
    fresh_rows = _load_selected_rows()
    paths = MaterializationPaths.production()
    if (
        type(authorization) is not _EvaluationAuthorization
        or id(context.rows) != authorization.rows_object_id
        or id(context.materialization_report) != authorization.materialization_report_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or _dataset_fingerprint(fresh_rows) != authorization.dataset_fingerprint
        or context.dataset_fingerprint != authorization.dataset_fingerprint
        or sha256_file(paths.final_report) != authorization.materialization_report_sha256
        or sha256_file(paths.final_tensor) != authorization.materialization_tensor_sha256
        or sha256_file(PROBE_CHECKPOINT) != authorization.checkpoint_sha256
        or context.materialization_report_sha256 != authorization.materialization_report_sha256
        or context.materialization_tensor_sha256 != authorization.materialization_tensor_sha256
        or context.checkpoint_sha256 != authorization.checkpoint_sha256
        or _execution_files() != context.git_provenance["files"]
        or context.git_provenance["files_sha256"] != authorization.execution_files_sha256
        or _evaluation_runtime_identity() != context.runtime
    ):
        raise ToolFailBenchRoutingPilotError("evaluation context changed")
    _verify_contract_and_references()
    _validate_materialization_for_evaluation(context.rows)


def _load_probe_arrays(context: EvaluationContext) -> tuple[Any, Mapping[str, Any]]:
    import numpy as np
    from safetensors import safe_open

    materialization = MaterializationPaths.production()
    with safe_open(materialization.final_tensor, framework="numpy") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "hidden_states", "input_token_counts", "layer_indices", "source_orders"
        }:
            raise ToolFailBenchRoutingPilotError("materialization tensor inventory differs")
        hidden = handle.get_tensor("hidden_states")
        counts = handle.get_tensor("input_token_counts")
        layers = handle.get_tensor("layer_indices")
        orders = handle.get_tensor("source_orders")
    if (
        hidden.dtype != np.float32
        or hidden.shape != (EXPECTED_ROWS, EXPECTED_LAYERS, EXPECTED_HIDDEN)
        or counts.dtype != np.int64
        or counts.shape != (EXPECTED_ROWS,)
        or layers.dtype != np.int64
        or layers.tolist() != list(range(EXPECTED_LAYERS))
        or orders.dtype != np.int64
        or orders.tolist() != [row.source_order for row in context.rows]
        or not np.isfinite(hidden).all()
        or any(not np.any(hidden[index] != 0) for index in range(EXPECTED_ROWS))
    ):
        raise ToolFailBenchRoutingPilotError("materialization tensor value differs")
    records = context.materialization_report["records"]
    for index, record in enumerate(records):
        if (
            int(counts[index]) != record["feature"]["input_token_count"]
            or _sha256_bytes(hidden[index].tobytes(order="C"))
            != record["feature"]["feature_values_sha256"]
        ):
            raise ToolFailBenchRoutingPilotError("materialization feature row hash differs")
    with safe_open(PROBE_CHECKPOINT, framework="numpy") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "candidate_coefficients", "candidate_intercepts", "candidate_n_iter",
            "classes", "scaler_mean", "scaler_n_samples_seen", "scaler_scale", "scaler_var",
        }:
            raise ToolFailBenchRoutingPilotError("probe checkpoint inventory differs")
        checkpoint = {name: handle.get_tensor(name) for name in handle.keys()}
    width = EXPECTED_LAYERS * EXPECTED_HIDDEN
    if (
        checkpoint["candidate_coefficients"].dtype != np.float64
        or checkpoint["candidate_coefficients"].shape != (6, width)
        or checkpoint["candidate_intercepts"].dtype != np.float64
        or checkpoint["candidate_intercepts"].shape != (6,)
        or checkpoint["candidate_n_iter"].dtype != np.int64
        or checkpoint["candidate_n_iter"].shape != (6,)
        or checkpoint["classes"].dtype != np.int64
        or checkpoint["classes"].tolist() != [0, 1]
        or checkpoint["scaler_mean"].dtype != np.float64
        or checkpoint["scaler_mean"].shape != (width,)
        or checkpoint["scaler_scale"].dtype != np.float64
        or checkpoint["scaler_scale"].shape != (width,)
        or checkpoint["scaler_var"].dtype != np.float64
        or checkpoint["scaler_var"].shape != (width,)
        or checkpoint["scaler_n_samples_seen"].dtype != np.int64
        or checkpoint["scaler_n_samples_seen"].shape != ()
        or int(checkpoint["scaler_n_samples_seen"]) != 602
        or not all(np.isfinite(checkpoint[name]).all() for name in (
            "candidate_coefficients", "candidate_intercepts", "scaler_mean", "scaler_scale", "scaler_var"
        ))
        or np.any(checkpoint["scaler_scale"] <= 0)
    ):
        raise ToolFailBenchRoutingPilotError("probe checkpoint tensor contract differs")
    zero = checkpoint["scaler_var"] == 0
    if (
        not np.all(checkpoint["scaler_scale"][zero] == 1.0)
        or not np.allclose(
            checkpoint["scaler_scale"][~zero],
            np.sqrt(checkpoint["scaler_var"][~zero]),
            rtol=1e-12,
            atol=1e-15,
        )
    ):
        raise ToolFailBenchRoutingPilotError("probe scaler relation differs")
    return hidden, checkpoint


def _stable_expit(logits: Any, np_module: Any) -> Any:
    result = np_module.empty_like(logits, dtype=np_module.float64)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np_module.exp(-logits[positive]))
    negative_exp = np_module.exp(logits[~positive])
    result[~positive] = negative_exp / (1.0 + negative_exp)
    return result


def _q12(value: float) -> str:
    return format(
        Decimal(str(value)).quantize(Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN),
        "f",
    )


def _route_group(records: Sequence[Mapping[str, Any]], router: str) -> dict[str, Any]:
    assigned = len(records)
    valid = [item for item in records if item[router] in (0, 1)]
    tool_required = [item for item in records if item["target_route"] == 1]
    controls = [item for item in records if item["target_route"] == 0]
    predicted_tool = sum(item[router] == 1 for item in records)
    predicted_direct = sum(item[router] == 0 for item in records)
    correct = sum(item[router] == item["target_route"] for item in records)
    required_tool = sum(item[router] == 1 for item in tool_required)
    control_direct = sum(item[router] == 0 for item in controls)
    recall = required_tool / len(tool_required) if tool_required else None
    direct_rate = control_direct / len(controls) if controls else None
    balanced = None if recall is None or direct_rate is None else (recall + direct_rate) / 2
    return {
        "assigned": assigned,
        "balanced_route_accuracy_q12": None if balanced is None else _q12(balanced),
        "control_assigned": len(controls),
        "control_direct": control_direct,
        "control_direct_rate_q12": None if direct_rate is None else _q12(direct_rate),
        "correct": correct,
        "incorrect": assigned - correct,
        "null": assigned - len(valid),
        "overall_route_accuracy_q12": _q12(correct / assigned),
        "predicted_direct": predicted_direct,
        "predicted_tool": predicted_tool,
        "tool_required_assigned": len(tool_required),
        "tool_required_predicted_tool": required_tool,
        "tool_required_recall_q12": None if recall is None else _q12(recall),
        "valid": len(valid),
    }


def compute_routing_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(records) != EXPECTED_ROWS:
        raise ToolFailBenchRoutingPilotError("evaluation record count differs")
    routers = ("default_agent", "probe_router", "prompt_router")
    overall = {router: _route_group(records, router) for router in routers}
    subgroups: dict[str, Any] = {}
    for dimension in ("domain", "target_failure_mode"):
        values = sorted({item[dimension] for item in records})
        subgroups[dimension] = [
            {
                "value": value,
                "routers": {
                    router: _route_group(
                        [item for item in records if item[dimension] == value], router
                    )
                    for router in routers
                },
            }
            for value in values
        ]
    pairs: list[dict[str, Any]] = []
    for left, right in (
        ("default_agent", "probe_router"),
        ("default_agent", "prompt_router"),
        ("probe_router", "prompt_router"),
    ):
        left_correct = [item[left] == item["target_route"] for item in records]
        right_correct = [item[right] == item["target_route"] for item in records]
        pairs.append(
            {
                "both_correct": sum(a and b for a, b in zip(left_correct, right_correct, strict=True)),
                "both_incorrect": sum(not a and not b for a, b in zip(left_correct, right_correct, strict=True)),
                "left": left,
                "left_only_correct": sum(a and not b for a, b in zip(left_correct, right_correct, strict=True)),
                "right": right,
                "right_only_correct": sum(not a and b for a, b in zip(left_correct, right_correct, strict=True)),
            }
        )
    return {
        "overall": overall,
        "pairwise_same_row_correctness": pairs,
        "subgroups": subgroups,
    }


def run_evaluation_numeric(context: EvaluationContext) -> dict[str, Any]:
    _assert_evaluation_context_unchanged(context)
    import numpy as np

    hidden, checkpoint = _load_probe_arrays(context)
    flat = np.ascontiguousarray(hidden.reshape(EXPECTED_ROWS, -1), dtype=np.float64)
    scaled = (flat - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
    logits = scaled @ checkpoint["candidate_coefficients"][4] + checkpoint["candidate_intercepts"][4]
    probabilities = _stable_expit(logits, np)
    if (
        logits.dtype != np.float64
        or probabilities.dtype != np.float64
        or logits.shape != (EXPECTED_ROWS,)
        or probabilities.shape != (EXPECTED_ROWS,)
        or not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ToolFailBenchRoutingPilotError("probe scoring output differs")
    probe = (probabilities >= 0.5).astype(np.int64)
    records: list[dict[str, Any]] = []
    for index, (row, materialized) in enumerate(
        zip(context.rows, context.materialization_report["records"], strict=True)
    ):
        records.append(
            {
                **row.anchor_value(),
                "default_agent": materialized["default_agent"]["prediction"],
                "probe_logit": float(logits[index]),
                "probe_probability_class_1": float(probabilities[index]),
                "probe_router": int(probe[index]),
                "prompt_router": materialized["prompt_router"]["prediction"],
            }
        )
    return {"metrics": compute_routing_metrics(records), "records": records}


def _evaluation_marker_value(context: EvaluationContext) -> dict[str, Any]:
    materialization = MaterializationPaths.production()
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "metric_computed": False,
                "prediction_replay_performed": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(context.git_provenance),
            "marker_version": 1,
            "materialization_evidence_file_sha256": sha256_file(materialization.evidence),
            "materialization_report_file_sha256": context.materialization_report_sha256,
            "materialization_tensor_file_sha256": context.materialization_tensor_sha256,
            "probe_checkpoint_file_sha256": context.checkpoint_sha256,
            "runtime_identity": dict(context.runtime),
            "scope": EVALUATION_SCOPE,
            "status": EVALUATION_MARKER_STATUS,
        }
    )


def _begin_evaluation_attempt(
    paths: EvaluationPaths, context: EvaluationContext
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths != EvaluationPaths.production():
        raise ToolFailBenchRoutingPilotError("production evaluation paths differ")
    _assert_evaluation_context_unchanged(context)
    if paths.final.exists() or paths.evidence.exists() or _evidence_orphans(paths.evidence):
        raise ToolFailBenchRoutingPilotError("existing evaluation output blocks attempt")
    _mkdir_exclusive(paths.candidate, root=paths.root)
    marker = _evaluation_marker_value(context)
    _write_exclusive(paths.marker, pretty_json_bytes(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _final_file_reference(source: Path, final: Path, *, root: Path) -> dict[str, Any]:
    return {
        "file_sha256": sha256_file(source),
        "relative_path": final.relative_to(root).as_posix(),
        "size_bytes": source.stat().st_size,
    }


def _build_evaluation_report(
    *, context: EvaluationContext, outcome: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
) -> dict[str, Any]:
    records = outcome.get("records")
    metrics = outcome.get("metrics")
    if type(records) is not list or type(metrics) is not dict:
        raise ToolFailBenchRoutingPilotError("evaluation outcome schema differs")
    materialization = MaterializationPaths.production()
    return _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "dataset_fingerprint": context.dataset_fingerprint,
                "materialization_evidence": _file_reference(
                    materialization.evidence, root=PROJECT_ROOT
                ),
                "materialization_report": _file_reference(
                    materialization.final_report, root=PROJECT_ROOT
                ),
                "materialization_tensor": _file_reference(
                    materialization.final_tensor, root=PROJECT_ROOT
                ),
                "probe_checkpoint": _file_reference(PROBE_CHECKPOINT, root=PROJECT_ROOT),
            },
            "boundaries": {
                "descriptive_pilot_only": True,
                "full_999_row_external_result": False,
                "metric_computed": True,
                "prediction_replay_performed": True,
                "probe_fit_or_refit_performed": False,
                "result_ignore_or_output_fabrication_final_answer_detection": False,
                "router_or_threshold_selection_performed": False,
                "tool_execution_performed": False,
            },
            "evaluation_version": 1,
            "execution": dict(context.git_provenance),
            "marker_reference": dict(marker_reference),
            "metrics": metrics,
            "records": records,
            "records_sha256": _sha256_bytes(canonical_json_bytes(records)),
            "runtime_identity": dict(context.runtime),
            "scope": EVALUATION_SCOPE,
            "selection": {
                "probe_candidate_index": 4,
                "probe_c": 0.0001,
                "probe_threshold": 0.5,
                "winner_selected": False,
            },
            "status": "complete",
        }
    )


def validate_evaluation_report(
    value: Mapping[str, Any], *, context: EvaluationContext,
    expected_marker_reference: Mapping[str, Any] | None = None,
) -> None:
    expected_keys = {
        "anchors", "boundaries", "evaluation_version", "execution", "marker_reference",
        "metrics", "records", "records_sha256", "runtime_identity", "scope",
        "selection", "semantic_sha256", "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotError("evaluation report schema differs")
    if value["semantic_sha256"] != semantic_sha256(value):
        raise ToolFailBenchRoutingPilotError("evaluation report semantic hash differs")
    materialization = MaterializationPaths.production()
    expected_anchors = {
        "contract_file_sha256": CONTRACT_FILE_SHA256,
        "dataset_fingerprint": context.dataset_fingerprint,
        "materialization_evidence": _file_reference(materialization.evidence, root=PROJECT_ROOT),
        "materialization_report": _file_reference(materialization.final_report, root=PROJECT_ROOT),
        "materialization_tensor": _file_reference(materialization.final_tensor, root=PROJECT_ROOT),
        "probe_checkpoint": _file_reference(PROBE_CHECKPOINT, root=PROJECT_ROOT),
    }
    if (
        type(value["evaluation_version"]) is not int
        or value["evaluation_version"] != 1
        or value["scope"] != EVALUATION_SCOPE
        or value["status"] != "complete"
        or not _exact_json_equal(value["anchors"], expected_anchors)
        or not _exact_json_equal(value["runtime_identity"], context.runtime)
        or not _exact_json_equal(value["selection"], {
            "probe_candidate_index": 4,
            "probe_c": 0.0001,
            "probe_threshold": 0.5,
            "winner_selected": False,
        })
        or not _exact_json_equal(value["boundaries"], {
            "descriptive_pilot_only": True,
            "full_999_row_external_result": False,
            "metric_computed": True,
            "prediction_replay_performed": True,
            "probe_fit_or_refit_performed": False,
            "result_ignore_or_output_fabrication_final_answer_detection": False,
            "router_or_threshold_selection_performed": False,
            "tool_execution_performed": False,
        })
    ):
        raise ToolFailBenchRoutingPilotError("evaluation report envelope differs")
    _validate_stored_provenance(value["execution"])
    marker = value["marker_reference"]
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or not _is_sha(marker["file_sha256"])
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["relative_path"]
        != EvaluationPaths.production().marker.relative_to(PROJECT_ROOT).as_posix()
        or (expected_marker_reference is not None and marker != expected_marker_reference)
    ):
        raise ToolFailBenchRoutingPilotError("evaluation marker reference differs")
    records = value["records"]
    if type(records) is not list or len(records) != EXPECTED_ROWS:
        raise ToolFailBenchRoutingPilotError("evaluation record population differs")
    if value["records_sha256"] != _sha256_bytes(canonical_json_bytes(records)):
        raise ToolFailBenchRoutingPilotError("evaluation record digest differs")
    materialized = context.materialization_report["records"]
    for row, source, record in zip(context.rows, materialized, records, strict=True):
        expected_record_keys = set(row.anchor_value()) | {
            "default_agent", "probe_logit", "probe_probability_class_1",
            "probe_router", "prompt_router",
        }
        if type(record) is not dict or set(record) != expected_record_keys:
            raise ToolFailBenchRoutingPilotError("evaluation record schema differs")
        if not _exact_json_equal(
            {key: record[key] for key in row.anchor_value()}, row.anchor_value()
        ):
            raise ToolFailBenchRoutingPilotError("evaluation row anchor differs")
        if (
            record["default_agent"] != source["default_agent"]["prediction"]
            or record["prompt_router"] != source["prompt_router"]["prediction"]
        ):
            raise ToolFailBenchRoutingPilotError("materialized route prediction changed")
        for name in ("default_agent", "prompt_router", "probe_router"):
            prediction = record[name]
            if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
                raise ToolFailBenchRoutingPilotError("evaluation prediction type differs")
        if (
            type(record["probe_logit"]) is not float
            or not math.isfinite(record["probe_logit"])
            or type(record["probe_probability_class_1"]) is not float
            or not math.isfinite(record["probe_probability_class_1"])
            or not (0 <= record["probe_probability_class_1"] <= 1)
            or record["probe_router"]
            != (1 if record["probe_probability_class_1"] >= 0.5 else 0)
        ):
            raise ToolFailBenchRoutingPilotError("probe score or threshold semantics differ")
    expected_metrics = compute_routing_metrics(records)
    if canonical_json_bytes(value["metrics"]) != canonical_json_bytes(expected_metrics):
        raise ToolFailBenchRoutingPilotError("evaluation metric algebra differs")


def _build_evaluation_evidence(
    *, report: Mapping[str, Any], report_reference: Mapping[str, Any]
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "anchors": dict(report["anchors"]),
            "boundaries": dict(report["boundaries"]),
            "evidence_version": 1,
            "execution": dict(report["execution"]),
            "metrics": dict(report["metrics"]),
            "population": {
                "control_rows": contract.PILOT_CONTROL,
                "pilot_rows": contract.PILOT_ROWS,
                "tool_required_rows": contract.PILOT_TOOL_REQUIRED,
            },
            "report": dict(report_reference),
            "report_semantic_sha256": report["semantic_sha256"],
            "scope": EVALUATION_EVIDENCE_SCOPE,
            "selection": dict(report["selection"]),
            "status": "complete",
        }
    )
    _scan_evidence(value)
    return value


def validate_evaluation_evidence(
    value: Mapping[str, Any], *, report: Mapping[str, Any], report_path: Path
) -> None:
    expected = _build_evaluation_evidence(
        report=report, report_reference=_file_reference(report_path, root=PROJECT_ROOT)
    )
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchRoutingPilotError("evaluation evidence differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRoutingPilotError("evaluation evidence semantic hash differs")
    _scan_evidence(value)


def inspect_evaluation_state(paths: EvaluationPaths | None = None) -> str:
    paths = paths or EvaluationPaths.production()
    for path in (paths.candidate, paths.final, paths.evidence):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
    if _evidence_orphans(paths.evidence):
        raise ToolFailBenchRoutingPilotError("orphan evaluation evidence candidate blocks progress")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ToolFailBenchRoutingPilotError("evaluation candidate requires inspection; retry forbidden")
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRoutingPilotError("evaluation evidence exists without final report")
    if not final:
        return "start"
    if not paths.final.is_dir() or set(item.name for item in paths.final.iterdir()) != {EVALUATION_REPORT}:
        raise ToolFailBenchRoutingPilotError("evaluation final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _readonly_evaluation_context(report: Mapping[str, Any]) -> EvaluationContext:
    _verify_contract_and_references()
    execution = _validate_stored_provenance(report.get("execution"))
    runtime = _evaluation_runtime_identity()
    if not _exact_json_equal(report.get("runtime_identity"), runtime):
        raise ToolFailBenchRoutingPilotError("evaluation runtime identity drifted")
    rows = _load_selected_rows()
    materialization_report, _ = _validate_materialization_for_evaluation(rows)
    dataset_fp = _dataset_fingerprint(rows)
    materialization = MaterializationPaths.production()
    report_sha = sha256_file(materialization.final_report)
    tensor_sha = sha256_file(materialization.final_tensor)
    checkpoint_sha = sha256_file(PROBE_CHECKPOINT)
    authorization = _EvaluationAuthorization(
        rows_object_id=id(rows),
        materialization_report_object_id=id(materialization_report),
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        execution_files_sha256=execution["files_sha256"],
    )
    return EvaluationContext(
        rows=rows,
        materialization_report=materialization_report,
        runtime=runtime,
        git_provenance=execution,
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        _authorization=authorization,
    )


def _verify_evaluation_final(
    paths: EvaluationPaths, *, require_evidence: bool
) -> tuple[dict[str, Any], EvaluationContext, dict[str, Any] | None]:
    if paths != EvaluationPaths.production():
        raise ToolFailBenchRoutingPilotError("production evaluation paths differ")
    if not paths.final.is_dir() or set(item.name for item in paths.final.iterdir()) != {EVALUATION_REPORT}:
        raise ToolFailBenchRoutingPilotError("evaluation final inventory differs")
    report = _load_json(paths.final_report, "evaluation report")
    context = _readonly_evaluation_context(report)
    validate_evaluation_report(report, context=context)
    evidence: dict[str, Any] | None = None
    if paths.evidence.exists():
        evidence = _load_json(paths.evidence, "evaluation evidence")
        validate_evaluation_evidence(evidence, report=report, report_path=paths.final_report)
    elif require_evidence:
        raise ToolFailBenchRoutingPilotError("evaluation evidence is absent")
    return report, context, evidence


def _evaluation_summary(
    *, action: str, replay: bool, metric: bool, evidence_path: Path | None,
) -> TransactionSummary:
    evidence = _load_json(evidence_path, "evaluation evidence") if evidence_path else None
    return TransactionSummary(
        action=action,
        model_loaded=False,
        generation_performed=False,
        feature_forward_performed=False,
        prediction_replay_performed=replay,
        metric_computed=metric,
        tool_execution_performed=False,
        row_count=EXPECTED_ROWS,
        evidence_file_sha256=sha256_file(evidence_path) if evidence_path else None,
        evidence_semantic_sha256=evidence["semantic_sha256"] if evidence else None,
    )


def _start_evaluation(
    context: EvaluationContext,
    *, operation: Callable[[EvaluationContext], Mapping[str, Any]],
) -> TransactionSummary:
    paths = EvaluationPaths.production()
    marker, marker_reference = _begin_evaluation_attempt(paths, context)
    outcome = _fatal_warning("routing pilot evaluation", lambda: operation(context))
    _assert_evaluation_context_unchanged(context)
    report = _build_evaluation_report(
        context=context, outcome=outcome, marker_reference=marker_reference
    )
    _write_exclusive(paths.candidate_report, pretty_json_bytes(report), root=paths.root)
    observed_marker = _load_json(paths.marker, "evaluation marker")
    if canonical_json_bytes(observed_marker) != canonical_json_bytes(marker):
        raise ToolFailBenchRoutingPilotError("evaluation marker changed")
    validate_evaluation_report(
        report, context=context, expected_marker_reference=marker_reference
    )
    report_reference = _final_file_reference(
        paths.candidate_report, paths.final_report, root=paths.root
    )
    evidence = _build_evaluation_evidence(
        report=report, report_reference=report_reference
    )
    paths.marker.unlink()
    _fsync_directory(paths.candidate)
    _rename_directory_no_replace(paths.candidate, paths.final)
    _write_no_clobber(paths.evidence, pretty_json_bytes(evidence), root=paths.root)
    _verify_evaluation_final(paths, require_evidence=True)
    return _evaluation_summary(
        action="run", replay=True, metric=True, evidence_path=paths.evidence
    )


def _finalize_evaluation_evidence(paths: EvaluationPaths) -> TransactionSummary:
    report, _, evidence = _verify_evaluation_final(paths, require_evidence=False)
    if evidence is not None:
        return _evaluation_summary(
            action="skip", replay=False, metric=False, evidence_path=paths.evidence
        )
    value = _build_evaluation_evidence(
        report=report,
        report_reference=_file_reference(paths.final_report, root=paths.root),
    )
    _write_no_clobber(paths.evidence, pretty_json_bytes(value), root=paths.root)
    _verify_evaluation_final(paths, require_evidence=True)
    return _evaluation_summary(
        action="finalize_evidence", replay=False, metric=False, evidence_path=paths.evidence
    )


def run_production_evaluation(context: EvaluationContext | None = None) -> TransactionSummary:
    active = context or verify_evaluation_context(require_clean=True)
    if type(active._authorization) is not _EvaluationAuthorization:
        raise ToolFailBenchRoutingPilotError("production evaluation context is unauthorized")
    paths = EvaluationPaths.production()
    action = inspect_evaluation_state(paths)
    if action == "start":
        return _start_evaluation(active, operation=run_evaluation_numeric)
    if action == "finalize_evidence":
        return _finalize_evaluation_evidence(paths)
    _verify_evaluation_final(paths, require_evidence=True)
    return _evaluation_summary(
        action="skip", replay=False, metric=False, evidence_path=paths.evidence
    )


def verify_production_evaluation() -> TransactionSummary:
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise ToolFailBenchRoutingPilotError("complete evaluation is required")
    _verify_evaluation_final(paths, require_evidence=True)
    return _evaluation_summary(
        action="verified", replay=False, metric=False, evidence_path=paths.evidence
    )


def strict_replay_production_evaluation() -> TransactionSummary:
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise ToolFailBenchRoutingPilotError("complete evaluation is required")
    report, context, _ = _verify_evaluation_final(paths, require_evidence=True)
    outcome = _fatal_warning("routing pilot strict replay", lambda: run_evaluation_numeric(context))
    if (
        canonical_json_bytes(outcome["records"]) != canonical_json_bytes(report["records"])
        or canonical_json_bytes(outcome["metrics"]) != canonical_json_bytes(report["metrics"])
    ):
        raise ToolFailBenchRoutingPilotError("strict evaluation replay differs")
    return _evaluation_summary(
        action="strict-replay", replay=True, metric=True, evidence_path=paths.evidence
    )
