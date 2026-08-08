"""Fixed official-test materialization and evaluation state machine.

The module deliberately keeps production paths and scientific choices fixed.
The materialization CLI runs in the root project environment; the evaluation
CLI runs in ``environments/probe_v2``.  Numeric imports are lazy so structural
verification never imports Torch, NumPy, scikit-learn, or Safetensors.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import ctypes
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "fb8ffa61a9938a0a117b7ec6f55bcccefdf2446d"
PREREGISTRATION_TREE = "11bc11c5173bd803cdb4a2362061f8523b28a36d"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop_official_test_evaluation.v1.json"
)
CONTRACT_SHA256 = "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b"
RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_probe_official_test.py",
    "scripts/evaluate_probe_official_test.py",
    "src/agent_tool_reliability/evaluation/probe_official_test.py",
)

SOURCE_REPO_ID = "cesun/When2Tool"
SOURCE_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
SOURCE_FILE = "single_hop/test-00000-of-00001.parquet"
EXPECTED_ROW_COUNT = 2_250
EXPECTED_ENVIRONMENTS = (
    "CalculatorEnv",
    "CodeExecutorEnv",
    "CountingEnv",
    "DateTimeEnv",
    "DecodingEnv",
    "GameRuleEnv",
    "HashEnv",
    "HistoricalYearEnv",
    "ListManipulationEnv",
    "MatrixEnv",
    "PrimeEnv",
    "RegexMatchEnv",
    "RetrieverEnv",
    "ScheduleEnv",
    "StatisticsEnv",
)
DIFFICULTIES = ("easy", "medium", "hard")
CATEGORY_ENVIRONMENTS = {
    "computational_scale": frozenset(
        {"CalculatorEnv", "StatisticsEnv", "CountingEnv", "MatrixEnv", "PrimeEnv"}
    ),
    "knowledge_boundaries": frozenset(
        {"RetrieverEnv", "HistoricalYearEnv", "GameRuleEnv", "HashEnv", "DecodingEnv"}
    ),
    "execution_reliability": frozenset(
        {"ListManipulationEnv", "DateTimeEnv", "CodeExecutorEnv", "ScheduleEnv", "RegexMatchEnv"}
    ),
}
ROWS_PER_SHARD = 20
FEATURE_SHAPE = (29, 2_048)
SELECTED_CANDIDATE_INDEX = 4
SELECTED_C = 0.0001
CLASSIFICATION_THRESHOLD = 0.5

SOURCE_MANIFEST_RELATIVE_PATH = (
    "data/manifests/when2tool_single_hop_official_test_source.v1.json"
)
SOURCE_INDEX_RELATIVE_PATH = (
    "data/processed/when2tool_single_hop_official_test_index.v1.json"
)
LOCAL_ROOT_RELATIVE_PATH = "experiments/local/phase1h/qwen3_1_7b/official_test_v1"
EVIDENCE_RELATIVE_PATHS = {
    "preflight": "experiments/manifests/phase1h_qwen3_1_7b_official_test_preflight.v1.json",
    "labels": "experiments/manifests/phase1h_qwen3_1_7b_official_test_labels.v1.json",
    "features": "experiments/manifests/phase1h_qwen3_1_7b_official_test_features.v1.json",
    "readiness": "experiments/manifests/phase1h_qwen3_1_7b_official_test_readiness.v1.json",
    "evaluation": "experiments/manifests/phase1h_qwen3_1_7b_official_test_evaluation.v1.json",
}
BASELINE_CHECKPOINT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors"
)
BASELINE_CHECKPOINT_SHA256 = (
    "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b"
)
PROBE_V2_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json"
)
PROBE_V2_REPORT_SHA256 = (
    "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2"
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_Q12 = Decimal("0.000000000001")
_RAW_TRACKED_KEYS = frozenset(
    {
        "answer", "answers", "coefficient", "coefficients", "decoded_output",
        "feature_values", "hidden_states", "hidden_values", "input_ids",
        "instruction", "instructions", "intercept", "intercepts", "label",
        "labels", "logits", "messages", "observations", "predictions",
        "probabilities", "prompt", "prompts", "records", "scaler_mean",
        "scaler_scale", "scaler_var", "task_id", "task_ids", "token_ids",
    }
)


class ProbeOfficialTestError(RuntimeError):
    """The fixed official-test execution or persisted state is invalid."""


@dataclass(frozen=True, slots=True)
class OfficialTestPaths:
    project_root: Path
    source_manifest: Path
    source_index: Path
    local_root: Path
    preflight_final: Path
    labels_root: Path
    features_root: Path
    readiness_final: Path
    evaluation_final: Path
    evidence: Mapping[str, Path]

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "OfficialTestPaths":
        root = project_root.absolute()
        local = root / LOCAL_ROOT_RELATIVE_PATH
        return cls(
            project_root=root,
            source_manifest=root / SOURCE_MANIFEST_RELATIVE_PATH,
            source_index=root / SOURCE_INDEX_RELATIVE_PATH,
            local_root=local,
            preflight_final=local / "preflight",
            labels_root=local / "labels",
            features_root=local / "features",
            readiness_final=local / "readiness",
            evaluation_final=local / "evaluation",
            evidence={name: root / relative for name, relative in EVIDENCE_RELATIVE_PATHS.items()},
        )

    @classmethod
    def synthetic(cls, project_root: Path) -> "OfficialTestPaths":
        root = project_root.absolute()
        local = root / "local"
        return cls(
            project_root=root,
            source_manifest=root / "tracked/source.json",
            source_index=root / "ignored/source-index.json",
            local_root=local,
            preflight_final=local / "preflight",
            labels_root=local / "labels",
            features_root=local / "features",
            readiness_final=local / "readiness",
            evaluation_final=local / "evaluation",
            evidence={name: root / f"tracked/{name}.json" for name in EVIDENCE_RELATIVE_PATHS},
        )


@dataclass(frozen=True, slots=True)
class SourceRow:
    source_position: int
    task_id: int
    category: str
    environment: str
    difficulty: str
    source_semantic_sha256: str

    def to_json_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "source_position": self.source_position,
            "source_semantic_sha256": self.source_semantic_sha256,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class OfficialShard:
    shard_id: str
    category: str
    environment: str
    difficulty: str
    rows: tuple[SourceRow, ...]
    rows_sha256: str

    def to_json_value(self, *, include_ids: bool) -> dict[str, Any]:
        value: dict[str, Any] = {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "row_count": len(self.rows),
            "rows_sha256": self.rows_sha256,
            "shard_id": self.shard_id,
        }
        if include_ids:
            value["task_ids"] = [row.task_id for row in self.rows]
        return value


@dataclass(frozen=True, slots=True)
class OfficialPlan:
    rows: tuple[SourceRow, ...]
    shards: tuple[OfficialShard, ...]
    source_rows_sha256: str
    plan_sha256: str

    def to_json_value(self, *, include_rows: bool) -> dict[str, Any]:
        value: dict[str, Any] = {
            "plan_sha256": self.plan_sha256,
            "row_count": len(self.rows),
            "shard_count": len(self.shards),
            "shards": [item.to_json_value(include_ids=include_rows) for item in self.shards],
            "source_rows_sha256": self.source_rows_sha256,
        }
        if include_rows:
            value["rows"] = [row.to_json_value() for row in self.rows]
        return value


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    contract: Mapping[str, Any]
    git: Mapping[str, Any]
    files_sha256: str


def canonical_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _require_exact_json(value: Any, expected: Any, label: str) -> None:
    """Compare JSON values without Python's bool/int equality aliases."""

    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ProbeOfficialTestError(f"{label} differs")


def _assert_json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ProbeOfficialTestError(f"non-finite JSON float at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ProbeOfficialTestError(f"non-string JSON key at {path}")
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise ProbeOfficialTestError(f"unsupported JSON type at {path}: {type(value).__name__}")


def sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes({k: v for k, v in value.items() if k != "semantic_sha256"}))


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeOfficialTestError(f"{label} must be lowercase SHA-256")
    return value


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _require_regular_file(path, label)
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"non-finite constant: {value}")

    try:
        value = json.loads(
            path.read_bytes(),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ProbeOfficialTestError(f"invalid JSON in {label}") from error
    if type(value) is not dict:
        raise ProbeOfficialTestError(f"{label} must be an object")
    _assert_json_safe(value)
    if value.get("semantic_sha256") is not None:
        _require_sha256(value["semantic_sha256"], f"{label} semantic hash")
        if semantic_sha256(value) != value["semantic_sha256"]:
            raise ProbeOfficialTestError(f"{label} semantic hash differs")
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ProbeOfficialTestError(f"{label} escapes the project root") from error
    current = root
    if current.is_symlink():
        raise ProbeOfficialTestError("project root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeOfficialTestError(f"{label} contains a symlink component")


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ProbeOfficialTestError(f"{label} is missing or not a regular file")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise ProbeOfficialTestError(f"refusing to overwrite existing path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _publish_file_no_clobber(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise ProbeOfficialTestError(f"competing destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise ProbeOfficialTestError(f"competing destination exists: {destination}") from error
    _fsync_directory(destination.parent)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform != "darwin":
        if destination.exists() or destination.is_symlink():
            raise ProbeOfficialTestError(f"competing final directory exists: {destination}")
        os.rename(source, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists():
            raise ProbeOfficialTestError(f"competing final directory exists: {destination}")
        raise ProbeOfficialTestError(f"exclusive directory rename failed: errno={number}")


def _file_reference(path: Path, root: Path, *, semantic: str | None = None) -> dict[str, Any]:
    _require_regular_file(path, "referenced artifact")
    _assert_below(root, path, "referenced artifact")
    value: dict[str, Any] = {
        "file_sha256": sha256_file(path),
        "relative_path": path.absolute().relative_to(root.absolute()).as_posix(),
        "size_bytes": path.stat().st_size,
    }
    if semantic is not None:
        value["semantic_sha256"] = _require_sha256(semantic, "artifact semantic hash")
    return value


def _relocated_file_reference(
    source: Path,
    destination: Path,
    root: Path,
    *,
    semantic: str | None = None,
) -> dict[str, Any]:
    """Hash candidate bytes while recording their immutable final leaf."""

    value = _file_reference(source, root, semantic=semantic)
    _assert_below(root, destination, "relocated artifact")
    value["relative_path"] = destination.absolute().relative_to(root.absolute()).as_posix()
    return value


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower().replace("-", "_") in _RAW_TRACKED_KEYS:
                raise ProbeOfficialTestError(f"tracked raw/per-row key forbidden at {path}.{key}")
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _validate_execution_record(value: Any, root: Path) -> None:
    if type(value) is not dict:
        raise ProbeOfficialTestError("stored execution record must be an object")
    if root.absolute() != PROJECT_ROOT.absolute():
        return
    expected_keys = {
        "execution_commit", "execution_tree", "preregistration_commit",
        "preregistration_tree", "runner_files", "runner_files_sha256",
        "tracked_worktree_clean_before_attempt",
    }
    if set(value) != expected_keys or value["preregistration_commit"] != PREREGISTRATION_COMMIT or value["preregistration_tree"] != PREREGISTRATION_TREE or value["tracked_worktree_clean_before_attempt"] is not True:
        raise ProbeOfficialTestError("stored execution provenance schema differs")
    commit = value["execution_commit"]
    tree = value["execution_tree"]
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None or type(tree) is not str or re.fullmatch(r"[0-9a-f]{40}", tree) is None:
        raise ProbeOfficialTestError("stored execution Git identity differs")
    if _git(PROJECT_ROOT, "rev-parse", f"{commit}^{{tree}}") != tree:
        raise ProbeOfficialTestError("stored execution tree differs")
    current = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, current],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    ).returncode != 0:
        raise ProbeOfficialTestError("stored execution commit is not current ancestry")
    expected_files = {
        relative: _file_reference(PROJECT_ROOT / relative, PROJECT_ROOT)
        for relative in RUNNER_RELATIVE_PATHS
    }
    if value["runner_files"] != expected_files or value["runner_files_sha256"] != sha256_bytes(canonical_json_bytes(expected_files)):
        raise ProbeOfficialTestError("stored execution runner files differ")


def _git(root: Path, *args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=root, text=True, capture_output=True, check=False, timeout=30
    )
    if check and completed.returncode != 0:
        raise ProbeOfficialTestError(f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def capture_execution_context(*, require_clean: bool = True) -> ExecutionContext:
    from agent_tool_reliability.evaluation.probe_official_test_contract import (
        verify_official_test_contract,
    )

    summary = verify_official_test_contract()
    if summary.file_sha256 != CONTRACT_SHA256:
        raise ProbeOfficialTestError("official-test contract hash differs")
    contract = _load_json(PROJECT_ROOT / CONTRACT_RELATIVE_PATH, "official-test contract")
    head = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    tree = _git(PROJECT_ROOT, "rev-parse", "HEAD^{tree}")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0 or head == PREREGISTRATION_COMMIT:
        raise ProbeOfficialTestError("runner commit must be a descendant of preregistration")
    if _git(PROJECT_ROOT, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise ProbeOfficialTestError("preregistration tree differs")
    if require_clean and _git(PROJECT_ROOT, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ProbeOfficialTestError("production execution requires a clean worktree")
    files: dict[str, Any] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_below(PROJECT_ROOT, path, f"runner {relative}")
        _require_regular_file(path, f"runner {relative}")
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        ).returncode == 0:
            raise ProbeOfficialTestError("runner path unexpectedly existed in preregistration")
        if subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        ).returncode != 0:
            raise ProbeOfficialTestError(f"runner path is not tracked: {relative}")
        files[relative] = _file_reference(path, PROJECT_ROOT)
    files_sha = sha256_bytes(canonical_json_bytes(files))
    return ExecutionContext(
        contract=contract,
        git={
            "execution_commit": head,
            "execution_tree": tree,
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "preregistration_tree": PREREGISTRATION_TREE,
            "runner_files": files,
            "runner_files_sha256": files_sha,
            "tracked_worktree_clean_before_attempt": require_clean,
        },
        files_sha256=files_sha,
    )


def assert_execution_context_current(context: ExecutionContext, *, require_clean: bool) -> None:
    current = capture_execution_context(require_clean=require_clean)
    if current.files_sha256 != context.files_sha256:
        raise ProbeOfficialTestError("runner implementation changed during execution")
    stored = context.git
    if stored["execution_commit"] != current.git["execution_commit"]:
        raise ProbeOfficialTestError("Git commit changed during execution")


def require_committed_file(path: Path, *, context: ExecutionContext) -> None:
    """Require an evidence file to be present in the clean execution commit."""

    _assert_below(PROJECT_ROOT, path, "committed evidence")
    relative = path.absolute().relative_to(PROJECT_ROOT.absolute()).as_posix()
    if subprocess.run(
        ["git", "cat-file", "-e", f"{context.git['execution_commit']}:{relative}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    ).returncode != 0:
        raise ProbeOfficialTestError(
            f"required evidence must be committed before the next stage: {relative}"
        )
    completed = subprocess.run(
        ["git", "show", f"{context.git['execution_commit']}:{relative}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        raise ProbeOfficialTestError(f"committed evidence cannot be read: {relative}")
    committed = completed.stdout
    if committed != path.read_bytes():
        raise ProbeOfficialTestError(f"committed evidence bytes differ: {relative}")


def validate_paths(paths: OfficialTestPaths, *, production: bool) -> None:
    if production:
        expected = OfficialTestPaths.production()
        if canonical_json_bytes(_paths_value(paths)) != canonical_json_bytes(_paths_value(expected)):
            raise ProbeOfficialTestError("production official-test paths differ")
    elif paths.project_root == PROJECT_ROOT or PROJECT_ROOT in paths.project_root.parents:
        raise ProbeOfficialTestError("synthetic paths cannot overlap the production repository")
    for path in _all_paths(paths):
        _assert_below(paths.project_root, path, "official-test path")


def _paths_value(paths: OfficialTestPaths) -> dict[str, Any]:
    return {
        "root": str(paths.project_root),
        "source_manifest": str(paths.source_manifest),
        "source_index": str(paths.source_index),
        "local_root": str(paths.local_root),
        "preflight_final": str(paths.preflight_final),
        "labels_root": str(paths.labels_root),
        "features_root": str(paths.features_root),
        "readiness_final": str(paths.readiness_final),
        "evaluation_final": str(paths.evaluation_final),
        "evidence": {k: str(v) for k, v in sorted(paths.evidence.items())},
    }


def _all_paths(paths: OfficialTestPaths) -> tuple[Path, ...]:
    return (
        paths.source_manifest, paths.source_index, paths.local_root,
        paths.preflight_final, paths.labels_root, paths.features_root,
        paths.readiness_final, paths.evaluation_final, *paths.evidence.values(),
    )


def _category(environment: str) -> str:
    found = [name for name, members in CATEGORY_ENVIRONMENTS.items() if environment in members]
    if len(found) != 1:
        raise ProbeOfficialTestError(f"unknown or multiply assigned environment: {environment}")
    return found[0]


def build_source_index(tasks: Sequence[Any], *, source_reference: Mapping[str, Any]) -> dict[str, Any]:
    """Build the local raw source index without reordering source rows."""

    from agent_tool_reliability.datasets.when2tool import task_sha256, validate_source_tasks

    validate_source_tasks(tasks, expected_rows=EXPECTED_ROW_COUNT)
    environments = tuple(sorted({task.env_name for task in tasks}))
    if environments != EXPECTED_ENVIRONMENTS:
        raise ProbeOfficialTestError("official-test environment inventory differs")
    rows = []
    for position, task in enumerate(tasks):
        rows.append(
            {
                "category": _category(task.env_name),
                "source_position": position,
                "source_semantic_sha256": task_sha256(task),
                "task": task.to_json_value(),
            }
        )
    value = {
        "index_version": 1,
        "scope": "when2tool-single-hop-official-test-index-v1",
        "source": dict(source_reference),
        "rows": rows,
        "summary": {
            "environment_count": len(environments),
            "row_count": len(rows),
            "source_order_rows_sha256": sha256_bytes(
                canonical_json_bytes([item["task"] for item in rows])
            ),
        },
    }
    return with_semantic(value)


def _task_from_value(value: Any) -> Any:
    from agent_tool_reliability.datasets.when2tool import When2ToolTask

    expected = {"answer", "difficulty", "env_name", "id", "instruction", "multi_step", "parameters", "steps", "tags", "tools"}
    if type(value) is not dict or set(value) != expected:
        raise ProbeOfficialTestError("indexed task schema differs")
    if type(value["id"]) is not int or type(value["multi_step"]) is not bool:
        raise ProbeOfficialTestError("indexed task scalar types differ")
    if (
        value["multi_step"] is not False
        or value["difficulty"] not in DIFFICULTIES
        or value["env_name"] not in EXPECTED_ENVIRONMENTS
        or type(value["instruction"]) is not str
        or not value["instruction"]
        or type(value["answer"]) is not str
        or not value["answer"]
        or type(value["tools"]) is not list
        or not all(type(item) is str for item in value["tools"])
        or type(value["parameters"]) is not dict
        or type(value["steps"]) is not list
        or type(value["tags"]) is not list
        or not all(type(item) is str for item in value["tags"])
    ):
        raise ProbeOfficialTestError("indexed task value types differ")
    return When2ToolTask(
        id=value["id"], difficulty=value["difficulty"], multi_step=value["multi_step"],
        instruction=value["instruction"], env_name=value["env_name"],
        tools=tuple(value["tools"]), parameters=dict(value["parameters"]),
        answer=value["answer"], steps=tuple(value["steps"]), tags=tuple(value["tags"]),
    )


def load_source_index(paths: OfficialTestPaths) -> tuple[tuple[Any, ...], OfficialPlan, dict[str, Any]]:
    value = _load_json(paths.source_index, "official-test source index")
    if value.get("scope") != "when2tool-single-hop-official-test-index-v1" or value.get("index_version") != 1:
        raise ProbeOfficialTestError("official-test source index envelope differs")
    raw_rows = value.get("rows")
    if type(raw_rows) is not list or len(raw_rows) != EXPECTED_ROW_COUNT:
        raise ProbeOfficialTestError("official-test source index row count differs")
    tasks = tuple(_task_from_value(item.get("task")) for item in raw_rows)
    from agent_tool_reliability.datasets.when2tool import task_sha256, validate_source_tasks
    validate_source_tasks(tasks, expected_rows=EXPECTED_ROW_COUNT)
    for position, (item, task) in enumerate(zip(raw_rows, tasks, strict=True)):
        if type(item) is not dict or set(item) != {"category", "source_position", "source_semantic_sha256", "task"}:
            raise ProbeOfficialTestError("official-test indexed row schema differs")
        if item["source_position"] != position or type(item["source_position"]) is not int:
            raise ProbeOfficialTestError("official-test source position differs")
        if item["category"] != _category(task.env_name) or item["source_semantic_sha256"] != task_sha256(task):
            raise ProbeOfficialTestError("official-test indexed row binding differs")
    plan = build_plan(tasks)
    if value["summary"] != {
        "environment_count": 15,
        "row_count": EXPECTED_ROW_COUNT,
        "source_order_rows_sha256": sha256_bytes(canonical_json_bytes([task.to_json_value() for task in tasks])),
    }:
        raise ProbeOfficialTestError("official-test source index summary differs")
    return tasks, plan, value


def build_plan(tasks: Sequence[Any]) -> OfficialPlan:
    from agent_tool_reliability.datasets.when2tool import task_sha256, validate_source_tasks

    validate_source_tasks(tasks, expected_rows=EXPECTED_ROW_COUNT)
    source_rows = tuple(
        SourceRow(
            source_position=position,
            task_id=task.id,
            category=_category(task.env_name),
            environment=task.env_name,
            difficulty=task.difficulty,
            source_semantic_sha256=task_sha256(task),
        )
        for position, task in enumerate(tasks)
    )
    grouped: dict[tuple[str, str, str], list[SourceRow]] = defaultdict(list)
    for row in source_rows:
        grouped[(row.category, row.environment, row.difficulty)].append(row)
    expected_groups = {
        (_category(environment), environment, difficulty)
        for environment in EXPECTED_ENVIRONMENTS for difficulty in DIFFICULTIES
    }
    if set(grouped) != expected_groups:
        raise ProbeOfficialTestError("official-test group inventory differs")
    shards: list[OfficialShard] = []
    plan_rows: list[SourceRow] = []
    for key in sorted(grouped):
        rows = tuple(sorted(grouped[key], key=lambda row: row.source_position))
        for index in range(0, len(rows), ROWS_PER_SHARD):
            current = rows[index:index + ROWS_PER_SHARD]
            shard_number = index // ROWS_PER_SHARD
            shard_id = f"{key[0]}__{key[1]}__{key[2]}__{shard_number:03d}"
            rows_hash = sha256_bytes(canonical_json_bytes([row.to_json_value() for row in current]))
            shards.append(OfficialShard(shard_id, key[0], key[1], key[2], current, rows_hash))
            plan_rows.extend(current)
    if len(plan_rows) != EXPECTED_ROW_COUNT or len({row.task_id for row in plan_rows}) != EXPECTED_ROW_COUNT:
        raise ProbeOfficialTestError("official-test shards do not partition rows")
    source_hash = sha256_bytes(canonical_json_bytes([task.to_json_value() for task in tasks]))
    payload = {
        "row_count": len(plan_rows),
        "shards": [item.to_json_value(include_ids=True) for item in shards],
        "source_rows_sha256": source_hash,
    }
    return OfficialPlan(tuple(plan_rows), tuple(shards), source_hash, sha256_bytes(canonical_json_bytes(payload)))


def _stage_candidate(final: Path) -> Path:
    return final.parent / f".{final.name}.candidate"


def _attempt_value(stage: str, execution: ExecutionContext, context_sha256: str) -> dict[str, Any]:
    return with_semantic(
        {
            "attempt_version": 1,
            "automatic_retry_after_marker": False,
            "context_sha256": _require_sha256(context_sha256, "attempt context hash"),
            "execution": dict(execution.git),
            "stage": stage,
            "status": "attempt-armed",
        }
    )


def _begin_candidate(final: Path, stage: str, execution: ExecutionContext, context_sha256: str) -> tuple[Path, dict[str, Any]]:
    candidate = _stage_candidate(final)
    if candidate.exists() or candidate.is_symlink():
        raise ProbeOfficialTestError(f"orphan {stage} candidate requires inspection")
    if final.exists() or final.is_symlink():
        raise ProbeOfficialTestError(f"existing {stage} final requires verification")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(candidate)
    _fsync_directory(candidate.parent)
    marker = _attempt_value(stage, execution, context_sha256)
    _write_exclusive(candidate / "attempt.v1.json", pretty_json_bytes(marker))
    return candidate, marker


def _finish_candidate(
    candidate: Path,
    final: Path,
    verifier: Callable[[Path], Any],
    *,
    expected_marker: Mapping[str, Any],
) -> None:
    verifier(candidate)
    marker = candidate / "attempt.v1.json"
    _require_regular_file(marker, "attempt marker")
    if canonical_json_bytes(_load_json(marker, "attempt marker")) != canonical_json_bytes(expected_marker):
        raise ProbeOfficialTestError("attempt marker changed during execution")
    marker.unlink()
    _fsync_directory(candidate)
    verifier(candidate)
    _rename_directory_no_replace(candidate, final)
    _fsync_directory(final.parent)


def _write_tracked_evidence(path: Path, value: Mapping[str, Any], root: Path) -> None:
    _walk_raw_free(value)
    payload = pretty_json_bytes(value)
    candidate = path.parent / f".{path.name}.candidate"
    _assert_below(root, path, "tracked evidence")
    _assert_below(root, candidate, "tracked evidence candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ProbeOfficialTestError("orphan tracked evidence candidate exists")
    if path.exists() or path.is_symlink():
        raise ProbeOfficialTestError("tracked evidence already exists")
    _write_exclusive(candidate, payload)
    loaded = _load_json(candidate, "tracked evidence candidate")
    if canonical_json_bytes(loaded) != canonical_json_bytes(value):
        raise ProbeOfficialTestError("tracked evidence candidate differs")
    _publish_file_no_clobber(candidate, path)
    candidate.unlink()
    _fsync_directory(path.parent)


def _reject_evidence_orphan(path: Path) -> None:
    candidate = path.parent / f".{path.name}.candidate"
    if candidate.exists() or candidate.is_symlink():
        raise ProbeOfficialTestError(
            f"orphan tracked evidence candidate requires inspection: {candidate}"
        )


def _validate_envelope(value: Mapping[str, Any], *, scope: str, keys: set[str]) -> None:
    if type(value) is not dict or set(value) != keys:
        raise ProbeOfficialTestError(f"{scope} schema differs")
    if value.get("scope") != scope or value.get("status") != "complete":
        raise ProbeOfficialTestError(f"{scope} envelope differs")
    _require_sha256(value.get("semantic_sha256"), f"{scope} semantic hash")
    if semantic_sha256(value) != value["semantic_sha256"]:
        raise ProbeOfficialTestError(f"{scope} semantic hash differs")


def _summary_counts(label_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [item["derived_tool_necessary"] for item in label_records]
    return {
        "assigned_count": len(values),
        "binary_valid_count": sum(value in (0, 1) for value in values),
        "label_one_count": sum(value == 1 for value in values),
        "label_zero_count": sum(value == 0 for value in values),
        "null_count": sum(value is None for value in values),
    }


def verify_source_manifest(paths: OfficialTestPaths) -> dict[str, Any]:
    _reject_evidence_orphan(paths.source_manifest)
    source_marker = paths.source_index.parent / ".when2tool_single_hop_official_test_source.v1.candidate"
    if source_marker.exists() or source_marker.is_symlink():
        raise ProbeOfficialTestError("completed source campaign retains an orphan marker")
    value = _load_json(paths.source_manifest, "official-test source manifest")
    _validate_envelope(
        value,
        scope="when2tool-single-hop-official-test-source-v1",
        keys={"boundaries", "contract", "execution", "local_index", "scope", "semantic_sha256", "source", "status", "summary"},
    )
    source = value["source"]
    if type(source) is not dict or set(source) != {
        "git_blob_sha1", "lfs_sha256", "local_file_sha256",
        "metadata_verified_online", "path", "repo_id", "repo_type",
        "repository_tree_file_count", "revision", "size_bytes",
    }:
        raise ProbeOfficialTestError("official-test source reference schema differs")
    if source.get("repo_id") != SOURCE_REPO_ID or source.get("repo_type") != "dataset" or source.get("revision") != SOURCE_REVISION or source.get("path") != SOURCE_FILE:
        raise ProbeOfficialTestError("official-test source reference differs")
    if (
        source["metadata_verified_online"] is not True
        or source["repository_tree_file_count"] != 6
        or type(source["size_bytes"]) is not int
        or source["size_bytes"] <= 0
        or type(source["git_blob_sha1"]) is not str
        or re.fullmatch(r"[0-9a-f]{40}", source["git_blob_sha1"]) is None
    ):
        raise ProbeOfficialTestError("official-test online metadata evidence differs")
    for name in ("lfs_sha256", "local_file_sha256"):
        _require_sha256(source[name], f"official-test {name}")
    if source["lfs_sha256"] != source["local_file_sha256"]:
        raise ProbeOfficialTestError("official-test LFS/local hashes differ")
    if value["summary"].get("row_count") != EXPECTED_ROW_COUNT or value["summary"].get("environment_count") != 15:
        raise ProbeOfficialTestError("official-test source summary differs")
    reference = _file_reference(paths.source_index, paths.project_root, semantic=_load_json(paths.source_index, "source index")["semantic_sha256"])
    if value["local_index"] != reference:
        raise ProbeOfficialTestError("official-test source index reference differs")
    index = _load_json(paths.source_index, "official-test source index")
    if index.get("source") != source:
        raise ProbeOfficialTestError("official-test source manifest/index binding differs")
    _require_exact_json(
        value["contract"],
        {
            "file_sha256": CONTRACT_SHA256,
            "relative_path": CONTRACT_RELATIVE_PATH,
        },
        "official-test source contract reference",
    )
    _require_exact_json(
        value["boundaries"],
        {
            "exploratory_row_inspection_performed": False,
            "official_metric_evaluated": False,
            "source_campaign_count": 1,
        },
        "official-test source boundaries",
    )
    _validate_execution_record(value["execution"], paths.project_root)
    _walk_raw_free(value)
    return value


def run_source_index_transaction(
    *,
    acquire: Callable[[], tuple[Sequence[Any], Mapping[str, Any]]] | None,
    paths: OfficialTestPaths,
    execution: ExecutionContext,
    production: bool,
) -> dict[str, Any]:
    """Run the sole source campaign; marker is durable before row acquisition."""

    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
        if acquire is not None:
            raise ProbeOfficialTestError("production source acquisition callback is fixed")
        acquire = lambda: acquire_official_source(
            cache_dir=PROJECT_ROOT / "data/cache/huggingface/hub", offline=False
        )
    elif acquire is None:
        raise ProbeOfficialTestError("synthetic source acquisition callback is required")
    if paths.source_manifest.exists():
        return verify_source_manifest(paths)
    marker = paths.source_index.parent / ".when2tool_single_hop_official_test_source.v1.candidate"
    if paths.source_index.exists():
        if not marker.is_dir():
            raise ProbeOfficialTestError(
                "source index without its durable recovery marker is invalid"
            )
        index = _load_json(paths.source_index, "existing source index")
        if index.get("scope") != "when2tool-single-hop-official-test-index-v1":
            raise ProbeOfficialTestError("existing source index is invalid")
        evidence = _source_evidence_value(
            paths=paths,
            execution=execution,
            index=index,
            index_path=paths.source_index,
        )
        _write_tracked_evidence(
            paths.source_manifest, evidence, paths.project_root
        )
        if marker.is_dir():
            candidate_index = marker / "index.v1.json"
            if candidate_index.exists() and candidate_index.read_bytes() != paths.source_index.read_bytes():
                raise ProbeOfficialTestError("source recovery candidate differs")
            for child in tuple(marker.iterdir()):
                child.unlink()
            marker.rmdir()
            _fsync_directory(marker.parent)
        return verify_source_manifest(paths)
    if marker.exists() or marker.is_symlink():
        raise ProbeOfficialTestError("source campaign orphan marker exists")
    marker.mkdir(parents=True)
    _fsync_directory(marker.parent)
    attempt = _attempt_value("index-source", execution, CONTRACT_SHA256)
    _write_exclusive(marker / "attempt.v1.json", pretty_json_bytes(attempt))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tasks, source_reference = acquire()
        index = build_source_index(tasks, source_reference=source_reference)
        index_candidate = marker / "index.v1.json"
        _write_exclusive(index_candidate, pretty_json_bytes(index))
        loaded = _load_json(index_candidate, "source index candidate")
        if canonical_json_bytes(loaded) != canonical_json_bytes(index):
            raise ProbeOfficialTestError("source index candidate differs")
    evidence = _source_evidence_value(
        paths=paths,
        execution=execution,
        index=index,
        index_path=index_candidate,
    )
    _walk_raw_free(evidence)
    _publish_file_no_clobber(index_candidate, paths.source_index)
    _write_tracked_evidence(paths.source_manifest, evidence, paths.project_root)
    (marker / "attempt.v1.json").unlink()
    index_candidate.unlink()
    marker.rmdir()
    _fsync_directory(marker.parent)
    return verify_source_manifest(paths)


def _source_evidence_value(
    *,
    paths: OfficialTestPaths,
    execution: ExecutionContext,
    index: Mapping[str, Any],
    index_path: Path,
) -> dict[str, Any]:
    summary = index["summary"]
    return with_semantic(
        {
            "boundaries": {
                "exploratory_row_inspection_performed": False,
                "official_metric_evaluated": False,
                "source_campaign_count": 1,
            },
            "contract": {
                "file_sha256": CONTRACT_SHA256,
                "relative_path": CONTRACT_RELATIVE_PATH,
            },
            "execution": dict(execution.git),
            "local_index": {
                "file_sha256": sha256_file(index_path),
                "relative_path": paths.source_index.absolute().relative_to(
                    paths.project_root.absolute()
                ).as_posix(),
                "semantic_sha256": index["semantic_sha256"],
                "size_bytes": index_path.stat().st_size,
            },
            "scope": "when2tool-single-hop-official-test-source-v1",
            "source": dict(index["source"]),
            "status": "complete",
            "summary": {
                "environment_count": summary["environment_count"],
                "row_count": summary["row_count"],
                "source_order_rows_sha256": summary[
                    "source_order_rows_sha256"
                ],
            },
        }
    )


def acquire_official_source(
    *, cache_dir: Path, offline: bool
) -> tuple[Sequence[Any], Mapping[str, Any]]:
    """Acquire only the pinned test Parquet shard and verify Hub metadata.

    This function is called only after the durable source-campaign marker is
    fsynced.  It does not expose a path or revision override.
    """

    from huggingface_hub import HfApi, hf_hub_download
    from agent_tool_reliability.datasets.when2tool import load_tasks_from_parquet

    info = None
    if not offline:
        try:
            info = HfApi().dataset_info(
                SOURCE_REPO_ID,
                revision=SOURCE_REVISION,
                files_metadata=True,
            )
        except Exception as error:
            raise ProbeOfficialTestError(
                f"pinned official-test metadata lookup failed: {type(error).__name__}"
            ) from None
        if getattr(info, "id", None) != SOURCE_REPO_ID or getattr(info, "sha", None) != SOURCE_REVISION:
            raise ProbeOfficialTestError("pinned official-test revision differs")
        siblings = tuple(getattr(info, "siblings", ()) or ())
        if len(siblings) != 6:
            raise ProbeOfficialTestError("official-test repository tree count differs")
        by_name = {getattr(item, "rfilename", None): item for item in siblings}
        if SOURCE_FILE not in by_name:
            raise ProbeOfficialTestError("pinned official-test Parquet file is absent")
    try:
        local = Path(
            hf_hub_download(
                repo_id=SOURCE_REPO_ID,
                repo_type="dataset",
                revision=SOURCE_REVISION,
                filename=SOURCE_FILE,
                cache_dir=cache_dir,
                local_files_only=offline,
            )
        )
    except Exception as error:
        raise ProbeOfficialTestError(
            f"pinned official-test shard acquisition failed: {type(error).__name__}"
        ) from None
    _require_regular_file(local, "pinned official-test Parquet")
    local_sha = sha256_file(local)
    source: dict[str, Any] = {
        "local_file_sha256": local_sha,
        "path": SOURCE_FILE,
        "repo_id": SOURCE_REPO_ID,
        "repo_type": "dataset",
        "revision": SOURCE_REVISION,
        "size_bytes": local.stat().st_size,
    }
    if info is not None:
        sibling = next(item for item in info.siblings if item.rfilename == SOURCE_FILE)
        lfs = getattr(sibling, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None)
        if type(lfs_sha) is not str or _SHA256.fullmatch(lfs_sha) is None or lfs_sha != local_sha:
            raise ProbeOfficialTestError("official-test local/LFS SHA-256 differs")
        if getattr(sibling, "size", None) != local.stat().st_size:
            raise ProbeOfficialTestError("official-test local/remote size differs")
        source.update(
            {
                "git_blob_sha1": getattr(sibling, "blob_id", None),
                "lfs_sha256": lfs_sha,
                "metadata_verified_online": True,
                "repository_tree_file_count": 6,
            }
        )
    else:
        # An offline first campaign is allowed only when a previously downloaded
        # immutable snapshot exists; its exact bytes become the source anchor.
        source.update(
            {
                "git_blob_sha1": None,
                "lfs_sha256": local_sha,
                "metadata_verified_online": False,
                "repository_tree_file_count": None,
            }
        )
    tasks = load_tasks_from_parquet(local, expected_rows=EXPECTED_ROW_COUNT)
    return tasks, source


def select_preflight_rows(plan: OfficialPlan) -> tuple[SourceRow, ...]:
    selected = []
    for environment in EXPECTED_ENVIRONMENTS:
        rows = [row for row in plan.rows if row.environment == environment]
        if not rows:
            raise ProbeOfficialTestError(f"preflight environment absent: {environment}")
        selected.append(min(rows, key=lambda row: row.source_position))
    return tuple(selected)


def _production_materialization_context() -> tuple[Any, Any, Any]:
    from agent_tool_reliability.models.provenance import (
        assert_model_manifest_matches,
        build_model_manifest,
        download_verified_model,
    )
    from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
    from agent_tool_reliability.utils.runtime import RuntimeSelection, collect_runtime_diagnostics

    verified = download_verified_model(
        PROJECT_ROOT / "data/cache/huggingface/hub", offline=True
    )
    assert_model_manifest_matches(
        PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json",
        build_model_manifest(verified),
    )
    selection = collect_runtime_diagnostics().selection
    if selection != RuntimeSelection(
        device="mps", dtype="float16", reason="mps_available"
    ):
        raise ProbeOfficialTestError("official materialization requires exact MPS/FP16")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise ProbeOfficialTestError("MPS fallback must be disabled")
    return verified, load_verified_tokenizer(verified), selection


def _run_production_label(
    tasks: Sequence[Any], shard: OfficialShard, directory: Path, *, report_name: str
) -> dict[str, Any]:
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        run_qwen_probe_label_generation,
        tokenize_probe_label_inputs,
    )

    verified, tokenizer, selection = _production_materialization_context()
    inputs = tokenize_probe_label_inputs(tokenizer, tasks)
    run = run_qwen_probe_label_generation(
        verified=verified,
        tokenizer=tokenizer,
        tasks=tasks,
        source_semantic_hashes={row.task_id: row.source_semantic_sha256 for row in shard.rows},
        tokenization=inputs,
        selection=selection,
    )
    report = build_label_report(
        shard=shard, run=run, inputs=inputs, runtime=_runtime_value(run)
    )
    _write_exclusive(directory / report_name, pretty_json_bytes(report))
    return report


def _run_production_feature(
    tasks: Sequence[Any],
    shard: OfficialShard,
    directory: Path,
    *,
    report_name: str,
    tensor_name: str,
    final_tensor_path: Path,
) -> dict[str, Any]:
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        run_qwen_probe_hidden_extraction,
        tokenize_probe_feature_inputs,
    )

    verified, tokenizer, selection = _production_materialization_context()
    inputs = tokenize_probe_feature_inputs(tokenizer, tasks)
    run = run_qwen_probe_hidden_extraction(
        verified=verified,
        tokenizer=tokenizer,
        tasks=tasks,
        source_semantic_hashes={row.task_id: row.source_semantic_sha256 for row in shard.rows},
        tokenization=inputs,
        selection=selection,
    )
    tensor_path = directory / tensor_name
    checkpoint = _write_feature_checkpoint(tensor_path, run)
    checkpoint.update(
        _relocated_file_reference(
            tensor_path,
            final_tensor_path,
            PROJECT_ROOT,
            semantic=checkpoint["semantic_sha256"],
        )
    )
    report = build_feature_report(
        shard=shard,
        run=run,
        inputs=inputs,
        runtime=_runtime_value(run),
        checkpoint=checkpoint,
    )
    _write_exclusive(directory / report_name, pretty_json_bytes(report))
    return report


def run_production_label_shard(
    tasks: Sequence[Any], shard: OfficialShard, directory: Path
) -> None:
    _run_production_label(tasks, shard, directory, report_name="report.v1.json")


def run_production_feature_shard(
    tasks: Sequence[Any], shard: OfficialShard, directory: Path
) -> None:
    final = shard_directory(OfficialTestPaths.production().features_root, shard)
    _run_production_feature(
        tasks,
        shard,
        directory,
        report_name="report.v1.json",
        tensor_name="features.v1.safetensors",
        final_tensor_path=final / "features.v1.safetensors",
    )


def _preflight_shard(plan: OfficialPlan) -> OfficialShard:
    rows = select_preflight_rows(plan)
    return OfficialShard(
        shard_id="preflight-exact15",
        category="multiple",
        environment="multiple",
        difficulty="multiple",
        rows=rows,
        rows_sha256=sha256_bytes(canonical_json_bytes([row.to_json_value() for row in rows])),
    )


def verify_preflight(paths: OfficialTestPaths, plan: OfficialPlan) -> dict[str, Any]:
    _reject_evidence_orphan(paths.evidence["preflight"])
    candidate = _stage_candidate(paths.preflight_final)
    if candidate.exists() or candidate.is_symlink():
        raise ProbeOfficialTestError("orphan preflight candidate requires inspection")
    expected = {"features.v1.json", "features.v1.safetensors", "labels.v1.json", "preflight.v1.json"}
    if not paths.preflight_final.is_dir() or {item.name for item in paths.preflight_final.iterdir()} != expected:
        raise ProbeOfficialTestError("preflight local inventory differs")
    report = _verify_local_report(
        paths.preflight_final / "preflight.v1.json",
        scope="phase1h-official-test-preflight-v1",
    )
    shard = _preflight_shard(plan)
    if report.get("selected_rows_sha256") != shard.rows_sha256 or report.get("summary", {}).get("row_count") != 15:
        raise ProbeOfficialTestError("preflight selected-row binding differs")
    if report.get("infrastructure_pass") is not True:
        raise ProbeOfficialTestError("official-test preflight did not pass")
    evidence = _load_json(paths.evidence["preflight"], "official-test preflight evidence")
    _validate_stage_evidence_envelope(
        evidence, stage="preflight", root=paths.project_root
    )
    expected_artifacts = [
        {
            "report": _file_reference(
                paths.preflight_final / "preflight.v1.json",
                paths.project_root,
                semantic=report["semantic_sha256"],
            )
        }
    ]
    if evidence.get("artifacts") != expected_artifacts or evidence.get("summary") != report["summary"] or evidence.get("plan") != {
        "plan_sha256": plan.plan_sha256,
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
        "source_rows_sha256": plan.source_rows_sha256,
    }:
        raise ProbeOfficialTestError("official-test preflight evidence linkage differs")
    return report


def run_preflight_transaction(
    *,
    paths: OfficialTestPaths,
    tasks_by_id: Mapping[int, Any],
    plan: OfficialPlan,
    execution: ExecutionContext,
    operation: Callable[[Sequence[Any], OfficialShard, Path], None],
    production: bool,
) -> dict[str, Any]:
    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
        if operation is not run_production_preflight:
            raise ProbeOfficialTestError("production preflight operation is fixed")
    verify_source_manifest(paths)
    if paths.evidence["preflight"].exists():
        return verify_preflight(paths, plan)
    if paths.preflight_final.exists():
        report = _verify_local_report(
            paths.preflight_final / "preflight.v1.json",
            scope="phase1h-official-test-preflight-v1",
        )
        if report.get("selected_rows_sha256") != _preflight_shard(plan).rows_sha256 or report.get("infrastructure_pass") is not True:
            raise ProbeOfficialTestError("existing preflight final is invalid")
        evidence = _stage_evidence(
            stage="preflight",
            execution=execution,
            plan=plan,
            artifacts=[
                {
                    "report": _file_reference(
                        paths.preflight_final / "preflight.v1.json",
                        paths.project_root,
                        semantic=report["semantic_sha256"],
                    )
                }
            ],
            summary=report["summary"],
        )
        _write_tracked_evidence(
            paths.evidence["preflight"], evidence, paths.project_root
        )
        return verify_preflight(paths, plan)
    shard = _preflight_shard(plan)
    candidate, marker_value = _begin_candidate(
        paths.preflight_final, "preflight", execution, shard.rows_sha256
    )
    selected = [tasks_by_id[row.task_id] for row in shard.rows]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        operation(selected, shard, candidate)
        label = _verify_local_report(
            candidate / "labels.v1.json",
            scope="phase1h-official-test-label-shard-v1",
            shard=shard,
        )
        feature = _verify_local_report(
            candidate / "features.v1.json",
            scope="phase1h-official-test-feature-shard-v1",
            shard=shard,
        )
        summary = {
            **_summary_counts(label["observations"]),
            "all_features_finite": feature["summary"]["all_finite"],
            "all_feature_rows_nonzero": feature["summary"]["all_rows_nonzero"],
            "row_count": 15,
        }
        report = with_semantic(
            {
                "infrastructure_pass": True,
                "scope": "phase1h-official-test-preflight-v1",
                "selected_rows_sha256": shard.rows_sha256,
                "status": "complete",
                "summary": summary,
            }
        )
        _write_exclusive(candidate / "preflight.v1.json", pretty_json_bytes(report))
        expected = {"attempt.v1.json", "features.v1.json", "features.v1.safetensors", "labels.v1.json", "preflight.v1.json"}
        if {item.name for item in candidate.iterdir()} != expected:
            raise ProbeOfficialTestError("preflight candidate inventory differs")
        _finish_candidate(
            candidate,
            paths.preflight_final,
            lambda directory: _verify_local_report(
                directory / "preflight.v1.json",
                scope="phase1h-official-test-preflight-v1",
            ),
            expected_marker=marker_value,
        )
    evidence = _stage_evidence(
        stage="preflight",
        execution=execution,
        plan=plan,
        artifacts=[
            {
                "report": _file_reference(
                    paths.preflight_final / "preflight.v1.json",
                    paths.project_root,
                    semantic=report["semantic_sha256"],
                )
            }
        ],
        summary=summary,
    )
    _write_tracked_evidence(paths.evidence["preflight"], evidence, paths.project_root)
    return verify_preflight(paths, plan)


def run_production_preflight(
    tasks: Sequence[Any], shard: OfficialShard, directory: Path
) -> None:
    _run_production_label(
        tasks, shard, directory, report_name="labels.v1.json"
    )
    _run_production_feature(
        tasks,
        shard,
        directory,
        report_name="features.v1.json",
        tensor_name="features.v1.safetensors",
        final_tensor_path=OfficialTestPaths.production().preflight_final
        / "features.v1.safetensors",
    )


def shard_directory(root: Path, shard: OfficialShard) -> Path:
    return root / "shards" / shard.shard_id


def build_label_report(
    *, shard: OfficialShard, run: Any, inputs: Any, runtime: Mapping[str, Any]
) -> dict[str, Any]:
    observations = []
    if len(run.observations) != len(shard.rows):
        raise ProbeOfficialTestError("label observation count differs")
    for row, observation in zip(shard.rows, run.observations, strict=True):
        value = observation.to_dict()
        if value.get("task_id") != row.task_id or value.get("environment") != row.environment or value.get("difficulty") != row.difficulty or value.get("source_semantic_sha256") != row.source_semantic_sha256:
            raise ProbeOfficialTestError("label observation binding differs")
        value["category"] = row.category
        observations.append(value)
    report = {
        "inputs": inputs.to_dict(),
        "observations": observations,
        "runtime": dict(runtime),
        "scope": "phase1h-official-test-label-shard-v1",
        "shard": shard.to_json_value(include_ids=True),
        "status": "complete",
        "summary": _summary_counts(observations),
    }
    return with_semantic(report)


def _runtime_value(run: Any) -> dict[str, Any]:
    return {
        "model": run.model_runtime.to_dict(),
        "tasks": [item.to_dict() for item in run.task_runtime],
    }


def _write_feature_checkpoint(path: Path, run: Any) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import save_file, safe_open

    arrays = {
        "hidden_states": np.ascontiguousarray(run.hidden_states, dtype=np.float32),
        "input_token_counts": np.ascontiguousarray(run.input_token_counts, dtype=np.int64),
        "layer_indices": np.ascontiguousarray(run.layer_indices, dtype=np.int64),
        "task_ids": np.ascontiguousarray(run.task_ids, dtype=np.int64),
    }
    if arrays["hidden_states"].ndim != 3 or tuple(arrays["hidden_states"].shape[1:]) != FEATURE_SHAPE:
        raise ProbeOfficialTestError("feature tensor shape differs")
    if not bool(np.isfinite(arrays["hidden_states"]).all()) or bool(np.any(np.all(arrays["hidden_states"] == 0.0, axis=(1, 2)))):
        raise ProbeOfficialTestError("feature tensor must be finite and nonzero per row")
    save_file(arrays, str(path), metadata=None)
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    with safe_open(str(path), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != set(arrays):
            raise ProbeOfficialTestError("feature checkpoint schema differs")
        loaded = {name: source.get_tensor(name) for name in source.keys()}
    for name in arrays:
        if not np.array_equal(arrays[name], loaded[name]):
            raise ProbeOfficialTestError(f"feature checkpoint tensor differs: {name}")
    inventory = {
        name: {
            "dtype": str(value.dtype),
            "payload_sha256": sha256_bytes(value.tobytes(order="C")),
            "shape": list(value.shape),
        }
        for name, value in sorted(arrays.items())
    }
    return {"semantic_sha256": sha256_bytes(canonical_json_bytes(inventory)), "inventory": inventory}


def build_feature_report(
    *, shard: OfficialShard, run: Any, inputs: Any, runtime: Mapping[str, Any], checkpoint: Mapping[str, Any]
) -> dict[str, Any]:
    observations = []
    if len(run.observations) != len(shard.rows):
        raise ProbeOfficialTestError("feature observation count differs")
    for row, observation in zip(shard.rows, run.observations, strict=True):
        value = observation.to_dict()
        if value.get("task_id") != row.task_id or value.get("source_semantic_sha256") != row.source_semantic_sha256 or value.get("feature_shape") != list(FEATURE_SHAPE) or value.get("all_finite") is not True or value.get("any_nonzero") is not True:
            raise ProbeOfficialTestError("feature observation binding differs")
        value["category"] = row.category
        observations.append(value)
    return with_semantic(
        {
            "artifact": dict(checkpoint),
            "inputs": inputs.to_dict(),
            "observations": observations,
            "runtime": dict(runtime),
            "scope": "phase1h-official-test-feature-shard-v1",
            "shard": shard.to_json_value(include_ids=True),
            "status": "complete",
            "summary": {"all_finite": True, "all_rows_nonzero": True, "row_count": len(shard.rows)},
        }
    )


def _verify_local_report(path: Path, *, scope: str, shard: OfficialShard | None = None) -> dict[str, Any]:
    value = _load_json(path, scope)
    if value.get("scope") != scope or value.get("status") != "complete":
        raise ProbeOfficialTestError(f"{scope} envelope differs")
    if shard is not None and value.get("shard") != shard.to_json_value(include_ids=True):
        raise ProbeOfficialTestError(f"{scope} shard binding differs")
    if shard is not None and scope == "phase1h-official-test-label-shard-v1":
        _validate_label_report_value(value, shard)
    if shard is not None and scope == "phase1h-official-test-feature-shard-v1":
        _validate_feature_report_value(value, shard, path)
    return value


def _validate_label_report_value(value: Mapping[str, Any], shard: OfficialShard) -> None:
    expected_top = {
        "inputs", "observations", "runtime", "scope", "semantic_sha256",
        "shard", "status", "summary",
    }
    if set(value) != expected_top:
        raise ProbeOfficialTestError("label report schema differs")
    observations = value["observations"]
    if type(observations) is not list or len(observations) != len(shard.rows):
        raise ProbeOfficialTestError("label report observation count differs")
    expected_observation_keys = {
        "ambiguous_actions", "category", "derived_tool_necessary", "difficulty",
        "environment", "executed_tool_calls", "format_failures",
        "rejected_tool_call_attempts", "rounds", "source_semantic_sha256",
        "status", "task_id", "terminal_failures", "terminal_reason",
    }
    status_by_label = {0: "correct", 1: "wrong_value", None: "unresolved"}
    for row, item in zip(shard.rows, observations, strict=True):
        if type(item) is not dict or set(item) != expected_observation_keys:
            raise ProbeOfficialTestError("label observation schema differs")
        if (
            type(item["task_id"]) is not int
            or item["task_id"] != row.task_id
            or item["category"] != row.category
            or item["environment"] != row.environment
            or item["difficulty"] != row.difficulty
            or item["source_semantic_sha256"] != row.source_semantic_sha256
        ):
            raise ProbeOfficialTestError("label observation row binding differs")
        label = item["derived_tool_necessary"]
        if label not in (0, 1, None) or item["status"] != status_by_label[label]:
            raise ProbeOfficialTestError("label observation status/value differs")
        if type(item["rounds"]) is not list or not (1 <= len(item["rounds"]) <= 2):
            raise ProbeOfficialTestError("label observation rounds differ")
        for count_name in (
            "ambiguous_actions", "executed_tool_calls", "format_failures",
            "rejected_tool_call_attempts", "terminal_failures",
        ):
            if type(item[count_name]) is not int or item[count_name] < 0:
                raise ProbeOfficialTestError("label observation count differs")
        if item["executed_tool_calls"] != 0:
            raise ProbeOfficialTestError("official label generation cannot execute tools")
    if value["summary"] != _summary_counts(observations):
        raise ProbeOfficialTestError("label report summary differs")
    _validate_input_and_runtime(value["inputs"], value["runtime"], shard, "label")


def _validate_feature_report_value(
    value: Mapping[str, Any], shard: OfficialShard, report_path: Path
) -> None:
    expected_top = {
        "artifact", "inputs", "observations", "runtime", "scope",
        "semantic_sha256", "shard", "status", "summary",
    }
    if set(value) != expected_top:
        raise ProbeOfficialTestError("feature report schema differs")
    observations = value["observations"]
    expected_observation_keys = {
        "all_finite", "any_nonzero", "category", "difficulty", "environment",
        "feature_shape", "feature_values_sha256", "input_ids_sha256",
        "input_token_count", "last_token_id", "last_token_index",
        "source_semantic_sha256", "task_id",
    }
    if type(observations) is not list or len(observations) != len(shard.rows):
        raise ProbeOfficialTestError("feature observation count differs")
    for row, item in zip(shard.rows, observations, strict=True):
        if type(item) is not dict or set(item) != expected_observation_keys:
            raise ProbeOfficialTestError("feature observation schema differs")
        if (
            type(item["task_id"]) is not int
            or item["task_id"] != row.task_id
            or item["category"] != row.category
            or item["environment"] != row.environment
            or item["difficulty"] != row.difficulty
            or item["source_semantic_sha256"] != row.source_semantic_sha256
            or item["feature_shape"] != list(FEATURE_SHAPE)
            or item["all_finite"] is not True
            or item["any_nonzero"] is not True
        ):
            raise ProbeOfficialTestError("feature observation row binding differs")
        _require_sha256(item["feature_values_sha256"], "feature row value hash")
        _require_sha256(item["input_ids_sha256"], "feature input ID hash")
    if value["summary"] != {
        "all_finite": True,
        "all_rows_nonzero": True,
        "row_count": len(shard.rows),
    }:
        raise ProbeOfficialTestError("feature report summary differs")
    _validate_input_and_runtime(value["inputs"], value["runtime"], shard, "feature")
    artifact = value["artifact"]
    if type(artifact) is not dict or set(artifact) != {
        "file_sha256", "inventory", "relative_path", "semantic_sha256", "size_bytes"
    }:
        raise ProbeOfficialTestError("feature artifact reference schema differs")
    tensor = report_path.parent / "features.v1.safetensors"
    _require_regular_file(tensor, "feature shard tensor")
    if artifact["file_sha256"] != sha256_file(tensor) or artifact["size_bytes"] != tensor.stat().st_size:
        raise ProbeOfficialTestError("feature artifact file reference differs")
    _verify_feature_tensor(tensor, shard, artifact, observations)


def _validate_input_and_runtime(
    inputs: Any, runtime: Any, shard: OfficialShard, kind: str
) -> None:
    if type(inputs) is not dict or inputs.get("kind") != kind:
        raise ProbeOfficialTestError(f"{kind} input summary differs")
    selected = inputs.get("selected")
    if type(selected) is not list or [item.get("task_id") for item in selected] != [
        row.task_id for row in shard.rows
    ]:
        raise ProbeOfficialTestError(f"{kind} input row binding differs")
    if type(runtime) is not dict or set(runtime) != {"model", "tasks"}:
        raise ProbeOfficialTestError(f"{kind} runtime schema differs")
    if type(runtime["tasks"]) is not list or [item.get("task_id") for item in runtime["tasks"]] != [
        row.task_id for row in shard.rows
    ]:
        raise ProbeOfficialTestError(f"{kind} runtime task binding differs")


def _verify_feature_tensor(
    path: Path,
    shard: OfficialShard,
    artifact: Mapping[str, Any],
    observations: Sequence[Mapping[str, Any]],
) -> None:
    import numpy as np
    from safetensors.numpy import safe_open

    with safe_open(str(path), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {
            "hidden_states", "input_token_counts", "layer_indices", "task_ids"
        }:
            raise ProbeOfficialTestError("feature tensor key inventory differs")
        arrays = {name: source.get_tensor(name) for name in source.keys()}
    expected_shapes = {
        "hidden_states": (len(shard.rows), *FEATURE_SHAPE),
        "input_token_counts": (len(shard.rows),),
        "layer_indices": (FEATURE_SHAPE[0],),
        "task_ids": (len(shard.rows),),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ProbeOfficialTestError("feature tensor shapes differ")
    if arrays["hidden_states"].dtype != np.float32 or any(
        arrays[name].dtype != np.int64
        for name in ("input_token_counts", "layer_indices", "task_ids")
    ):
        raise ProbeOfficialTestError("feature tensor dtypes differ")
    if not np.array_equal(
        arrays["task_ids"], np.asarray([row.task_id for row in shard.rows], dtype=np.int64)
    ) or not np.array_equal(
        arrays["layer_indices"], np.arange(FEATURE_SHAPE[0], dtype=np.int64)
    ):
        raise ProbeOfficialTestError("feature tensor identifiers differ")
    hidden = arrays["hidden_states"]
    if not bool(np.isfinite(hidden).all()) or bool(np.any(np.all(hidden == 0.0, axis=(1, 2)))):
        raise ProbeOfficialTestError("feature tensor values differ")
    inventory = {
        name: {
            "dtype": str(array.dtype),
            "payload_sha256": sha256_bytes(array.tobytes(order="C")),
            "shape": list(array.shape),
        }
        for name, array in sorted(arrays.items())
    }
    if artifact["inventory"] != inventory or artifact["semantic_sha256"] != sha256_bytes(canonical_json_bytes(inventory)):
        raise ProbeOfficialTestError("feature tensor semantic inventory differs")
    for index, item in enumerate(observations):
        if item["feature_values_sha256"] != sha256_bytes(
            np.ascontiguousarray(hidden[index]).tobytes(order="C")
        ):
            raise ProbeOfficialTestError("feature row payload hash differs")


def run_materialization_shard(
    *,
    kind: str,
    shard: OfficialShard,
    tasks_by_id: Mapping[int, Any],
    paths: OfficialTestPaths,
    execution: ExecutionContext,
    operation: Callable[[Sequence[Any], OfficialShard, Path], None],
    production: bool,
) -> str:
    """Run or strictly skip one complete label/feature shard."""

    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
        expected_operation = (
            run_production_label_shard if kind == "labels" else run_production_feature_shard
        )
        if operation is not expected_operation:
            raise ProbeOfficialTestError("production shard operation is fixed")
    root = paths.labels_root if kind == "labels" else paths.features_root
    final = shard_directory(root, shard)
    scope = f"phase1h-official-test-{'label' if kind == 'labels' else 'feature'}-shard-v1"
    if _stage_candidate(final).exists() or _stage_candidate(final).is_symlink():
        raise ProbeOfficialTestError(f"orphan {kind} shard candidate requires inspection")
    if final.exists():
        report = _verify_local_report(final / "report.v1.json", scope=scope, shard=shard)
        expected = {"report.v1.json"} if kind == "labels" else {"features.v1.safetensors", "report.v1.json"}
        if {item.name for item in final.iterdir()} != expected:
            raise ProbeOfficialTestError(f"{kind} shard inventory differs")
        return report["semantic_sha256"]
    candidate, marker_value = _begin_candidate(final, f"{kind}:{shard.shard_id}", execution, shard.rows_sha256)
    selected = [tasks_by_id[row.task_id] for row in shard.rows]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        operation(selected, shard, candidate)
        expected = {"attempt.v1.json", "report.v1.json"} if kind == "labels" else {"attempt.v1.json", "features.v1.safetensors", "report.v1.json"}
        if {item.name for item in candidate.iterdir()} != expected:
            raise ProbeOfficialTestError(f"{kind} candidate inventory differs")
        _finish_candidate(
            candidate,
            final,
            lambda directory: _verify_local_report(directory / "report.v1.json", scope=scope, shard=shard),
            expected_marker=marker_value,
        )
    return _verify_local_report(final / "report.v1.json", scope=scope, shard=shard)["semantic_sha256"]


def _stage_evidence(
    *, stage: str, execution: ExecutionContext, plan: OfficialPlan, artifacts: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]
) -> dict[str, Any]:
    value = with_semantic(
        {
            "artifacts": list(artifacts),
            "boundaries": {
                "manual_row_exclusion": False,
                "official_metric_evaluated": stage == "evaluation",
                "official_test_rows_accessed": True,
                "raw_per_row_values_tracked": False,
            },
            "contract": {"file_sha256": CONTRACT_SHA256, "relative_path": CONTRACT_RELATIVE_PATH},
            "execution": dict(execution.git),
            "plan": {
                "plan_sha256": plan.plan_sha256,
                "row_count": len(plan.rows),
                "shard_count": len(plan.shards),
                "source_rows_sha256": plan.source_rows_sha256,
            },
            "scope": f"phase1h-official-test-{stage}-evidence-v1",
            "stage": stage,
            "status": "complete",
            "summary": dict(summary),
        }
    )
    _walk_raw_free(value)
    return value


def _validate_stage_evidence_envelope(
    value: Mapping[str, Any], *, stage: str, root: Path
) -> None:
    keys = {
        "artifacts", "boundaries", "contract", "execution", "plan", "scope",
        "semantic_sha256", "stage", "status", "summary",
    }
    if stage == "evaluation":
        keys.update({"metrics", "model"})
    if set(value) != keys:
        raise ProbeOfficialTestError(f"{stage} evidence schema differs")
    if (
        value["scope"] != f"phase1h-official-test-{stage}-evidence-v1"
        or value["stage"] != stage
        or value["status"] != "complete"
    ):
        raise ProbeOfficialTestError(f"{stage} evidence boundaries differ")
    _require_exact_json(
        value["contract"],
        {
            "file_sha256": CONTRACT_SHA256,
            "relative_path": CONTRACT_RELATIVE_PATH,
        },
        f"{stage} evidence contract reference",
    )
    _require_exact_json(
        value["boundaries"],
        {
            "manual_row_exclusion": False,
            "official_metric_evaluated": stage == "evaluation",
            "official_test_rows_accessed": True,
            "raw_per_row_values_tracked": False,
        },
        f"{stage} evidence boundaries",
    )
    _walk_raw_free(value)
    _validate_execution_record(value["execution"], root)


def write_completion_evidence(
    *, stage: str, paths: OfficialTestPaths, execution: ExecutionContext, plan: OfficialPlan
) -> dict[str, Any]:
    if stage not in {"labels", "features"}:
        raise ProbeOfficialTestError("completion evidence stage differs")
    if paths.evidence[stage].exists() or paths.evidence[stage].is_symlink():
        return verify_completion_evidence(stage=stage, paths=paths, plan=plan)
    root = paths.labels_root if stage == "labels" else paths.features_root
    artifacts = []
    labels: list[dict[str, Any]] = []
    for shard in plan.shards:
        directory = shard_directory(root, shard)
        candidate = _stage_candidate(directory)
        if candidate.exists() or candidate.is_symlink():
            raise ProbeOfficialTestError(f"orphan {stage} shard candidate exists")
        scope = f"phase1h-official-test-{'label' if stage == 'labels' else 'feature'}-shard-v1"
        report = _verify_local_report(directory / "report.v1.json", scope=scope, shard=shard)
        reference = _file_reference(directory / "report.v1.json", paths.project_root, semantic=report["semantic_sha256"])
        item = {"report": reference, "row_count": len(shard.rows), "rows_sha256": shard.rows_sha256, "shard_id": shard.shard_id}
        if stage == "features":
            item["tensor"] = _file_reference(directory / "features.v1.safetensors", paths.project_root, semantic=report["artifact"]["semantic_sha256"])
        else:
            labels.extend(report["observations"])
        artifacts.append(item)
    summary = {"row_count": EXPECTED_ROW_COUNT, "shard_count": len(plan.shards)}
    if stage == "labels":
        summary.update(_summary_counts(labels))
    else:
        summary.update({"all_finite": True, "all_rows_nonzero": True, "feature_shape_per_row": list(FEATURE_SHAPE)})
    evidence = _stage_evidence(stage=stage, execution=execution, plan=plan, artifacts=artifacts, summary=summary)
    _write_tracked_evidence(paths.evidence[stage], evidence, paths.project_root)
    return verify_completion_evidence(stage=stage, paths=paths, plan=plan)


def verify_completion_evidence(*, stage: str, paths: OfficialTestPaths, plan: OfficialPlan) -> dict[str, Any]:
    _reject_evidence_orphan(paths.evidence[stage])
    value = _load_json(paths.evidence[stage], f"{stage} completion evidence")
    _validate_stage_evidence_envelope(
        value, stage=stage, root=paths.project_root
    )
    if value["plan"] != {"plan_sha256": plan.plan_sha256, "row_count": len(plan.rows), "shard_count": len(plan.shards), "source_rows_sha256": plan.source_rows_sha256}:
        raise ProbeOfficialTestError(f"{stage} completion plan differs")
    root = paths.labels_root if stage == "labels" else paths.features_root
    expected_artifacts = []
    label_records: list[dict[str, Any]] = []
    for shard in plan.shards:
        directory = shard_directory(root, shard)
        expected_names = {"report.v1.json"} if stage == "labels" else {
            "features.v1.safetensors", "report.v1.json"
        }
        if not directory.is_dir() or {item.name for item in directory.iterdir()} != expected_names:
            raise ProbeOfficialTestError(f"{stage} shard inventory differs")
        scope = f"phase1h-official-test-{'label' if stage == 'labels' else 'feature'}-shard-v1"
        report = _verify_local_report(
            directory / "report.v1.json", scope=scope, shard=shard
        )
        item: dict[str, Any] = {
            "report": _file_reference(
                directory / "report.v1.json",
                paths.project_root,
                semantic=report["semantic_sha256"],
            ),
            "row_count": len(shard.rows),
            "rows_sha256": shard.rows_sha256,
            "shard_id": shard.shard_id,
        }
        if stage == "features":
            item["tensor"] = _file_reference(
                directory / "features.v1.safetensors",
                paths.project_root,
                semantic=report["artifact"]["semantic_sha256"],
            )
        else:
            label_records.extend(report["observations"])
        expected_artifacts.append(item)
    if value.get("artifacts") != expected_artifacts:
        raise ProbeOfficialTestError(f"{stage} artifact references differ")
    expected_summary: dict[str, Any] = {
        "row_count": EXPECTED_ROW_COUNT,
        "shard_count": len(plan.shards),
    }
    if stage == "labels":
        expected_summary.update(_summary_counts(label_records))
    else:
        expected_summary.update(
            {
                "all_finite": True,
                "all_rows_nonzero": True,
                "feature_shape_per_row": list(FEATURE_SHAPE),
            }
        )
    if value.get("summary") != expected_summary:
        raise ProbeOfficialTestError(f"{stage} completion summary differs")
    return value


def _row_lookup(plan: OfficialPlan) -> dict[int, SourceRow]:
    return {row.task_id: row for row in plan.rows}


def build_readiness_artifacts(paths: OfficialTestPaths, plan: OfficialPlan, candidate: Path) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import safe_open, save_file

    label_by_id: dict[int, dict[str, Any]] = {}
    feature_by_id: dict[int, tuple[dict[str, Any], Any, int]] = {}
    for shard in plan.shards:
        label = _verify_local_report(shard_directory(paths.labels_root, shard) / "report.v1.json", scope="phase1h-official-test-label-shard-v1", shard=shard)
        feature_dir = shard_directory(paths.features_root, shard)
        feature = _verify_local_report(feature_dir / "report.v1.json", scope="phase1h-official-test-feature-shard-v1", shard=shard)
        with safe_open(str(feature_dir / "features.v1.safetensors"), framework="np") as source:
            hidden = source.get_tensor("hidden_states")
            task_ids = source.get_tensor("task_ids")
        for item in label["observations"]:
            if item["task_id"] in label_by_id:
                raise ProbeOfficialTestError("duplicate label task ID")
            label_by_id[item["task_id"]] = item
        for index, item in enumerate(feature["observations"]):
            if int(task_ids[index]) != item["task_id"] or item["task_id"] in feature_by_id:
                raise ProbeOfficialTestError("feature task ID binding differs")
            feature_by_id[item["task_id"]] = (item, hidden[index], index)
    ordered_ids = [row.task_id for row in plan.rows]
    if set(label_by_id) != set(ordered_ids) or set(feature_by_id) != set(ordered_ids):
        raise ProbeOfficialTestError("readiness row inventories differ")
    labels = []
    feature_records = []
    hidden_rows = []
    lookup = _row_lookup(plan)
    for task_id in ordered_ids:
        row = lookup[task_id]
        label = label_by_id[task_id]
        feature, hidden, _ = feature_by_id[task_id]
        labels.append({
            "category": row.category, "derived_tool_necessary": label["derived_tool_necessary"],
            "difficulty": row.difficulty, "environment": row.environment,
            "source_semantic_sha256": row.source_semantic_sha256, "status": label["status"], "task_id": task_id,
        })
        feature_records.append({
            "all_finite": feature["all_finite"], "any_nonzero": feature["any_nonzero"],
            "category": row.category, "difficulty": row.difficulty, "environment": row.environment,
            "feature_shape": list(FEATURE_SHAPE), "feature_values_sha256": feature["feature_values_sha256"],
            "source_semantic_sha256": row.source_semantic_sha256, "task_id": task_id,
        })
        hidden_rows.append(hidden)
    label_value = with_semantic({"records": labels, "scope": "phase1h-official-test-compact-labels-v1", "status": "complete", "summary": _summary_counts(labels)})
    _write_exclusive(candidate / "labels.v1.json", pretty_json_bytes(label_value))
    hidden_array = np.ascontiguousarray(np.stack(hidden_rows), dtype=np.float32)
    if hidden_array.shape != (EXPECTED_ROW_COUNT, *FEATURE_SHAPE) or not bool(np.isfinite(hidden_array).all()):
        raise ProbeOfficialTestError("compact feature tensor differs")
    save_file({"hidden_states": hidden_array, "task_ids": np.asarray(ordered_ids, dtype=np.int64)}, str(candidate / "features.v1.safetensors"), metadata=None)
    descriptor = os.open(candidate / "features.v1.safetensors", os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)
    feature_value = with_semantic({"artifact": _relocated_file_reference(candidate / "features.v1.safetensors", paths.readiness_final / "features.v1.safetensors", paths.project_root), "records": feature_records, "scope": "phase1h-official-test-compact-features-v1", "status": "complete", "summary": {"all_finite": True, "all_rows_nonzero": True, "feature_shape": [EXPECTED_ROW_COUNT, *FEATURE_SHAPE], "row_count": EXPECTED_ROW_COUNT}})
    _write_exclusive(candidate / "features.v1.json", pretty_json_bytes(feature_value))
    readiness = with_semantic({
        "artifacts": {
            "features": _relocated_file_reference(candidate / "features.v1.safetensors", paths.readiness_final / "features.v1.safetensors", paths.project_root),
            "feature_report": _relocated_file_reference(candidate / "features.v1.json", paths.readiness_final / "features.v1.json", paths.project_root, semantic=feature_value["semantic_sha256"]),
            "labels": _relocated_file_reference(candidate / "labels.v1.json", paths.readiness_final / "labels.v1.json", paths.project_root, semantic=label_value["semantic_sha256"]),
        },
        "gate": {"evaluation_allowed": True, "feature_ids_complete": True, "feature_rows_valid": True, "label_feature_ids_equal": True, "label_ids_complete": True},
        "plan_sha256": plan.plan_sha256,
        "scope": "phase1h-official-test-readiness-v1", "status": "complete",
        "summary": _summary_counts(labels),
    })
    _write_exclusive(candidate / "readiness.v1.json", pretty_json_bytes(readiness))
    return readiness


def _verify_readiness_local(
    paths: OfficialTestPaths, plan: OfficialPlan, directory: Path
) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import safe_open

    expected_names = {
        "features.v1.json", "features.v1.safetensors", "labels.v1.json",
        "readiness.v1.json",
    }
    visible = {item.name for item in directory.iterdir() if item.name != "attempt.v1.json"}
    if visible != expected_names:
        raise ProbeOfficialTestError("readiness local inventory differs")
    labels = _load_json(directory / "labels.v1.json", "compact official labels")
    if set(labels) != {"records", "scope", "semantic_sha256", "status", "summary"} or labels["scope"] != "phase1h-official-test-compact-labels-v1" or labels["status"] != "complete":
        raise ProbeOfficialTestError("compact official label schema differs")
    records = labels["records"]
    if type(records) is not list or len(records) != EXPECTED_ROW_COUNT:
        raise ProbeOfficialTestError("compact official label count differs")
    status_by_label = {0: "correct", 1: "wrong_value", None: "unresolved"}
    for row, item in zip(plan.rows, records, strict=True):
        expected_keys = {
            "category", "derived_tool_necessary", "difficulty", "environment",
            "source_semantic_sha256", "status", "task_id",
        }
        if type(item) is not dict or set(item) != expected_keys:
            raise ProbeOfficialTestError("compact official label record schema differs")
        label = item["derived_tool_necessary"]
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise ProbeOfficialTestError("compact official label type differs")
        if item != {
            "category": row.category,
            "derived_tool_necessary": label,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "source_semantic_sha256": row.source_semantic_sha256,
            "status": status_by_label.get(label),
            "task_id": row.task_id,
        }:
            raise ProbeOfficialTestError("compact official label binding differs")
    if labels["summary"] != _summary_counts(records):
        raise ProbeOfficialTestError("compact official label summary differs")

    feature_report = _load_json(
        directory / "features.v1.json", "compact official feature report"
    )
    if set(feature_report) != {"artifact", "records", "scope", "semantic_sha256", "status", "summary"} or feature_report["scope"] != "phase1h-official-test-compact-features-v1" or feature_report["status"] != "complete":
        raise ProbeOfficialTestError("compact official feature schema differs")
    feature_records = feature_report["records"]
    if type(feature_records) is not list or len(feature_records) != EXPECTED_ROW_COUNT:
        raise ProbeOfficialTestError("compact official feature count differs")
    tensor = directory / "features.v1.safetensors"
    with safe_open(str(tensor), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {"hidden_states", "task_ids"}:
            raise ProbeOfficialTestError("compact official feature tensor schema differs")
        hidden = source.get_tensor("hidden_states")
        task_ids = source.get_tensor("task_ids")
    if hidden.dtype != np.float32 or hidden.shape != (EXPECTED_ROW_COUNT, *FEATURE_SHAPE) or task_ids.dtype != np.int64 or task_ids.shape != (EXPECTED_ROW_COUNT,):
        raise ProbeOfficialTestError("compact official feature tensor dimensions differ")
    if not np.array_equal(task_ids, np.asarray([row.task_id for row in plan.rows], dtype=np.int64)) or not bool(np.isfinite(hidden).all()) or bool(np.any(np.all(hidden == 0.0, axis=(1, 2)))):
        raise ProbeOfficialTestError("compact official feature tensor values differ")
    for index, (row, item) in enumerate(zip(plan.rows, feature_records, strict=True)):
        expected = {
            "all_finite": True,
            "any_nonzero": True,
            "category": row.category,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "feature_shape": list(FEATURE_SHAPE),
            "feature_values_sha256": sha256_bytes(
                np.ascontiguousarray(hidden[index]).tobytes(order="C")
            ),
            "source_semantic_sha256": row.source_semantic_sha256,
            "task_id": row.task_id,
        }
        if item != expected:
            raise ProbeOfficialTestError("compact official feature row binding differs")
    expected_tensor_ref = _relocated_file_reference(
        tensor,
        paths.readiness_final / "features.v1.safetensors",
        paths.project_root,
    )
    if feature_report["artifact"] != expected_tensor_ref or feature_report["summary"] != {
        "all_finite": True,
        "all_rows_nonzero": True,
        "feature_shape": [EXPECTED_ROW_COUNT, *FEATURE_SHAPE],
        "row_count": EXPECTED_ROW_COUNT,
    }:
        raise ProbeOfficialTestError("compact official feature summary differs")

    readiness = _load_json(directory / "readiness.v1.json", "official readiness report")
    if set(readiness) != {"artifacts", "gate", "plan_sha256", "scope", "semantic_sha256", "status", "summary"} or readiness["scope"] != "phase1h-official-test-readiness-v1" or readiness["status"] != "complete":
        raise ProbeOfficialTestError("official readiness schema differs")
    expected_artifacts = {
        "features": expected_tensor_ref,
        "feature_report": _relocated_file_reference(
            directory / "features.v1.json",
            paths.readiness_final / "features.v1.json",
            paths.project_root,
            semantic=feature_report["semantic_sha256"],
        ),
        "labels": _relocated_file_reference(
            directory / "labels.v1.json",
            paths.readiness_final / "labels.v1.json",
            paths.project_root,
            semantic=labels["semantic_sha256"],
        ),
    }
    if readiness["artifacts"] != expected_artifacts or readiness["plan_sha256"] != plan.plan_sha256 or readiness["summary"] != _summary_counts(records):
        raise ProbeOfficialTestError("official readiness binding differs")
    _require_exact_json(
        readiness["gate"],
        {
            "evaluation_allowed": True,
            "feature_ids_complete": True,
            "feature_rows_valid": True,
            "label_feature_ids_equal": True,
            "label_ids_complete": True,
        },
        "official readiness gate",
    )
    return readiness


def verify_readiness(paths: OfficialTestPaths, plan: OfficialPlan) -> dict[str, Any]:
    _reject_evidence_orphan(paths.evidence["readiness"])
    if _stage_candidate(paths.readiness_final).exists() or _stage_candidate(paths.readiness_final).is_symlink():
        raise ProbeOfficialTestError("orphan readiness candidate requires inspection")
    if not paths.readiness_final.is_dir():
        raise ProbeOfficialTestError("readiness local output is absent")
    value = _verify_readiness_local(paths, plan, paths.readiness_final)
    evidence = _load_json(paths.evidence["readiness"], "readiness evidence")
    _validate_stage_evidence_envelope(
        evidence, stage="readiness", root=paths.project_root
    )
    expected_artifacts = [
        {
            "readiness": _file_reference(
                paths.readiness_final / "readiness.v1.json",
                paths.project_root,
                semantic=value["semantic_sha256"],
            )
        }
    ]
    if evidence.get("artifacts") != expected_artifacts or evidence.get("summary") != value["summary"]:
        raise ProbeOfficialTestError("readiness evidence linkage differs")
    return value


def run_readiness_transaction(*, paths: OfficialTestPaths, plan: OfficialPlan, execution: ExecutionContext, production: bool) -> dict[str, Any]:
    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
    verify_completion_evidence(stage="labels", paths=paths, plan=plan)
    verify_completion_evidence(stage="features", paths=paths, plan=plan)
    if paths.evidence["readiness"].exists():
        return verify_readiness(paths, plan)
    if paths.readiness_final.exists():
        readiness = _verify_readiness_local(paths, plan, paths.readiness_final)
        artifacts = [
            {
                "readiness": _file_reference(
                    paths.readiness_final / "readiness.v1.json",
                    paths.project_root,
                    semantic=readiness["semantic_sha256"],
                )
            }
        ]
        evidence = _stage_evidence(
            stage="readiness",
            execution=execution,
            plan=plan,
            artifacts=artifacts,
            summary=readiness["summary"],
        )
        _write_tracked_evidence(
            paths.evidence["readiness"], evidence, paths.project_root
        )
        return verify_readiness(paths, plan)
    candidate, marker_value = _begin_candidate(paths.readiness_final, "readiness", execution, plan.plan_sha256)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        readiness = build_readiness_artifacts(paths, plan, candidate)
        _finish_candidate(
            candidate,
            paths.readiness_final,
            lambda directory: _verify_readiness_local(paths, plan, directory),
            expected_marker=marker_value,
        )
    artifacts = [{"readiness": _file_reference(paths.readiness_final / "readiness.v1.json", paths.project_root, semantic=readiness["semantic_sha256"])}]
    evidence = _stage_evidence(stage="readiness", execution=execution, plan=plan, artifacts=artifacts, summary=readiness["summary"])
    _write_tracked_evidence(paths.evidence["readiness"], evidence, paths.project_root)
    return verify_readiness(paths, plan)


def _q12(value: float | None) -> str | None:
    if value is None:
        return None
    if type(value) is not float or not math.isfinite(value):
        raise ProbeOfficialTestError("metric must be finite before Q12")
    return format(Decimal(str(value)).quantize(_Q12, rounding=ROUND_HALF_EVEN), "f")


def _stable_sigmoid(logits: Any) -> Any:
    import numpy as np
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def verify_evaluation_runtime() -> Mapping[str, Any]:
    """Require the exact NumPy-2.3.1 probe runtime selected before test access."""

    from agent_tool_reliability.models.probe_training_v2 import (
        validate_probe_runtime_environment,
    )

    report_path = PROJECT_ROOT / PROBE_V2_REPORT_RELATIVE_PATH
    if sha256_file(report_path) != PROBE_V2_REPORT_SHA256:
        raise ProbeOfficialTestError("frozen probe-v2 report hash differs")
    baseline = _load_json(report_path, "frozen probe-v2 report")
    runtime = validate_probe_runtime_environment()
    if canonical_json_bytes(runtime) != canonical_json_bytes(baseline["runtime_identity"]):
        raise ProbeOfficialTestError("official evaluation runtime differs from probe-v2")
    return runtime


def _metric_json(labels: Any, logits: Any, probabilities: Any, assigned_count: int) -> dict[str, Any]:
    from agent_tool_reliability.models.probe_training_v2 import compute_binary_metrics
    metrics = compute_binary_metrics(labels, logits, probabilities, assigned_count=assigned_count).to_json_value()
    metrics["q12"] = {name: _q12(metrics[name]) for name in ("auroc", "log_loss")}
    return metrics


def _assigned_groups(label_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups = []
    for dimension in ("category", "environment", "difficulty"):
        for value in sorted({item[dimension] for item in label_records}):
            groups.append({"assigned_count": sum(item[dimension] == value for item in label_records), "dimension": dimension, "value": value})
    return groups


def evaluate_frozen_linear_probe(
    *,
    hidden_states: Any,
    label_records: Sequence[Mapping[str, Any]],
    scaler_mean: Any,
    scaler_scale: Any,
    coefficient: Any,
    intercept: float,
) -> dict[str, Any]:
    """Evaluate saved parameters without fitting, selecting, or tuning.

    This pure in-memory seam is intentionally path-free.  Production artifact
    publication remains available only through :func:`run_evaluation_transaction`.
    """

    import numpy as np

    hidden = np.asarray(hidden_states)
    mean = np.asarray(scaler_mean, dtype=np.float64)
    scale = np.asarray(scaler_scale, dtype=np.float64)
    coef = np.asarray(coefficient, dtype=np.float64)
    row_count = len(label_records)
    if hidden.dtype != np.float32 or hidden.ndim != 3 or hidden.shape[0] != row_count:
        raise ProbeOfficialTestError("official evaluation hidden-state schema differs")
    feature_count = hidden.shape[1] * hidden.shape[2]
    if mean.shape != (feature_count,) or scale.shape != (feature_count,) or coef.shape != (feature_count,):
        raise ProbeOfficialTestError("saved official evaluation parameter shapes differ")
    if type(intercept) is not float or not math.isfinite(intercept):
        raise ProbeOfficialTestError("saved official evaluation intercept differs")
    if not bool(np.isfinite(hidden).all()) or not bool(np.isfinite(mean).all()) or not bool(np.isfinite(scale).all()) or not bool(np.isfinite(coef).all()) or bool(np.any(scale <= 0.0)):
        raise ProbeOfficialTestError("saved official evaluation values are invalid")
    flattened = np.ascontiguousarray(hidden, dtype=np.float64).reshape(
        row_count, feature_count, order="C"
    )
    scaled = (flattened - mean) / scale
    logits_all = scaled @ coef + intercept
    probabilities_all = _stable_sigmoid(logits_all)
    if not all(bool(np.isfinite(item).all()) for item in (scaled, logits_all, probabilities_all)):
        raise ProbeOfficialTestError("official evaluation produced non-finite values")
    binary_indices = [
        index
        for index, item in enumerate(label_records)
        if item["derived_tool_necessary"] in (0, 1)
    ]
    binary_labels = np.asarray(
        [label_records[index]["derived_tool_necessary"] for index in binary_indices],
        dtype=np.int64,
    )
    overall = _metric_json(
        binary_labels,
        logits_all[binary_indices],
        probabilities_all[binary_indices],
        row_count,
    )
    subgroups = []
    for group in _assigned_groups(label_records):
        indices = [
            index
            for index in binary_indices
            if label_records[index][group["dimension"]] == group["value"]
        ]
        subgroup_labels = np.asarray(
            [label_records[index]["derived_tool_necessary"] for index in indices],
            dtype=np.int64,
        )
        subgroups.append(
            {
                "dimension": group["dimension"],
                "value": group["value"],
                "metrics": _metric_json(
                    subgroup_labels,
                    logits_all[indices],
                    probabilities_all[indices],
                    group["assigned_count"],
                ),
            }
        )
    predictions = (probabilities_all >= CLASSIFICATION_THRESHOLD).astype(np.int64)
    return {
        "decision_logits": np.ascontiguousarray(logits_all, dtype=np.float64),
        "probabilities": np.ascontiguousarray(probabilities_all, dtype=np.float64),
        "predictions": np.ascontiguousarray(predictions, dtype=np.int64),
        "result": {"overall": overall, "subgroups": subgroups},
    }


def build_evaluation_result(
    paths: OfficialTestPaths,
    candidate: Path,
    *,
    evaluation_context: Mapping[str, Any],
) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import safe_open, save_file

    labels_value = _load_json(paths.readiness_final / "labels.v1.json", "compact official labels")
    feature_value = _load_json(paths.readiness_final / "features.v1.json", "compact official feature report")
    labels_records = labels_value["records"]
    if len(labels_records) != EXPECTED_ROW_COUNT or len(feature_value["records"]) != EXPECTED_ROW_COUNT:
        raise ProbeOfficialTestError("evaluation input row count differs")
    with safe_open(str(paths.readiness_final / "features.v1.safetensors"), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {"hidden_states", "task_ids"}:
            raise ProbeOfficialTestError("compact official feature tensors differ")
        hidden = source.get_tensor("hidden_states")
        task_ids = source.get_tensor("task_ids")
    checkpoint_path = paths.project_root / BASELINE_CHECKPOINT_RELATIVE_PATH
    if sha256_file(checkpoint_path) != BASELINE_CHECKPOINT_SHA256:
        raise ProbeOfficialTestError("baseline checkpoint hash differs")
    with safe_open(str(checkpoint_path), framework="np") as source:
        expected = {"candidate_coefficients", "candidate_intercepts", "candidate_n_iter", "classes", "scaler_mean", "scaler_n_samples_seen", "scaler_scale", "scaler_var"}
        if source.metadata() is not None or set(source.keys()) != expected:
            raise ProbeOfficialTestError("baseline checkpoint schema differs")
        arrays = {name: source.get_tensor(name) for name in source.keys()}
    if not np.array_equal(arrays["classes"], np.asarray([0, 1], dtype=np.int64)) or int(arrays["scaler_n_samples_seen"]) != 602:
        raise ProbeOfficialTestError("baseline checkpoint fitted state differs")
    evaluated = evaluate_frozen_linear_probe(
        hidden_states=hidden,
        label_records=labels_records,
        scaler_mean=arrays["scaler_mean"],
        scaler_scale=arrays["scaler_scale"],
        coefficient=arrays["candidate_coefficients"][SELECTED_CANDIDATE_INDEX],
        intercept=float(arrays["candidate_intercepts"][SELECTED_CANDIDATE_INDEX]),
    )
    logits_all = evaluated["decision_logits"]
    probabilities_all = evaluated["probabilities"]
    predictions = evaluated["predictions"]
    prediction_arrays = {
        "class_one_probabilities": np.ascontiguousarray(probabilities_all, dtype=np.float64),
        "decision_logits": np.ascontiguousarray(logits_all, dtype=np.float64),
        "predictions": np.ascontiguousarray(predictions, dtype=np.int64),
        "task_ids": np.ascontiguousarray(task_ids, dtype=np.int64),
    }
    prediction_path = candidate / "predictions.v1.safetensors"
    save_file(prediction_arrays, str(prediction_path), metadata=None)
    descriptor = os.open(prediction_path, os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)
    report = with_semantic(
        {
            "boundaries": {
                "candidate_selection_performed_on_test": False,
                "fit_or_partial_fit_calls": 0,
                "null_imputation_or_backfill": False,
                "official_metric_attempt_number": 1,
                "refit_performed": False,
                "threshold_search_performed": False,
            },
            "checkpoint": _file_reference(checkpoint_path, paths.project_root),
            "execution": dict(evaluation_context["execution"]),
            "inputs": {
                "features": _file_reference(paths.readiness_final / "features.v1.safetensors", paths.project_root),
                "labels": _file_reference(paths.readiness_final / "labels.v1.json", paths.project_root, semantic=labels_value["semantic_sha256"]),
                "readiness": _file_reference(paths.readiness_final / "readiness.v1.json", paths.project_root),
            },
            "model": {"candidate_C": SELECTED_C, "candidate_index": SELECTED_CANDIDATE_INDEX, "classification_threshold": CLASSIFICATION_THRESHOLD, "fit_row_count": 602},
            "predictions_artifact": _relocated_file_reference(
                prediction_path,
                paths.evaluation_final / "predictions.v1.safetensors",
                paths.project_root,
                semantic=sha256_bytes(
                    canonical_json_bytes(
                        {
                            name: {
                                "dtype": str(array.dtype),
                                "payload_sha256": sha256_bytes(array.tobytes(order="C")),
                                "shape": list(array.shape),
                            }
                            for name, array in sorted(prediction_arrays.items())
                        }
                    )
                ),
            ),
            "result": evaluated["result"],
            "runtime_identity": dict(evaluation_context["runtime_identity"]),
            "scope": "phase1h-official-test-evaluation-result-v1",
            "status": "complete",
            "summary": _summary_counts(labels_records),
        }
    )
    _write_exclusive(candidate / "result.v1.json", pretty_json_bytes(report))
    return report


def _verify_evaluation_local(
    paths: OfficialTestPaths, plan: OfficialPlan
) -> dict[str, Any]:
    if _stage_candidate(paths.evaluation_final).exists() or _stage_candidate(paths.evaluation_final).is_symlink():
        raise ProbeOfficialTestError("orphan evaluation candidate requires inspection")
    expected = {"predictions.v1.safetensors", "result.v1.json"}
    if not paths.evaluation_final.is_dir() or {item.name for item in paths.evaluation_final.iterdir()} != expected:
        raise ProbeOfficialTestError("evaluation local inventory differs")
    report = _verify_local_report(paths.evaluation_final / "result.v1.json", scope="phase1h-official-test-evaluation-result-v1")
    _validate_evaluation_report(paths, plan, report)
    return report


def verify_evaluation(paths: OfficialTestPaths, plan: OfficialPlan, *, strict_replay: bool) -> dict[str, Any]:
    _reject_evidence_orphan(paths.evidence["evaluation"])
    report = _verify_evaluation_local(paths, plan)
    evidence = _load_json(paths.evidence["evaluation"], "official evaluation evidence")
    _validate_stage_evidence_envelope(
        evidence, stage="evaluation", root=paths.project_root
    )
    expected_artifacts = [
        {
            "result": _file_reference(
                paths.evaluation_final / "result.v1.json",
                paths.project_root,
                semantic=report["semantic_sha256"],
            )
        }
    ]
    if (
        evidence.get("artifacts") != expected_artifacts
        or evidence.get("metrics") != report["result"]
        or evidence.get("model") != report["model"]
        or evidence.get("summary") != report["summary"]
        or evidence.get("plan") != {
            "plan_sha256": plan.plan_sha256,
            "row_count": len(plan.rows),
            "shard_count": len(plan.shards),
            "source_rows_sha256": plan.source_rows_sha256,
        }
    ):
        raise ProbeOfficialTestError("official evaluation evidence linkage differs")
    if strict_replay:
        candidate = paths.evaluation_final.parent / ".evaluation-replay"
        if candidate.exists():
            raise ProbeOfficialTestError("strict replay scratch path exists")
        candidate.mkdir()
        try:
            replay = build_evaluation_result(
                paths,
                candidate,
                evaluation_context={
                    "execution": report["execution"],
                    "runtime_identity": report["runtime_identity"],
                },
            )
            if canonical_json_bytes(replay) != canonical_json_bytes(report):
                raise ProbeOfficialTestError("strict evaluation replay differs")
        finally:
            for child in candidate.iterdir():
                child.unlink()
            candidate.rmdir()
    return report


def _validate_evaluation_report(
    paths: OfficialTestPaths,
    plan: OfficialPlan,
    report: Mapping[str, Any],
    *,
    artifact_directory: Path | None = None,
) -> None:
    expected_keys = {
        "boundaries", "checkpoint", "execution", "inputs", "model",
        "predictions_artifact", "result", "runtime_identity", "scope",
        "semantic_sha256", "status", "summary",
    }
    if set(report) != expected_keys:
        raise ProbeOfficialTestError("official evaluation result schema differs")
    _validate_execution_record(report["execution"], paths.project_root)
    _require_exact_json(
        report["boundaries"],
        {
            "candidate_selection_performed_on_test": False,
            "fit_or_partial_fit_calls": 0,
            "null_imputation_or_backfill": False,
            "official_metric_attempt_number": 1,
            "refit_performed": False,
            "threshold_search_performed": False,
        },
        "official evaluation boundaries",
    )
    _require_exact_json(
        report["model"],
        {
            "candidate_C": SELECTED_C,
            "candidate_index": SELECTED_CANDIDATE_INDEX,
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "fit_row_count": 602,
        },
        "official evaluation frozen model",
    )
    checkpoint = paths.project_root / BASELINE_CHECKPOINT_RELATIVE_PATH
    if report["checkpoint"] != _file_reference(checkpoint, paths.project_root):
        raise ProbeOfficialTestError("official evaluation checkpoint reference differs")
    labels_path = paths.readiness_final / "labels.v1.json"
    features_path = paths.readiness_final / "features.v1.safetensors"
    readiness_path = paths.readiness_final / "readiness.v1.json"
    labels_value = _load_json(labels_path, "compact official labels")
    expected_inputs = {
        "features": _file_reference(features_path, paths.project_root),
        "labels": _file_reference(
            labels_path,
            paths.project_root,
            semantic=labels_value["semantic_sha256"],
        ),
        "readiness": _file_reference(readiness_path, paths.project_root),
    }
    if report["inputs"] != expected_inputs:
        raise ProbeOfficialTestError("official evaluation input references differ")
    predictions = (
        paths.evaluation_final if artifact_directory is None else artifact_directory
    ) / "predictions.v1.safetensors"
    prediction_ref = report["predictions_artifact"]
    if type(prediction_ref) is not dict or set(prediction_ref) != {
        "file_sha256", "relative_path", "semantic_sha256", "size_bytes"
    }:
        raise ProbeOfficialTestError("official prediction artifact schema differs")
    actual_prediction_ref = _file_reference(predictions, paths.project_root)
    expected_prediction_relative = (
        paths.evaluation_final / "predictions.v1.safetensors"
    ).absolute().relative_to(paths.project_root.absolute()).as_posix()
    if (
        prediction_ref["file_sha256"] != actual_prediction_ref["file_sha256"]
        or prediction_ref["size_bytes"] != actual_prediction_ref["size_bytes"]
        or prediction_ref["relative_path"] != expected_prediction_relative
    ):
        raise ProbeOfficialTestError("official prediction artifact reference differs")
    _require_sha256(prediction_ref["semantic_sha256"], "prediction semantic hash")
    records = labels_value["records"]
    if report["summary"] != _summary_counts(records):
        raise ProbeOfficialTestError("official evaluation summary differs")
    result = report["result"]
    if type(result) is not dict or set(result) != {"overall", "subgroups"}:
        raise ProbeOfficialTestError("official metric result schema differs")
    label_counts = Counter(item["derived_tool_necessary"] for item in records)
    _validate_metric_value(
        result["overall"],
        assigned_count=EXPECTED_ROW_COUNT,
        label_zero_count=label_counts[0],
        label_one_count=label_counts[1],
    )
    groups = _assigned_groups(records)
    subgroups = result["subgroups"]
    if type(subgroups) is not list or len(subgroups) != len(groups):
        raise ProbeOfficialTestError("official subgroup metric inventory differs")
    for expected_group, subgroup in zip(groups, subgroups, strict=True):
        if type(subgroup) is not dict or set(subgroup) != {"dimension", "metrics", "value"} or subgroup["dimension"] != expected_group["dimension"] or subgroup["value"] != expected_group["value"]:
            raise ProbeOfficialTestError("official subgroup identity differs")
        members = [
            item
            for item in records
            if item[expected_group["dimension"]] == expected_group["value"]
        ]
        counts = Counter(item["derived_tool_necessary"] for item in members)
        _validate_metric_value(
            subgroup["metrics"],
            assigned_count=len(members),
            label_zero_count=counts[0],
            label_one_count=counts[1],
        )


def _validate_metric_value(
    value: Any,
    *,
    assigned_count: int,
    label_zero_count: int,
    label_one_count: int,
) -> None:
    keys = {
        "accuracy", "assigned_count", "auroc", "balanced_accuracy",
        "binary_coverage", "binary_valid_count", "confusion_tn_fp_fn_tp",
        "f1", "log_loss", "majority_class_accuracy_baseline", "precision",
        "prevalence", "q12", "recall", "specificity", "undefined_reasons",
    }
    if type(value) is not dict or set(value) != keys:
        raise ProbeOfficialTestError("official binary metric schema differs")
    binary_count = label_zero_count + label_one_count
    if type(value["assigned_count"]) is not int or value["assigned_count"] != assigned_count or type(value["binary_valid_count"]) is not int or value["binary_valid_count"] != binary_count:
        raise ProbeOfficialTestError("official metric population counts differ")
    expected_coverage = binary_count / assigned_count if assigned_count else None
    if (
        (expected_coverage is None and value["binary_coverage"] is not None)
        or (
            expected_coverage is not None
            and (
                type(value["binary_coverage"]) is not float
                or value["binary_coverage"] != expected_coverage
            )
        )
    ):
        raise ProbeOfficialTestError("official metric coverage differs")
    confusion = value["confusion_tn_fp_fn_tp"]
    if type(confusion) is not list or len(confusion) != 4 or any(type(item) is not int or item < 0 for item in confusion):
        raise ProbeOfficialTestError("official confusion schema differs")
    tn, fp, fn, tp = confusion
    if tn + fp != label_zero_count or fn + tp != label_one_count:
        raise ProbeOfficialTestError("official confusion/label counts differ")
    if binary_count:
        expected = {
            "accuracy": (tn + tp) / binary_count,
            "prevalence": label_one_count / binary_count,
            "majority_class_accuracy_baseline": max(label_zero_count, label_one_count) / binary_count,
            "precision": None if tp + fp == 0 else tp / (tp + fp),
            "recall": None if tp + fn == 0 else tp / (tp + fn),
            "specificity": None if tn + fp == 0 else tn / (tn + fp),
            "f1": None if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn),
        }
        expected["balanced_accuracy"] = (
            None
            if expected["recall"] is None or expected["specificity"] is None
            else (expected["recall"] + expected["specificity"]) / 2.0
        )
        for name, item in expected.items():
            if (
                (item is None and value[name] is not None)
                or (
                    item is not None
                    and (type(value[name]) is not float or value[name] != item)
                )
            ):
                raise ProbeOfficialTestError(f"official derived metric differs: {name}")
    else:
        for name in (
            "accuracy", "auroc", "balanced_accuracy", "f1", "log_loss",
            "majority_class_accuracy_baseline", "precision", "prevalence",
            "recall", "specificity",
        ):
            if value[name] is not None:
                raise ProbeOfficialTestError(f"zero-row official metric must be null: {name}")
    q12 = value["q12"]
    if type(q12) is not dict or set(q12) != {"auroc", "log_loss"}:
        raise ProbeOfficialTestError("official metric Q12 schema differs")
    for name in ("auroc", "log_loss"):
        raw = value[name]
        if raw is not None and (type(raw) is not float or not math.isfinite(raw)):
            raise ProbeOfficialTestError(f"official metric is non-finite: {name}")
        if q12[name] != _q12(raw):
            raise ProbeOfficialTestError(f"official metric Q12 differs: {name}")
    reasons = value["undefined_reasons"]
    if type(reasons) is not dict:
        raise ProbeOfficialTestError("official undefined-reason schema differs")
    expected_reasons: dict[str, str] = {}
    if assigned_count == 0:
        expected_reasons["binary_coverage"] = "undefined-zero-denominator"
    if binary_count == 0:
        for name in (
            "accuracy", "balanced_accuracy", "precision", "recall",
            "specificity", "f1", "auroc", "log_loss", "prevalence",
            "majority_class_accuracy_baseline",
        ):
            expected_reasons[name] = "undefined-zero-denominator"
    else:
        if tp + fp == 0:
            expected_reasons["precision"] = "undefined-zero-denominator"
        if tp + fn == 0:
            expected_reasons["recall"] = "undefined-zero-denominator"
        if tn + fp == 0:
            expected_reasons["specificity"] = "undefined-zero-denominator"
        if tp + fn == 0 or tn + fp == 0:
            expected_reasons["balanced_accuracy"] = (
                "undefined-zero-denominator"
            )
        if 2 * tp + fp + fn == 0:
            expected_reasons["f1"] = "undefined-zero-denominator"
        if label_zero_count == 0 or label_one_count == 0:
            expected_reasons["auroc"] = "undefined-one-class-subgroup"
    _require_exact_json(
        reasons, expected_reasons, "official undefined-reason mapping"
    )
    if binary_count > 0:
        if label_zero_count == 0 or label_one_count == 0:
            if value["auroc"] is not None or reasons.get("auroc") != "undefined-one-class-subgroup":
                raise ProbeOfficialTestError("one-class official AUROC policy differs")
        elif type(value["auroc"]) is not float or not 0.0 <= value["auroc"] <= 1.0 or "auroc" in reasons:
            raise ProbeOfficialTestError("two-class official AUROC differs")
        if type(value["log_loss"]) is not float or value["log_loss"] < 0.0 or "log_loss" in reasons:
            raise ProbeOfficialTestError("official log-loss policy differs")


def run_evaluation_transaction(
    *,
    paths: OfficialTestPaths,
    plan: OfficialPlan,
    execution: ExecutionContext,
    runtime_identity: Mapping[str, Any],
    production: bool,
) -> dict[str, Any]:
    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
        current_runtime = verify_evaluation_runtime()
        if canonical_json_bytes(current_runtime) != canonical_json_bytes(runtime_identity):
            raise ProbeOfficialTestError("production evaluation runtime capability differs")
    verify_readiness(paths, plan)
    if paths.evidence["evaluation"].exists():
        return verify_evaluation(paths, plan, strict_replay=False)
    if paths.evaluation_final.exists():
        report = _verify_evaluation_local(paths, plan)
        evidence = _stage_evidence(
            stage="evaluation",
            execution=execution,
            plan=plan,
            artifacts=[
                {
                    "result": _file_reference(
                        paths.evaluation_final / "result.v1.json",
                        paths.project_root,
                        semantic=report["semantic_sha256"],
                    )
                }
            ],
            summary=report["summary"],
        )
        evidence["metrics"] = report["result"]
        evidence["model"] = report["model"]
        evidence["semantic_sha256"] = semantic_sha256(evidence)
        _walk_raw_free(evidence)
        _write_tracked_evidence(
            paths.evidence["evaluation"], evidence, paths.project_root
        )
        return verify_evaluation(paths, plan, strict_replay=False)
    candidate, marker_value = _begin_candidate(paths.evaluation_final, "evaluation", execution, plan.plan_sha256)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = build_evaluation_result(
            paths,
            candidate,
            evaluation_context={
                "execution": dict(execution.git),
                "runtime_identity": dict(runtime_identity),
            },
        )
        _finish_candidate(
            candidate,
            paths.evaluation_final,
            lambda directory: _validate_evaluation_report(
                paths,
                plan,
                _verify_local_report(
                    directory / "result.v1.json",
                    scope="phase1h-official-test-evaluation-result-v1",
                ),
                artifact_directory=directory,
            ),
            expected_marker=marker_value,
        )
    evidence = _stage_evidence(
        stage="evaluation", execution=execution, plan=plan,
        artifacts=[{"result": _file_reference(paths.evaluation_final / "result.v1.json", paths.project_root, semantic=report["semantic_sha256"])}],
        summary=report["summary"],
    )
    evidence["metrics"] = report["result"]
    evidence["model"] = report["model"]
    evidence["semantic_sha256"] = semantic_sha256(evidence)
    _walk_raw_free(evidence)
    _write_tracked_evidence(paths.evidence["evaluation"], evidence, paths.project_root)
    return verify_evaluation(paths, plan, strict_replay=False)


def inspect_state(paths: OfficialTestPaths) -> dict[str, Any]:
    """Return a non-numeric fixed-leaf state summary."""

    candidates = []
    for parent in (paths.source_index.parent, paths.local_root, paths.labels_root / "shards", paths.features_root / "shards"):
        if parent.is_dir():
            candidates.extend(str(item.relative_to(paths.project_root)) for item in parent.iterdir() if item.name.startswith(".") and "candidate" in item.name)
    return {
        "source_manifest": paths.source_manifest.exists(),
        "source_index": paths.source_index.exists(),
        "preflight": paths.preflight_final.exists(),
        "labels_evidence": paths.evidence["labels"].exists(),
        "features_evidence": paths.evidence["features"].exists(),
        "readiness": paths.readiness_final.exists(),
        "readiness_evidence": paths.evidence["readiness"].exists(),
        "evaluation": paths.evaluation_final.exists(),
        "evaluation_evidence": paths.evidence["evaluation"].exists(),
        "orphan_candidates": sorted(candidates),
    }
