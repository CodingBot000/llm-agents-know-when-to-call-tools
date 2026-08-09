"""Fixed official-test materialization v3 runner core.

Structural imports are standard-library-only.  NumPy, Safetensors, Torch and
Transformers are imported only inside explicitly authorized numeric paths.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
import ctypes
import errno
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import traceback
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_contract_v3 as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "65809026a45c636cdb7fa0174a08a3904772564f"
EXPECTED_CONTRACT_SHA256 = (
    "9fd6c781b8fc9a006d3fff587c2aca54ff2eb12182dc5674ab7b166926aa1a50"
)
RUNNER_RELATIVE_PATHS = tuple(contract.PLANNED_RUNNER_RELATIVE_PATHS)
EXPECTED_ROW_COUNT = 2_250
FEATURE_SHAPE = (29, 2_048)
ATTEMPT_NAME = "attempt.v3.json"
LABEL_REPORT_NAME = "report.v3.json"
FEATURE_REPORT_NAME = "report.v3.json"
FEATURE_TENSOR_NAME = "features.v3.safetensors"
ROWS_PER_SHARD = 20
MARKER_TOP_LEVEL_FIELDS = {
    "artifact_namespace", "attempt_number", "contract", "execution",
    "plan", "scope", "semantic_sha256", "source", "stage", "status",
}
EVIDENCE_FIELDS_BY_STAGE = {
    "features": {
        "artifact_namespace", "boundaries", "contract", "execution",
        "inventory", "outcome", "preflight", "scope", "semantic_sha256",
        "source", "status",
    },
    "labels": {
        "artifact_namespace", "boundaries", "contract", "execution",
        "inventory", "outcome", "preflight", "scope", "semantic_sha256",
        "source", "status",
    },
    "preflight": {
        "artifact_namespace", "boundaries", "contract", "execution",
        "inventory", "outcome", "scope", "semantic_sha256", "source",
        "status",
    },
    "readiness": {
        "artifact_namespace", "boundaries", "contract", "execution",
        "inventory", "outcome", "scope", "semantic_sha256", "source",
        "status", "upstream",
    },
}
MARKER_STATUS_BY_STAGE = {
    stage: f"official_test_materialization_v3_{stage}_boundary_armed"
    for stage in ("preflight", "labels", "features", "readiness")
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_RAW_TRACKED_KEYS = frozenset(
    {
        "answer", "answers", "decoded_output", "feature_values",
        "hidden_states", "hidden_values", "input_ids", "instruction",
        "instructions", "label", "labels", "logits", "messages",
        "observations", "parameters", "predictions", "probabilities",
        "prompt", "prompts", "records", "steps", "task_id", "task_ids",
        "token_ids", "tools",
    }
)
_PRODUCTION_AUTHORIZATION = object()
_V2_SUCCESS_OUTPUT_RELATIVE_PATHS = (
    "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v2",
    (
        "experiments/manifests/"
        "phase1h_qwen3_1_7b_official_test_materialization_preflight.v2.json"
    ),
    (
        "experiments/manifests/"
        "phase1h_qwen3_1_7b_official_test_materialization_labels.v2.json"
    ),
    (
        "experiments/manifests/"
        "phase1h_qwen3_1_7b_official_test_materialization_features.v2.json"
    ),
    (
        "experiments/manifests/"
        "phase1h_qwen3_1_7b_official_test_materialization_readiness.v2.json"
    ),
)


class OfficialTestMaterializationV3Error(RuntimeError):
    """The fixed v3 execution or persisted state is invalid."""


class WarningCaptured(OfficialTestMaterializationV3Error):
    def __init__(self, metadata: Mapping[str, Any]) -> None:
        super().__init__(f"warning captured in {metadata['operation']}")
        self.metadata = dict(metadata)


@dataclass(frozen=True, slots=True)
class SourceRow:
    source_position: int
    task_id: int
    category: str
    environment: str
    difficulty: str
    source_semantic_sha256: str

    def value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "source_position": self.source_position,
            "source_semantic_sha256": self.source_semantic_sha256,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class Shard:
    shard_id: str
    category: str
    environment: str
    difficulty: str
    rows: tuple[SourceRow, ...]
    rows_sha256: str
    ordinal: int

    def value(self, *, include_ids: bool) -> dict[str, Any]:
        value: dict[str, Any] = {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "row_count": len(self.rows),
            "rows_sha256": self.rows_sha256,
            "shard_id": self.shard_id,
            "shard_ordinal": self.ordinal,
        }
        if include_ids:
            value["task_ids"] = [row.task_id for row in self.rows]
        return value


@dataclass(frozen=True, slots=True)
class MaterializationPlan:
    rows: tuple[SourceRow, ...]
    shards: tuple[Shard, ...]
    preflight_rows: tuple[SourceRow, ...]
    plan_sha256: str


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    contract_value: Mapping[str, Any]
    current_commit: str
    runner_commit: str
    runner_tree: str
    files: Mapping[str, Any]
    files_sha256: str

    def value(self) -> dict[str, Any]:
        return {
            "contract_commit": PREREGISTRATION_COMMIT,
            "current_commit": self.current_commit,
            "files": dict(self.files),
            "files_sha256": self.files_sha256,
            "runner_commit": self.runner_commit,
            "runner_tree": self.runner_tree,
        }


@dataclass(frozen=True, slots=True)
class MaterializationPaths:
    project_root: Path
    source_index: Path
    local_root: Path
    preflight_final: Path
    labels_root: Path
    features_root: Path
    readiness_final: Path
    candidates: Mapping[str, Path]
    evidence: Mapping[str, Path]

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "MaterializationPaths":
        root = project_root.absolute()
        local = root / contract.LOCAL_ROOT_RELATIVE_PATH
        return cls(
            project_root=root,
            source_index=root / contract.EXPECTED_REFERENCES["source_index"]["relative_path"],
            local_root=local,
            preflight_final=local / "preflight",
            labels_root=local / "labels",
            features_root=local / "features",
            readiness_final=local / "consolidated",
            candidates={
                stage: root / contract.CANDIDATE_RELATIVE_PATHS[stage]
                for stage in ("preflight", "labels", "features", "readiness")
            },
            evidence={
                stage: root / contract.EVIDENCE_RELATIVE_PATHS[stage]
                for stage in ("preflight", "labels", "features", "readiness")
            },
        )

    @classmethod
    def synthetic(cls, project_root: Path) -> "MaterializationPaths":
        root = project_root.absolute()
        local = root / "local/materialization-v3"
        return cls(
            project_root=root,
            source_index=root / "input/index.json",
            local_root=local,
            preflight_final=local / "preflight",
            labels_root=local / "labels",
            features_root=local / "features",
            readiness_final=local / "consolidated",
            candidates={stage: root / f"local/.{stage}.candidate" for stage in ("preflight", "labels", "features", "readiness")},
            evidence={stage: root / f"tracked/{stage}.json" for stage in ("preflight", "labels", "features", "readiness")},
        )


@dataclass(frozen=True, slots=True)
class LabelOperationResult:
    inputs: Mapping[str, Any]
    observations: tuple[Mapping[str, Any], ...]
    runtime: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class FeatureOperationResult:
    inputs: Mapping[str, Any]
    observations: tuple[Mapping[str, Any], ...]
    runtime: Mapping[str, Any]
    hidden_states: Any
    input_token_counts: Any
    layer_indices: Any
    task_ids: Any


@dataclass(frozen=True, slots=True)
class IdAdapterBatch:
    tasks: tuple[Any, ...]
    transient_to_official: Mapping[int, int]
    transient_source_hashes: Mapping[int, str]
    original_source_hashes: Mapping[int, str]


def _assert_json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestMaterializationV3Error(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestMaterializationV3Error(f"non-string JSON key at {path}")
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestMaterializationV3Error(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes({key: item for key, item in value.items() if key != "semantic_sha256"}))


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _require_regular(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OfficialTestMaterializationV3Error(f"invalid JSON in {label}") from error
    if type(value) is not dict:
        raise OfficialTestMaterializationV3Error(f"{label} must be an object")
    _assert_json_safe(value)
    if "semantic_sha256" in value and value["semantic_sha256"] != semantic_sha256(value):
        raise OfficialTestMaterializationV3Error(f"{label} semantic hash differs")
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise OfficialTestMaterializationV3Error(f"{label} escapes project root") from error
    current = root
    if stat.S_ISLNK(os.lstat(current).st_mode):
        raise OfficialTestMaterializationV3Error("project root symlink is forbidden")
    for part in relative.parts:
        current = current / part
        try:
            observed = os.lstat(current)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(observed.st_mode):
            raise OfficialTestMaterializationV3Error(f"{label} contains a symlink")


def _require_regular(path: Path, label: str) -> None:
    try:
        observed = os.lstat(path)
    except FileNotFoundError as error:
        raise OfficialTestMaterializationV3Error(f"missing {label}") from error
    if not stat.S_ISREG(observed.st_mode):
        raise OfficialTestMaterializationV3Error(f"{label} is not a regular file")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"refusing to overwrite existing path: {path}"
        )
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
        raise OfficialTestMaterializationV3Error(
            f"competing destination exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise OfficialTestMaterializationV3Error(
            f"competing destination exists: {destination}"
        ) from error
    _fsync_directory(destination.parent)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"competing final directory exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or destination.exists():
                raise OfficialTestMaterializationV3Error(
                    f"competing final directory exists: {destination}"
                )
            raise OfficialTestMaterializationV3Error(
                f"exclusive directory rename failed: errno={number}"
            )
    else:
        # Production is hard-gated to Darwin/MPS.  This fallback exists for
        # synthetic tests on other platforms.
        os.rename(source, destination)
    _fsync_directory(destination.parent)


def _file_reference(
    path: Path,
    root: Path,
    *,
    semantic: str | None = None,
    destination: Path | None = None,
) -> dict[str, Any]:
    _assert_below(root, path, "referenced artifact")
    _require_regular(path, "referenced artifact")
    target = path if destination is None else destination
    _assert_below(root, target, "referenced artifact destination")
    value: dict[str, Any] = {
        "file_sha256": sha256_file(path),
        "relative_path": target.absolute().relative_to(root.absolute()).as_posix(),
        "size_bytes": os.lstat(path).st_size,
    }
    if semantic is not None:
        if type(semantic) is not str or not _SHA256.fullmatch(semantic):
            raise OfficialTestMaterializationV3Error("artifact semantic hash differs")
        value["semantic_sha256"] = semantic
    return value


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key in _RAW_TRACKED_KEYS:
                raise OfficialTestMaterializationV3Error(
                    f"raw tracked key forbidden at {path}.{key}"
                )
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _write_tracked_evidence(path: Path, value: Mapping[str, Any], root: Path) -> None:
    _walk_raw_free(value)
    payload = pretty_json_bytes(value)
    candidate = path.parent / f".{path.name}.candidate"
    _assert_below(root, path, "tracked evidence")
    _assert_below(root, candidate, "tracked evidence candidate")
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            "orphan tracked evidence candidate exists"
        )
    if path.exists() or path.is_symlink():
        raise OfficialTestMaterializationV3Error("tracked evidence already exists")
    _write_exclusive(candidate, payload)
    if candidate.read_bytes() != payload:
        raise OfficialTestMaterializationV3Error("evidence candidate bytes differ")
    _publish_file_no_clobber(candidate, path)
    candidate.unlink()
    _fsync_directory(path.parent)


def _reject_evidence_orphan(path: Path) -> None:
    candidate = path.parent / f".{path.name}.candidate"
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"orphan tracked evidence candidate requires inspection: {candidate}"
        )


def _normalise_warning_path(filename: str) -> str:
    path = Path(filename)
    if not path.is_absolute():
        return path.as_posix()[:300]
    for root, prefix in ((PROJECT_ROOT, "project"), (Path(sys.prefix), "python-prefix")):
        try:
            return f"{prefix}/{path.relative_to(root).as_posix()}"[:300]
        except ValueError:
            continue
    return f"external/{path.name}"[:300]


def _warning_metadata(
    *, operation: str, message: Warning, category: type[Warning], filename: str,
    lineno: int,
) -> dict[str, Any]:
    text = str(message)
    if len(text) > 500 or any(ord(char) < 32 and char != "\t" for char in text):
        raise OfficialTestMaterializationV3Error("warning message is unsafe")
    frames = [
        {
            "function": frame.name[:200],
            "source_line": int(frame.lineno),
            "source_path": _normalise_warning_path(frame.filename),
        }
        for frame in traceback.extract_stack(limit=24)[:-2]
    ]
    return {
        "category_module": category.__module__,
        "category_qualname": category.__qualname__,
        "message": text,
        "message_sha256": sha256_bytes(text.encode("utf-8")),
        "operation": operation,
        "source_line": int(lineno),
        "source_path": _normalise_warning_path(filename),
        "trace_frames": frames,
    }


def warning_terminal(operation: str, call: Callable[[], Any]) -> Any:
    class _FirstWarning(RuntimeError):
        pass

    captured: dict[str, Any] = {}

    def showwarning(
        message: Warning,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        del file, line
        captured.update(
            _warning_metadata(
                operation=operation,
                message=message,
                category=category,
                filename=filename,
                lineno=lineno,
            )
        )
        raise _FirstWarning

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = showwarning
        try:
            return call()
        except _FirstWarning as error:
            raise WarningCaptured(captured) from error


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise OfficialTestMaterializationV3Error(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _git_is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    result = subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant], cwd=root, capture_output=True, check=False)
    return result.returncode == 0


def _execution_files(root: Path) -> dict[str, Any]:
    relatives = tuple(dict.fromkeys((
        contract.CONTRACT_RELATIVE_PATH,
        *RUNNER_RELATIVE_PATHS,
        *(item["relative_path"] for item in contract.EXPECTED_REFERENCES.values()),
    )))
    files: dict[str, Any] = {}
    for relative in relatives:
        path = root / relative
        _assert_below(root, path, f"execution file {relative}")
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise OfficialTestMaterializationV3Error(f"execution file differs: {relative}")
        expected = next(
            (
                item for item in contract.EXPECTED_REFERENCES.values()
                if item["relative_path"] == relative
            ),
            None,
        )
        if expected is not None and (
            sha256_file(path) != expected["file_sha256"]
            or observed.st_size != expected["size_bytes"]
        ):
            raise OfficialTestMaterializationV3Error(
                f"anchored reference differs: {relative}"
            )
        files[relative] = {"file_sha256": sha256_file(path), "size_bytes": observed.st_size}
    return files


def _assert_v2_terminal_failure_state(root: Path) -> None:
    candidate = (
        root
        / contract.EXPECTED_REFERENCES["v2_attempt_marker"]["relative_path"]
    ).parent
    _assert_below(root, candidate, "preserved v2 candidate")
    if (
        candidate.is_symlink()
        or not candidate.is_dir()
        or {item.name for item in candidate.iterdir()}
        != {"attempt.v2.json", "failure.v2.json"}
    ):
        raise OfficialTestMaterializationV3Error(
            "preserved v2 failure inventory differs"
        )
    for relative in _V2_SUCCESS_OUTPUT_RELATIVE_PATHS:
        path = root / relative
        _assert_below(root, path, "preserved v2 success-output absence")
        if path.exists() or path.is_symlink():
            raise OfficialTestMaterializationV3Error(
                f"unexpected v2 success output exists: {relative}"
            )


def capture_execution_context(project_root: Path = PROJECT_ROOT, *, require_clean: bool = True) -> ExecutionContext:
    root = project_root.absolute()
    contract_path = root / contract.CONTRACT_RELATIVE_PATH
    if sha256_file(contract_path) != EXPECTED_CONTRACT_SHA256:
        raise OfficialTestMaterializationV3Error("materialization v3 contract hash differs")
    contract_value = _load_json(contract_path, "materialization v3 contract")
    current = _git(root, "rev-parse", "HEAD")
    if require_clean and _git(root, "status", "--porcelain", "--untracked-files=all"):
        raise OfficialTestMaterializationV3Error("production worktree must be clean")
    if not _git_is_ancestor(root, PREREGISTRATION_COMMIT, current):
        raise OfficialTestMaterializationV3Error("contract commit is not an ancestor")
    _assert_v2_terminal_failure_state(root)
    for relative in RUNNER_RELATIVE_PATHS:
        if not _git(root, "ls-files", "--error-unmatch", relative):
            raise OfficialTestMaterializationV3Error(f"runner is not tracked: {relative}")
    runner_commit = _git(root, "log", "-1", "--format=%H", "--", *RUNNER_RELATIVE_PATHS)
    if not runner_commit or not _git_is_ancestor(root, PREREGISTRATION_COMMIT, runner_commit) or not _git_is_ancestor(root, runner_commit, current):
        raise OfficialTestMaterializationV3Error("runner commit ancestry differs")
    files = _execution_files(root)
    return ExecutionContext(
        contract_value=contract_value,
        current_commit=current,
        runner_commit=runner_commit,
        runner_tree=_git(root, "rev-parse", f"{runner_commit}^{{tree}}"),
        files=files,
        files_sha256=sha256_bytes(canonical_json_bytes(files)),
    )


def assert_execution_context_current(context: ExecutionContext, *, require_clean: bool) -> None:
    current = capture_execution_context(PROJECT_ROOT, require_clean=require_clean)
    if canonical_json_bytes(current.value()) != canonical_json_bytes(context.value()):
        raise OfficialTestMaterializationV3Error("execution source changed")


def require_committed_file(path: Path, *, context: ExecutionContext) -> None:
    _assert_below(PROJECT_ROOT, path, "required committed evidence")
    _require_regular(path, "required committed evidence")
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if _git(PROJECT_ROOT, "ls-files", "--error-unmatch", relative) != relative:
        raise OfficialTestMaterializationV3Error(f"required evidence is not tracked: {relative}")
    blob = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT, capture_output=True, check=False)
    if blob.returncode != 0 or blob.stdout != path.read_bytes():
        raise OfficialTestMaterializationV3Error(f"required evidence is not committed current bytes: {relative}")
    if not _git_is_ancestor(PROJECT_ROOT, context.runner_commit, context.current_commit):
        raise OfficialTestMaterializationV3Error("evidence commit does not descend from runner")


def validate_paths(paths: MaterializationPaths, *, production: bool) -> None:
    if not production:
        if paths.project_root == PROJECT_ROOT or paths.project_root in PROJECT_ROOT.parents or PROJECT_ROOT in paths.project_root.parents:
            raise OfficialTestMaterializationV3Error("synthetic namespace overlaps production repository")
    for path in (
        paths.source_index, paths.local_root, paths.preflight_final,
        paths.labels_root, paths.features_root, paths.readiness_final,
        *paths.candidates.values(), *paths.evidence.values(),
    ):
        _assert_below(paths.project_root, path, "materialization path")
    if production and paths != MaterializationPaths.production(paths.project_root):
        raise OfficialTestMaterializationV3Error("production paths differ")


def _task_from_value(value: Any) -> Any:
    from agent_tool_reliability.datasets.when2tool import When2ToolTask
    expected = {"answer", "difficulty", "env_name", "id", "instruction", "multi_step", "parameters", "steps", "tags", "tools"}
    if type(value) is not dict or set(value) != expected:
        raise OfficialTestMaterializationV3Error("source task schema differs")
    if type(value["id"]) is not int or type(value["multi_step"]) is not bool or value["multi_step"] is not False:
        raise OfficialTestMaterializationV3Error("source task identity differs")
    return When2ToolTask(
        id=value["id"], difficulty=value["difficulty"], multi_step=False,
        instruction=value["instruction"], env_name=value["env_name"],
        tools=tuple(value["tools"]), parameters=dict(value["parameters"]),
        answer=value["answer"], steps=tuple(value["steps"]), tags=tuple(value["tags"]),
    )


def load_source_and_plan(paths: MaterializationPaths) -> tuple[tuple[Any, ...], MaterializationPlan]:
    value = _load_json(paths.source_index, "source-index v2 predecessor")
    if sha256_file(paths.source_index) != contract.EXPECTED_REFERENCES["source_index"]["file_sha256"]:
        raise OfficialTestMaterializationV3Error("source-index bytes differ")
    raw_rows = value.get("rows")
    if type(raw_rows) is not list or len(raw_rows) != EXPECTED_ROW_COUNT:
        raise OfficialTestMaterializationV3Error("source-index row count differs")
    tasks = tuple(_task_from_value(item.get("task")) for item in raw_rows)
    from agent_tool_reliability.datasets.when2tool import (
        task_sha256,
        validate_source_tasks,
    )
    validate_source_tasks(tasks, expected_rows=EXPECTED_ROW_COUNT)
    for position, (item, task) in enumerate(zip(raw_rows, tasks, strict=True)):
        if type(item) is not dict or set(item) != {
            "category", "source_position", "source_semantic_sha256", "task"
        }:
            raise OfficialTestMaterializationV3Error("source index row schema differs")
        if type(item["source_position"]) is not int or item["source_position"] != position or item["source_semantic_sha256"] != task_sha256(task):
            raise OfficialTestMaterializationV3Error("source index row binding differs")
    rows = tuple(
        SourceRow(
            source_position=item["source_position"], task_id=task.id,
            category=item["category"], environment=task.env_name,
            difficulty=task.difficulty,
            source_semantic_sha256=item["source_semantic_sha256"],
        )
        for item, task in zip(raw_rows, tasks, strict=True)
    )
    configured = _load_json(
        PROJECT_ROOT
        / contract.EXPECTED_REFERENCES["v2_contract"]["relative_path"],
        "materialization v2 predecessor contract",
    )["inputs"]["materialization_plan"]
    if sha256_bytes(canonical_json_bytes([row.value() for row in rows])) != configured["full_row_reference_sha256"]:
        raise OfficialTestMaterializationV3Error("source rows differ from preregistered plan")
    row_by_position = {row.source_position: row for row in rows}
    shards: list[Shard] = []
    for item in configured["shards"]:
        selected = tuple(
            row for row in rows
            if row.category == item["category"]
            and row.environment == item["environment"]
            and row.difficulty == item["difficulty"]
        )
        start = (item["shard_ordinal"] - 1) * ROWS_PER_SHARD
        selected = selected[start : start + item["row_count"]]
        if sha256_bytes(canonical_json_bytes([row.value() for row in selected])) != item["rows_sha256"]:
            raise OfficialTestMaterializationV3Error("source shard binding differs")
        shards.append(Shard(
            shard_id=item["shard_id"], category=item["category"],
            environment=item["environment"], difficulty=item["difficulty"],
            rows=selected, rows_sha256=item["rows_sha256"], ordinal=item["shard_ordinal"],
        ))
    preflight = tuple(row_by_position[item["source_position"]] for item in configured["preflight"])
    if [row.value() for row in preflight] != configured["preflight"]:
        raise OfficialTestMaterializationV3Error("preflight row binding differs")
    plan_hash = sha256_bytes(canonical_json_bytes({
        "row_reference_sha256": configured["full_row_reference_sha256"],
        "shards_sha256": configured["shards_sha256"],
        "preflight_task_ids_sha256": configured["preflight_task_ids_sha256"],
    }))
    return tasks, MaterializationPlan(rows, tuple(shards), preflight, plan_hash)


def _source_summary(plan: MaterializationPlan) -> dict[str, Any]:
    return {
        "plan_sha256": plan.plan_sha256,
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
        "source_index_sha256": contract.EXPECTED_REFERENCES["source_index"]["file_sha256"],
    }


def _contract_reference() -> dict[str, Any]:
    return {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }


def _marker_value(
    *, stage: str, execution: ExecutionContext, plan: MaterializationPlan,
    unit_sha256: str,
) -> dict[str, Any]:
    statuses = MARKER_STATUS_BY_STAGE
    if stage not in statuses or not _SHA256.fullmatch(unit_sha256):
        raise OfficialTestMaterializationV3Error("attempt marker stage differs")
    return with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "contract": _contract_reference(),
            "execution": execution.value(),
            "plan": {
                **_source_summary(plan),
                "unit_sha256": unit_sha256,
            },
            "scope": f"phase1h-official-test-materialization-{stage}-attempt-v3",
            "source": {
                "index_reference_sha256": contract.EXPECTED_REFERENCES["source_index"]["file_sha256"],
                "official_test_rows_accessed": True,
            },
            "stage": stage,
            "status": statuses[stage],
        }
    )


def _validate_marker(
    value: Mapping[str, Any], *, expected: Mapping[str, Any]
) -> None:
    expected_keys = MARKER_TOP_LEVEL_FIELDS
    if type(value) is not dict or set(value) != expected_keys:
        raise OfficialTestMaterializationV3Error("attempt marker schema differs")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationV3Error("attempt marker differs")


def _begin_candidate(
    *, stage: str, final: Path, candidate: Path, execution: ExecutionContext,
    plan: MaterializationPlan, unit_sha256: str,
) -> dict[str, Any]:
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"orphan {stage} candidate requires inspection"
        )
    if final.exists() or final.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"existing {stage} final requires verification"
        )
    candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(candidate)
    _fsync_directory(candidate.parent)
    marker = _marker_value(
        stage=stage, execution=execution, plan=plan, unit_sha256=unit_sha256
    )
    _write_exclusive(candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_directory(candidate)
    return marker


def _finish_candidate(
    *, candidate: Path, final: Path, expected_marker: Mapping[str, Any],
    verifier: Callable[[Path, bool], Any],
) -> None:
    # All warning-capable numerical validation is complete while the durable
    # marker still exists.  Post-unlink work is byte/schema-only.
    verifier(candidate, True)
    marker_path = candidate / ATTEMPT_NAME
    marker = _load_json(marker_path, "attempt marker")
    _validate_marker(marker, expected=expected_marker)
    marker_path.unlink()
    _fsync_directory(candidate)
    _rename_directory_no_replace(candidate, final)


def _directory_inventory(directory: Path) -> set[str]:
    if directory.is_symlink() or not directory.is_dir():
        raise OfficialTestMaterializationV3Error("artifact directory is invalid")
    return {item.name for item in directory.iterdir()}


def shard_final(paths: MaterializationPaths, kind: str, shard: Shard) -> Path:
    if kind == "labels":
        return paths.labels_root / f"{shard.shard_id}.v3.json"
    if kind == "features":
        return paths.features_root / f"{shard.shard_id}.v3.json"
    raise OfficialTestMaterializationV3Error("shard kind differs")


def _summary_counts(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [item["derived_tool_necessary"] for item in observations]
    return {
        "assigned_count": len(values),
        "binary_valid_count": sum(value in (0, 1) for value in values),
        "label_one_count": sum(value == 1 for value in values),
        "label_zero_count": sum(value == 0 for value in values),
        "null_count": sum(value is None for value in values),
    }


def _runtime_value(run: Any) -> dict[str, Any]:
    return {
        "model": run.model_runtime.to_dict(),
        "tasks": [item.to_dict() for item in run.task_runtime],
    }


def _validate_input_runtime(
    inputs: Any, runtime: Any, shard: Shard, kind: str
) -> None:
    if type(inputs) is not dict or set(inputs) != {
        "aggregate_sha256", "kind", "max_tokens", "min_tokens", "selected", "total_tokens"
    } or inputs["kind"] != kind:
        raise OfficialTestMaterializationV3Error(f"{kind} input schema differs")
    selected = inputs["selected"]
    if type(selected) is not list or [item.get("task_id") for item in selected] != [
        row.task_id for row in shard.rows
    ]:
        raise OfficialTestMaterializationV3Error(f"{kind} input binding differs")
    if type(runtime) is not dict or set(runtime) != {"model", "tasks"}:
        raise OfficialTestMaterializationV3Error(f"{kind} runtime schema differs")
    if type(runtime["tasks"]) is not list or [item.get("task_id") for item in runtime["tasks"]] != [
        row.task_id for row in shard.rows
    ]:
        raise OfficialTestMaterializationV3Error(f"{kind} runtime binding differs")
    model = runtime["model"]
    if type(model) is not dict or model.get("attention_implementation") != "eager" or model.get("silent_device_fallback") is not False:
        raise OfficialTestMaterializationV3Error("model runtime policy differs")
    if model.get("parameter_devices") != ["mps"] or model.get("floating_parameter_dtypes") != ["float16"]:
        raise OfficialTestMaterializationV3Error("model runtime device differs")
    if any(model.get("loading_info_counts", {}).get(key) != 0 for key in ("error_msgs", "mismatched_keys", "missing_keys", "unexpected_keys")):
        raise OfficialTestMaterializationV3Error("model loading information differs")


def build_label_report(
    *, shard: Shard, result: LabelOperationResult
) -> dict[str, Any]:
    observations = [dict(item) for item in result.observations]
    if len(observations) != len(shard.rows):
        raise OfficialTestMaterializationV3Error("label observation count differs")
    for row, item in zip(shard.rows, observations, strict=True):
        if item.get("task_id") != row.task_id or item.get("environment") != row.environment or item.get("difficulty") != row.difficulty or item.get("source_semantic_sha256") != row.source_semantic_sha256:
            raise OfficialTestMaterializationV3Error("label observation binding differs")
        item["category"] = row.category
    value = {
        "inputs": dict(result.inputs),
        "observations": observations,
        "runtime": dict(result.runtime),
        "scope": "phase1h-official-test-label-shard-v3",
        "shard": shard.value(include_ids=True),
        "status": "complete",
        "summary": _summary_counts(observations),
    }
    return with_semantic(value)


def _validate_label_report(value: Mapping[str, Any], shard: Shard) -> None:
    expected_top = {
        "inputs", "observations", "runtime", "scope", "semantic_sha256",
        "shard", "status", "summary",
    }
    if type(value) is not dict or set(value) != expected_top or value["scope"] != "phase1h-official-test-label-shard-v3" or value["status"] != "complete":
        raise OfficialTestMaterializationV3Error("label report envelope differs")
    if value["semantic_sha256"] != semantic_sha256(value) or value["shard"] != shard.value(include_ids=True):
        raise OfficialTestMaterializationV3Error("label report binding differs")
    observations = value["observations"]
    expected_keys = {
        "ambiguous_actions", "category", "derived_tool_necessary", "difficulty",
        "environment", "executed_tool_calls", "format_failures",
        "rejected_tool_call_attempts", "rounds", "source_semantic_sha256",
        "status", "task_id", "terminal_failures", "terminal_reason",
    }
    status_by_label = {0: "correct", 1: "wrong_value", None: "unresolved"}
    if type(observations) is not list or len(observations) != len(shard.rows):
        raise OfficialTestMaterializationV3Error("label observation count differs")
    for row, item in zip(shard.rows, observations, strict=True):
        if type(item) is not dict or set(item) != expected_keys:
            raise OfficialTestMaterializationV3Error("label observation schema differs")
        label = item["derived_tool_necessary"]
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise OfficialTestMaterializationV3Error("label type differs")
        if item["status"] != status_by_label[label] or item["task_id"] != row.task_id or item["category"] != row.category or item["environment"] != row.environment or item["difficulty"] != row.difficulty or item["source_semantic_sha256"] != row.source_semantic_sha256:
            raise OfficialTestMaterializationV3Error("label row differs")
        if type(item["rounds"]) is not list or not 1 <= len(item["rounds"]) <= 2:
            raise OfficialTestMaterializationV3Error("label round count differs")
        for name in ("ambiguous_actions", "executed_tool_calls", "format_failures", "rejected_tool_call_attempts", "terminal_failures"):
            if type(item[name]) is not int or item[name] < 0:
                raise OfficialTestMaterializationV3Error("label count differs")
        if item["executed_tool_calls"] != 0:
            raise OfficialTestMaterializationV3Error("tool execution is forbidden")
    if value["summary"] != _summary_counts(observations):
        raise OfficialTestMaterializationV3Error("label summary differs")
    _validate_input_runtime(value["inputs"], value["runtime"], shard, "label")


def _feature_arrays(result: FeatureOperationResult) -> dict[str, Any]:
    import numpy as np

    arrays = {
        "hidden_states": np.ascontiguousarray(result.hidden_states, dtype=np.float32),
        "input_token_counts": np.ascontiguousarray(result.input_token_counts, dtype=np.int64),
        "layer_indices": np.ascontiguousarray(result.layer_indices, dtype=np.int64),
        "task_ids": np.ascontiguousarray(result.task_ids, dtype=np.int64),
    }
    return arrays


def _tensor_inventory(arrays: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "dtype": str(value.dtype),
            "payload_sha256": sha256_bytes(value.tobytes(order="C")),
            "shape": list(value.shape),
        }
        for name, value in sorted(arrays.items())
    }


def _validate_feature_arrays(arrays: Mapping[str, Any], shard: Shard) -> None:
    import numpy as np

    if set(arrays) != {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}:
        raise OfficialTestMaterializationV3Error("feature tensor keys differ")
    expected_shapes = {
        "hidden_states": (len(shard.rows), *FEATURE_SHAPE),
        "input_token_counts": (len(shard.rows),),
        "layer_indices": (FEATURE_SHAPE[0],),
        "task_ids": (len(shard.rows),),
    }
    if any(tuple(arrays[name].shape) != shape for name, shape in expected_shapes.items()):
        raise OfficialTestMaterializationV3Error("feature tensor shapes differ")
    if arrays["hidden_states"].dtype != np.float32 or any(
        arrays[name].dtype != np.int64
        for name in ("input_token_counts", "layer_indices", "task_ids")
    ):
        raise OfficialTestMaterializationV3Error("feature tensor dtypes differ")
    if not np.array_equal(arrays["task_ids"], np.asarray([row.task_id for row in shard.rows], dtype=np.int64)) or not np.array_equal(arrays["layer_indices"], np.arange(FEATURE_SHAPE[0], dtype=np.int64)):
        raise OfficialTestMaterializationV3Error("feature tensor identifiers differ")
    hidden = arrays["hidden_states"]
    if not bool(np.isfinite(hidden).all()) or bool(np.any(np.all(hidden == 0.0, axis=(1, 2)))):
        raise OfficialTestMaterializationV3Error("feature tensor values differ")


def _write_feature_checkpoint(
    path: Path, result: FeatureOperationResult, shard: Shard
) -> dict[str, Any]:
    from safetensors.numpy import save

    arrays = _feature_arrays(result)
    _validate_feature_arrays(arrays, shard)
    payload = save(arrays, metadata=None)
    _write_exclusive(path, payload)
    inventory = _tensor_inventory(arrays)
    return {
        "inventory": inventory,
        "semantic_sha256": sha256_bytes(canonical_json_bytes(inventory)),
    }


def build_feature_report(
    *, shard: Shard, result: FeatureOperationResult, checkpoint: Mapping[str, Any]
) -> dict[str, Any]:
    observations = [dict(item) for item in result.observations]
    if len(observations) != len(shard.rows):
        raise OfficialTestMaterializationV3Error("feature observation count differs")
    for row, item in zip(shard.rows, observations, strict=True):
        if item.get("task_id") != row.task_id or item.get("environment") != row.environment or item.get("difficulty") != row.difficulty or item.get("source_semantic_sha256") != row.source_semantic_sha256 or item.get("feature_shape") != list(FEATURE_SHAPE) or item.get("all_finite") is not True or item.get("any_nonzero") is not True:
            raise OfficialTestMaterializationV3Error("feature observation binding differs")
        item["category"] = row.category
    return with_semantic(
        {
            "artifact": dict(checkpoint),
            "inputs": dict(result.inputs),
            "observations": observations,
            "runtime": dict(result.runtime),
            "scope": "phase1h-official-test-feature-shard-v3",
            "shard": shard.value(include_ids=True),
            "status": "complete",
            "summary": {
                "all_finite": True,
                "all_rows_nonzero": True,
                "row_count": len(shard.rows),
            },
        }
    )


def _read_feature_checkpoint(path: Path) -> dict[str, Any]:
    from safetensors.numpy import safe_open

    _require_regular(path, "feature tensor")
    with safe_open(str(path), framework="np") as source:
        if source.metadata() is not None:
            raise OfficialTestMaterializationV3Error("feature tensor metadata differs")
        if set(source.keys()) != {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}:
            raise OfficialTestMaterializationV3Error("feature tensor keys differ")
        return {name: source.get_tensor(name) for name in source.keys()}


def _validate_feature_report(
    value: Mapping[str, Any], shard: Shard, tensor_path: Path, *, numeric: bool
) -> None:
    expected_top = {
        "artifact", "inputs", "observations", "runtime", "scope",
        "semantic_sha256", "shard", "status", "summary",
    }
    if type(value) is not dict or set(value) != expected_top or value["scope"] != "phase1h-official-test-feature-shard-v3" or value["status"] != "complete":
        raise OfficialTestMaterializationV3Error("feature report envelope differs")
    if value["semantic_sha256"] != semantic_sha256(value) or value["shard"] != shard.value(include_ids=True):
        raise OfficialTestMaterializationV3Error("feature report binding differs")
    observations = value["observations"]
    expected_keys = {
        "all_finite", "any_nonzero", "category", "difficulty", "environment",
        "feature_shape", "feature_values_sha256", "input_ids_sha256",
        "input_token_count", "last_token_id", "last_token_index",
        "source_semantic_sha256", "task_id",
    }
    if type(observations) is not list or len(observations) != len(shard.rows):
        raise OfficialTestMaterializationV3Error("feature observation count differs")
    for row, item in zip(shard.rows, observations, strict=True):
        if type(item) is not dict or set(item) != expected_keys:
            raise OfficialTestMaterializationV3Error("feature observation schema differs")
        if item["task_id"] != row.task_id or item["category"] != row.category or item["environment"] != row.environment or item["difficulty"] != row.difficulty or item["source_semantic_sha256"] != row.source_semantic_sha256 or item["feature_shape"] != list(FEATURE_SHAPE) or item["all_finite"] is not True or item["any_nonzero"] is not True:
            raise OfficialTestMaterializationV3Error("feature observation row differs")
        for name in ("feature_values_sha256", "input_ids_sha256"):
            if type(item[name]) is not str or not _SHA256.fullmatch(item[name]):
                raise OfficialTestMaterializationV3Error("feature observation hash differs")
    if value["summary"] != {"all_finite": True, "all_rows_nonzero": True, "row_count": len(shard.rows)}:
        raise OfficialTestMaterializationV3Error("feature summary differs")
    _validate_input_runtime(value["inputs"], value["runtime"], shard, "feature")
    artifact = value["artifact"]
    if type(artifact) is not dict or set(artifact) != {"file_sha256", "inventory", "relative_path", "semantic_sha256", "size_bytes"}:
        raise OfficialTestMaterializationV3Error("feature artifact schema differs")
    if artifact["file_sha256"] != sha256_file(tensor_path) or artifact["size_bytes"] != os.lstat(tensor_path).st_size:
        raise OfficialTestMaterializationV3Error("feature artifact reference differs")
    if numeric:
        arrays = warning_terminal("feature-checkpoint-validation", lambda: _read_feature_checkpoint(tensor_path))
        warning_terminal("feature-state-validation", lambda: _validate_feature_arrays(arrays, shard))
        inventory = warning_terminal("feature-inventory", lambda: _tensor_inventory(arrays))
        if artifact["inventory"] != inventory or artifact["semantic_sha256"] != sha256_bytes(canonical_json_bytes(inventory)):
            raise OfficialTestMaterializationV3Error("feature tensor inventory differs")
        for index, item in enumerate(observations):
            if item["feature_values_sha256"] != sha256_bytes(arrays["hidden_states"][index].tobytes(order="C")):
                raise OfficialTestMaterializationV3Error("feature row payload hash differs")


def _verify_label_final(path: Path, shard: Shard) -> dict[str, Any]:
    value = _load_json(path, "label shard report")
    _validate_label_report(value, shard)
    return value


def _verify_feature_directory(
    directory: Path, shard: Shard, *, marker_allowed: bool, numeric: bool
) -> dict[str, Any]:
    expected = {FEATURE_REPORT_NAME, FEATURE_TENSOR_NAME}
    if marker_allowed:
        expected.add(ATTEMPT_NAME)
    if _directory_inventory(directory) != expected:
        raise OfficialTestMaterializationV3Error("feature directory inventory differs")
    report = _load_json(directory / FEATURE_REPORT_NAME, "feature shard report")
    _validate_feature_report(
        report, shard, directory / FEATURE_TENSOR_NAME, numeric=numeric
    )
    return report


def _feature_tensor_final(paths: MaterializationPaths, shard: Shard) -> Path:
    return paths.features_root / f"{shard.shard_id}.v3.safetensors"


def _verify_feature_final(
    paths: MaterializationPaths, shard: Shard, *, numeric: bool
) -> dict[str, Any]:
    report_path = shard_final(paths, "features", shard)
    tensor_path = _feature_tensor_final(paths, shard)
    if report_path.is_symlink() or tensor_path.is_symlink():
        raise OfficialTestMaterializationV3Error("feature final symlink is forbidden")
    report = _load_json(report_path, "feature shard report")
    _validate_feature_report(report, shard, tensor_path, numeric=numeric)
    expected_relative = tensor_path.relative_to(paths.project_root).as_posix()
    if report["artifact"]["relative_path"] != expected_relative:
        raise OfficialTestMaterializationV3Error("feature tensor path binding differs")
    return report


def _publish_feature_candidate(
    *, paths: MaterializationPaths, candidate: Path, report_final: Path,
    tensor_final: Path, marker: Mapping[str, Any], shard: Shard,
) -> dict[str, Any]:
    if _directory_inventory(candidate) != {
        ATTEMPT_NAME, FEATURE_REPORT_NAME, FEATURE_TENSOR_NAME
    }:
        raise OfficialTestMaterializationV3Error("feature candidate inventory differs")
    report = _verify_feature_directory(
        candidate, shard, marker_allowed=True, numeric=True
    )
    if report["artifact"]["relative_path"] != tensor_final.relative_to(
        paths.project_root
    ).as_posix():
        raise OfficialTestMaterializationV3Error("feature tensor path binding differs")
    _validate_marker(
        _load_json(candidate / ATTEMPT_NAME, "attempt marker"), expected=marker
    )
    (candidate / ATTEMPT_NAME).unlink()
    _fsync_directory(candidate)
    # Tensor is linked first and report last.  Any crash leaves the fixed
    # candidate directory in place and the next invocation fails closed.
    _publish_file_no_clobber(candidate / FEATURE_TENSOR_NAME, tensor_final)
    _publish_file_no_clobber(candidate / FEATURE_REPORT_NAME, report_final)
    (candidate / FEATURE_TENSOR_NAME).unlink()
    (candidate / FEATURE_REPORT_NAME).unlink()
    os.rmdir(candidate)
    _fsync_directory(candidate.parent)
    return _verify_feature_final(paths, shard, numeric=True)


def _adapter_unit_reference(unit_id: str) -> Mapping[str, Any]:
    path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
    if sha256_file(path) != EXPECTED_CONTRACT_SHA256:
        raise OfficialTestMaterializationV3Error(
            "adapter contract bytes changed before operation"
        )
    value = _load_json(
        path,
        "materialization v3 contract",
    )
    units = value.get("inputs", {}).get("adapter_plan", {}).get("unit_bindings")
    if type(units) is not list:
        raise OfficialTestMaterializationV3Error("adapter plan differs")
    matches = [item for item in units if item.get("unit_id") == unit_id]
    if len(matches) != 1:
        raise OfficialTestMaterializationV3Error("adapter unit differs")
    return matches[0]


def _adapt_tasks_for_qwen(
    tasks: Sequence[Any], shard: Shard, *, production: bool
) -> IdAdapterBatch:
    """Map official IDs to train-valid transient IDs for one operation.

    The returned objects exist in memory only.  Persisted reports are built
    exclusively after :func:`restore_label_result` or
    :func:`restore_feature_result` has put the official identity back.
    """

    if not production:
        raise OfficialTestMaterializationV3Error(
            "the official ID adapter is production-authorized only"
        )
    adapted, transient_to_official, pairs = _derive_transient_tasks(tasks, shard)
    from agent_tool_reliability.datasets.when2tool import task_sha256

    transient_hashes: dict[int, str] = {}
    original_hashes: dict[int, str] = {}
    for transient_task, row in zip(adapted, shard.rows, strict=True):
        transient_id = transient_task.id
        transient_hashes[transient_id] = task_sha256(transient_task)
        original_hashes[row.task_id] = row.source_semantic_sha256
    expected = _adapter_unit_reference(shard.shard_id)
    observed = {
        "binding_sha256": sha256_bytes(canonical_json_bytes(pairs)),
        "official_ids_sha256": sha256_bytes(
            canonical_json_bytes([pair[0] for pair in pairs])
        ),
        "row_count": len(pairs),
        "transient_ids_sha256": sha256_bytes(
            canonical_json_bytes([pair[1] for pair in pairs])
        ),
        "unit_id": shard.shard_id,
    }
    if canonical_json_bytes(observed) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationV3Error(
            "adapter mapping differs from preregistration"
        )
    return IdAdapterBatch(
        tasks=tuple(adapted),
        transient_to_official=transient_to_official,
        transient_source_hashes=transient_hashes,
        original_source_hashes=original_hashes,
    )


def _derive_transient_tasks(
    tasks: Sequence[Any], shard: Shard
) -> tuple[tuple[Any, ...], dict[int, int], list[list[int]]]:
    if len(tasks) != len(shard.rows) or not tasks:
        raise OfficialTestMaterializationV3Error("adapter row count differs")
    adapted: list[Any] = []
    transient_to_official: dict[int, int] = {}
    pairs: list[list[int]] = []
    preflight = shard.shard_id == "preflight-exact15"
    for position, (task, row) in enumerate(
        zip(tasks, shard.rows, strict=True), start=1
    ):
        if task.id != row.task_id or type(task.id) is not int:
            raise OfficialTestMaterializationV3Error(
                "adapter task/source binding differs"
            )
        official_ordinal = task.id % 1_000
        if not 501 <= official_ordinal <= 550:
            raise OfficialTestMaterializationV3Error(
                "adapter official ordinal differs"
            )
        prefix = task.id - official_ordinal
        transient_ordinal = 1 if preflight else position
        if not 1 <= transient_ordinal <= len(tasks):
            raise OfficialTestMaterializationV3Error(
                "adapter transient ordinal differs"
            )
        transient_id = prefix + transient_ordinal
        if transient_id in transient_to_official:
            raise OfficialTestMaterializationV3Error(
                "adapter transient ID is not unique"
            )
        adapted.append(replace(task, id=transient_id))
        transient_to_official[transient_id] = task.id
        pairs.append([task.id, transient_id])
    return tuple(adapted), transient_to_official, pairs


def _restore_items(
    items: Sequence[Mapping[str, Any]],
    *,
    adapter: IdAdapterBatch,
    shard: Shard,
    restore_source_hash: bool,
) -> list[dict[str, Any]]:
    by_official: dict[int, dict[str, Any]] = {}
    for item in items:
        if type(item) is not dict or type(item.get("task_id")) is not int:
            raise OfficialTestMaterializationV3Error(
                "adapter result item differs"
            )
        transient_id = item["task_id"]
        official_id = adapter.transient_to_official.get(transient_id)
        if official_id is None or official_id in by_official:
            raise OfficialTestMaterializationV3Error(
                "adapter result identity differs"
            )
        restored = deepcopy(dict(item))
        restored["task_id"] = official_id
        if restore_source_hash:
            if "source_semantic_sha256" not in restored:
                raise OfficialTestMaterializationV3Error(
                    "adapter result source hash is missing"
                )
            restored["source_semantic_sha256"] = adapter.original_source_hashes[
                official_id
            ]
        by_official[official_id] = restored
    expected_ids = [row.task_id for row in shard.rows]
    if set(by_official) != set(expected_ids):
        raise OfficialTestMaterializationV3Error(
            "adapter result coverage differs"
        )
    return [by_official[task_id] for task_id in expected_ids]


def _restore_inputs(
    value: Mapping[str, Any], *, adapter: IdAdapterBatch, shard: Shard
) -> dict[str, Any]:
    restored = deepcopy(dict(value))
    selected = restored.get("selected")
    if type(selected) is not list:
        raise OfficialTestMaterializationV3Error(
            "adapter input summary differs"
        )
    restored_selected = _restore_items(
        selected,
        adapter=adapter,
        shard=shard,
        restore_source_hash=True,
    )
    restored["selected"] = restored_selected
    restored["aggregate_sha256"] = sha256_bytes(
        canonical_json_bytes(restored_selected)
    )
    return restored


def _restore_runtime(
    value: Mapping[str, Any], *, adapter: IdAdapterBatch, shard: Shard
) -> dict[str, Any]:
    restored = deepcopy(dict(value))
    tasks = restored.get("tasks")
    if type(tasks) is not list:
        raise OfficialTestMaterializationV3Error("adapter runtime differs")
    restored["tasks"] = _restore_items(
        tasks,
        adapter=adapter,
        shard=shard,
        restore_source_hash=False,
    )
    return restored


def restore_label_result(
    *, run: Any, inputs: Mapping[str, Any], adapter: IdAdapterBatch, shard: Shard
) -> LabelOperationResult:
    observations = _restore_items(
        [item.to_dict() for item in run.observations],
        adapter=adapter,
        shard=shard,
        restore_source_hash=True,
    )
    return LabelOperationResult(
        inputs=_restore_inputs(inputs, adapter=adapter, shard=shard),
        observations=tuple(observations),
        runtime=_restore_runtime(
            _runtime_value(run), adapter=adapter, shard=shard
        ),
    )


def restore_feature_result(
    *, run: Any, inputs: Mapping[str, Any], adapter: IdAdapterBatch, shard: Shard
) -> FeatureOperationResult:
    transient_ids = run.task_ids.tolist()
    if type(transient_ids) is not list or any(
        type(task_id) is not int for task_id in transient_ids
    ):
        raise OfficialTestMaterializationV3Error(
            "adapter feature tensor IDs differ"
        )
    index_by_official: dict[int, int] = {}
    for index, transient_id in enumerate(transient_ids):
        official_id = adapter.transient_to_official.get(transient_id)
        if official_id is None or official_id in index_by_official:
            raise OfficialTestMaterializationV3Error(
                "adapter feature tensor identity differs"
            )
        index_by_official[official_id] = index
    official_ids = [row.task_id for row in shard.rows]
    if set(index_by_official) != set(official_ids):
        raise OfficialTestMaterializationV3Error(
            "adapter feature tensor coverage differs"
        )
    indices = [index_by_official[task_id] for task_id in official_ids]
    observations = _restore_items(
        [item.to_dict() for item in run.observations],
        adapter=adapter,
        shard=shard,
        restore_source_hash=True,
    )
    return FeatureOperationResult(
        inputs=_restore_inputs(inputs, adapter=adapter, shard=shard),
        observations=tuple(observations),
        runtime=_restore_runtime(
            _runtime_value(run), adapter=adapter, shard=shard
        ),
        hidden_states=run.hidden_states[indices],
        input_token_counts=run.input_token_counts[indices],
        layer_indices=run.layer_indices,
        task_ids=official_ids,
    )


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
        raise OfficialTestMaterializationV3Error(
            "official materialization requires exact MPS/FP16"
        )
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise OfficialTestMaterializationV3Error("MPS fallback must be disabled")
    return verified, load_verified_tokenizer(verified), selection


def _run_production_label_operation(
    tasks: Sequence[Any], shard: Shard
) -> LabelOperationResult:
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        run_qwen_probe_label_generation,
        tokenize_probe_label_inputs,
    )

    adapter = _adapt_tasks_for_qwen(tasks, shard, production=True)
    verified, tokenizer, selection = _production_materialization_context()
    inputs = tokenize_probe_label_inputs(tokenizer, adapter.tasks)
    run = run_qwen_probe_label_generation(
        verified=verified,
        tokenizer=tokenizer,
        tasks=adapter.tasks,
        source_semantic_hashes=adapter.transient_source_hashes,
        tokenization=inputs,
        selection=selection,
    )
    return restore_label_result(
        run=run,
        inputs=inputs.to_dict(),
        adapter=adapter,
        shard=shard,
    )


def _run_production_feature_operation(
    tasks: Sequence[Any], shard: Shard
) -> FeatureOperationResult:
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        run_qwen_probe_hidden_extraction,
        tokenize_probe_feature_inputs,
    )

    adapter = _adapt_tasks_for_qwen(tasks, shard, production=True)
    verified, tokenizer, selection = _production_materialization_context()
    inputs = tokenize_probe_feature_inputs(tokenizer, adapter.tasks)
    run = run_qwen_probe_hidden_extraction(
        verified=verified,
        tokenizer=tokenizer,
        tasks=adapter.tasks,
        source_semantic_hashes=adapter.transient_source_hashes,
        tokenization=inputs,
        selection=selection,
    )
    return restore_feature_result(
        run=run,
        inputs=inputs.to_dict(),
        adapter=adapter,
        shard=shard,
    )


def _preflight_shard(plan: MaterializationPlan) -> Shard:
    rows_hash = sha256_bytes(canonical_json_bytes([row.value() for row in plan.preflight_rows]))
    return Shard(
        shard_id="preflight-exact15",
        category="multiple",
        environment="multiple",
        difficulty="multiple",
        rows=plan.preflight_rows,
        rows_sha256=rows_hash,
        ordinal=1,
    )


def _task_map(tasks: Sequence[Any]) -> dict[int, Any]:
    result = {task.id: task for task in tasks}
    if len(result) != len(tasks):
        raise OfficialTestMaterializationV3Error("duplicate source task ID")
    return result


def _assert_stage_prerequisite(
    *, stage: str, paths: MaterializationPaths, context: ExecutionContext
) -> None:
    predecessors = {
        "labels": ("preflight",),
        "features": ("preflight", "labels"),
        "readiness": ("preflight", "labels", "features"),
    }.get(stage, ())
    for predecessor in predecessors:
        require_committed_file(paths.evidence[predecessor], context=context)


def _publish_label_candidate(
    *, candidate: Path, final: Path, marker: Mapping[str, Any], shard: Shard
) -> dict[str, Any]:
    if _directory_inventory(candidate) != {ATTEMPT_NAME, LABEL_REPORT_NAME}:
        raise OfficialTestMaterializationV3Error("label candidate inventory differs")
    report = _verify_label_final(candidate / LABEL_REPORT_NAME, shard)
    _validate_marker(_load_json(candidate / ATTEMPT_NAME, "attempt marker"), expected=marker)
    # Payload is complete and strictly verified before the marker is removed.
    (candidate / ATTEMPT_NAME).unlink()
    _fsync_directory(candidate)
    final.parent.mkdir(parents=True, exist_ok=True)
    _publish_file_no_clobber(candidate / LABEL_REPORT_NAME, final)
    (candidate / LABEL_REPORT_NAME).unlink()
    os.rmdir(candidate)
    _fsync_directory(candidate.parent)
    return _verify_label_final(final, shard)


def run_materialization_shard(
    *, kind: str, shard: Shard, tasks_by_id: Mapping[int, Any],
    paths: MaterializationPaths, plan: MaterializationPlan,
    execution: ExecutionContext,
    operation: Callable[[Sequence[Any], Shard], LabelOperationResult | FeatureOperationResult],
    production: bool,
    _authorization: object | None = None,
) -> tuple[str, bool]:
    if kind not in {"labels", "features"}:
        raise OfficialTestMaterializationV3Error("materialization kind differs")
    validate_paths(paths, production=production)
    if production and _authorization is not _PRODUCTION_AUTHORIZATION:
        raise OfficialTestMaterializationV3Error("production authorization is required")
    if not production and (
        operation in {_run_production_label_operation, _run_production_feature_operation}
        or len(plan.rows) == EXPECTED_ROW_COUNT
    ):
        raise OfficialTestMaterializationV3Error(
            "synthetic execution cannot use production data or operations"
        )
    final = shard_final(paths, kind, shard)
    tensor_final = _feature_tensor_final(paths, shard) if kind == "features" else None
    candidate = paths.candidates[kind]
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"orphan {kind} candidate requires inspection"
        )
    if production:
        assert_execution_context_current(execution, require_clean=True)
        _assert_stage_prerequisite(stage=kind, paths=paths, context=execution)
        expected_operation = (
            _run_production_label_operation
            if kind == "labels"
            else _run_production_feature_operation
        )
        if operation is not expected_operation:
            raise OfficialTestMaterializationV3Error("production operation differs")
    if final.exists() or final.is_symlink() or (
        tensor_final is not None and (tensor_final.exists() or tensor_final.is_symlink())
    ):
        if kind == "labels":
            return _verify_label_final(final, shard)["semantic_sha256"], False
        return _verify_feature_final(paths, shard, numeric=True)["semantic_sha256"], False
    marker = _begin_candidate(
        stage=kind,
        final=final,
        candidate=candidate,
        execution=execution,
        plan=plan,
        unit_sha256=shard.rows_sha256,
    )
    selected = [tasks_by_id[row.task_id] for row in shard.rows]
    result = warning_terminal(
        f"{kind}-operation", lambda: operation(selected, shard)
    )
    if kind == "labels":
        if type(result) is not LabelOperationResult:
            raise OfficialTestMaterializationV3Error("label operation result differs")
        report = warning_terminal(
            "label-report-validation", lambda: build_label_report(shard=shard, result=result)
        )
        _write_exclusive(candidate / LABEL_REPORT_NAME, pretty_json_bytes(report))
        if production:
            assert_execution_context_current(execution, require_clean=True)
        published = _publish_label_candidate(
            candidate=candidate, final=final, marker=marker, shard=shard
        )
    else:
        if type(result) is not FeatureOperationResult:
            raise OfficialTestMaterializationV3Error("feature operation result differs")
        assert tensor_final is not None
        checkpoint = warning_terminal(
            "feature-checkpoint-write",
            lambda: _write_feature_checkpoint(
                candidate / FEATURE_TENSOR_NAME, result, shard
            ),
        )
        checkpoint = {
            **_file_reference(
                candidate / FEATURE_TENSOR_NAME,
                paths.project_root,
                semantic=checkpoint["semantic_sha256"],
                destination=tensor_final,
            ),
            "inventory": checkpoint["inventory"],
        }
        report = warning_terminal(
            "feature-report-validation",
            lambda: build_feature_report(
                shard=shard, result=result, checkpoint=checkpoint
            ),
        )
        _write_exclusive(candidate / FEATURE_REPORT_NAME, pretty_json_bytes(report))
        if production:
            assert_execution_context_current(execution, require_clean=True)
        published = _publish_feature_candidate(
            paths=paths,
            candidate=candidate,
            report_final=final,
            tensor_final=tensor_final,
            marker=marker,
            shard=shard,
        )
    return published["semantic_sha256"], True


def _boundaries(stage: str) -> dict[str, Any]:
    return {
        "feature_materialization_performed": stage in {"preflight", "features", "readiness"},
        "label_materialization_performed": stage in {"preflight", "labels", "readiness"},
        "manual_row_exclusion": False,
        "network_accessed": False,
        "official_test_metric_or_performance_observed": False,
        "official_test_rows_accessed": True,
        "prediction_or_metric_computed": False,
        "probe_refit_performed": False,
        "raw_per_row_values_tracked": False,
    }


def _execution_from_value(value: Mapping[str, Any]) -> ExecutionContext:
    required = {
        "contract_commit", "current_commit", "files", "files_sha256",
        "runner_commit", "runner_tree",
    }
    if type(value) is not dict or set(value) != required:
        raise OfficialTestMaterializationV3Error("execution evidence schema differs")
    for name in ("contract_commit", "current_commit", "runner_commit"):
        if type(value[name]) is not str or re.fullmatch(r"[0-9a-f]{40}", value[name]) is None:
            raise OfficialTestMaterializationV3Error("execution commit differs")
    if type(value["runner_tree"]) is not str or re.fullmatch(r"[0-9a-f]{40}", value["runner_tree"]) is None:
        raise OfficialTestMaterializationV3Error("execution tree differs")
    if type(value["files"]) is not dict or type(value["files_sha256"]) is not str or not _SHA256.fullmatch(value["files_sha256"]):
        raise OfficialTestMaterializationV3Error("execution files differ")
    return ExecutionContext(
        contract_value={},
        current_commit=value["current_commit"],
        runner_commit=value["runner_commit"],
        runner_tree=value["runner_tree"],
        files=value["files"],
        files_sha256=value["files_sha256"],
    )


def _validate_persisted_execution(value: Mapping[str, Any], *, production: bool) -> None:
    stored = _execution_from_value(value)
    if stored.value()["contract_commit"] != PREREGISTRATION_COMMIT:
        raise OfficialTestMaterializationV3Error("stored contract commit differs")
    if stored.files_sha256 != sha256_bytes(canonical_json_bytes(stored.files)):
        raise OfficialTestMaterializationV3Error("stored execution file digest differs")
    if production:
        current_commit = _git(PROJECT_ROOT, "rev-parse", "HEAD")
        if not _git_is_ancestor(PROJECT_ROOT, stored.current_commit, current_commit):
            raise OfficialTestMaterializationV3Error("stored execution is not an ancestor")
        if not _git_is_ancestor(PROJECT_ROOT, stored.runner_commit, stored.current_commit):
            raise OfficialTestMaterializationV3Error("stored runner ancestry differs")
        if stored.runner_tree != _git(PROJECT_ROOT, "rev-parse", f"{stored.runner_commit}^{{tree}}"):
            raise OfficialTestMaterializationV3Error("stored runner tree differs")
        current_files = _execution_files(PROJECT_ROOT)
        if canonical_json_bytes(current_files) != canonical_json_bytes(stored.files):
            raise OfficialTestMaterializationV3Error("stored execution files changed")


def _stage_evidence(
    *, stage: str, execution: ExecutionContext, plan: MaterializationPlan,
    inventory: Sequence[Mapping[str, Any]], outcome: Mapping[str, Any],
    preflight: Mapping[str, Any] | None = None,
    upstream: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": _boundaries(stage),
        "contract": _contract_reference(),
        "execution": execution.value(),
        "inventory": list(inventory),
        "outcome": dict(outcome),
        "scope": f"phase1h-official-test-materialization-{stage}-evidence-v3",
        "source": _source_summary(plan),
        "status": "complete",
    }
    if stage in {"labels", "features"}:
        if preflight is None:
            raise OfficialTestMaterializationV3Error("preflight reference is required")
        value["preflight"] = dict(preflight)
    if stage == "readiness":
        if upstream is None:
            raise OfficialTestMaterializationV3Error("readiness upstream is required")
        value["upstream"] = dict(upstream)
    return with_semantic(value)


def _validate_stage_evidence(
    value: Mapping[str, Any], *, stage: str, plan: MaterializationPlan,
    production: bool,
) -> None:
    fields = EVIDENCE_FIELDS_BY_STAGE[stage]
    if type(value) is not dict or set(value) != fields:
        raise OfficialTestMaterializationV3Error(f"{stage} evidence schema differs")
    if value["semantic_sha256"] != semantic_sha256(value) or value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE or value["scope"] != f"phase1h-official-test-materialization-{stage}-evidence-v3" or value["status"] != "complete":
        raise OfficialTestMaterializationV3Error(f"{stage} evidence envelope differs")
    if value["contract"] != _contract_reference() or value["source"] != _source_summary(plan) or value["boundaries"] != _boundaries(stage):
        raise OfficialTestMaterializationV3Error(f"{stage} evidence binding differs")
    _walk_raw_free(value)
    _validate_persisted_execution(value["execution"], production=production)


def _preflight_reference(paths: MaterializationPaths) -> dict[str, Any]:
    evidence = paths.evidence["preflight"]
    _require_regular(evidence, "preflight evidence")
    value = _load_json(evidence, "preflight evidence")
    return _file_reference(
        evidence,
        paths.project_root,
        semantic=value["semantic_sha256"],
    )


def _completion_inventory(
    *, stage: str, paths: MaterializationPaths, plan: MaterializationPlan,
    numeric: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = paths.labels_root if stage == "labels" else paths.features_root
    expected_names = {
        f"{shard.shard_id}.v3.json" for shard in plan.shards
    }
    if stage == "features":
        expected_names.update(
            f"{shard.shard_id}.v3.safetensors" for shard in plan.shards
        )
    if root.is_symlink() or not root.is_dir() or {
        item.name for item in root.iterdir()
    } != expected_names:
        raise OfficialTestMaterializationV3Error(
            f"{stage} final inventory differs"
        )
    inventory: list[dict[str, Any]] = []
    label_observations: list[Mapping[str, Any]] = []
    for shard in plan.shards:
        if stage == "labels":
            report_path = shard_final(paths, stage, shard)
            report = _verify_label_final(report_path, shard)
            label_observations.extend(report["observations"])
            inventory.append(
                {
                    "report": _file_reference(
                        report_path,
                        paths.project_root,
                        semantic=report["semantic_sha256"],
                    ),
                    "row_count": len(shard.rows),
                    "rows_sha256": shard.rows_sha256,
                    "shard_id": shard.shard_id,
                }
            )
        else:
            report = _verify_feature_final(paths, shard, numeric=numeric)
            report_path = shard_final(paths, stage, shard)
            tensor_path = _feature_tensor_final(paths, shard)
            inventory.append(
                {
                    "report": _file_reference(
                        report_path,
                        paths.project_root,
                        semantic=report["semantic_sha256"],
                    ),
                    "row_count": len(shard.rows),
                    "rows_sha256": shard.rows_sha256,
                    "shard_id": shard.shard_id,
                    "tensor": _file_reference(
                        tensor_path,
                        paths.project_root,
                        semantic=report["artifact"]["semantic_sha256"],
                    ),
                }
            )
    outcome: dict[str, Any] = {
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
        "stage": stage,
    }
    if stage == "labels":
        outcome.update(_summary_counts(label_observations))
    else:
        outcome.update(
            {
                "all_finite": True,
                "all_rows_nonzero": True,
                "feature_shape_per_row": list(FEATURE_SHAPE),
            }
        )
    return inventory, outcome


def write_completion_evidence(
    *, stage: str, paths: MaterializationPaths, plan: MaterializationPlan,
    execution: ExecutionContext, production: bool,
    _authorization: object | None = None,
) -> dict[str, Any]:
    if stage not in {"labels", "features"}:
        raise OfficialTestMaterializationV3Error("completion stage differs")
    validate_paths(paths, production=production)
    if production and _authorization is not _PRODUCTION_AUTHORIZATION:
        raise OfficialTestMaterializationV3Error("production authorization is required")
    _reject_evidence_orphan(paths.evidence[stage])
    if paths.candidates[stage].exists() or paths.candidates[stage].is_symlink():
        raise OfficialTestMaterializationV3Error("stage candidate blocks completion")
    if paths.evidence[stage].exists() or paths.evidence[stage].is_symlink():
        return verify_completion_evidence(
            stage=stage, paths=paths, plan=plan, production=production
        )
    if production:
        assert_execution_context_current(execution, require_clean=True)
        _assert_stage_prerequisite(stage=stage, paths=paths, context=execution)
    recovery_marker = _begin_recovery_candidate(
        stage=stage,
        candidate=paths.candidates[stage],
        plan=plan,
        execution=execution,
        unit_sha256=plan.plan_sha256,
    )
    inventory, outcome = _completion_inventory(
        stage=stage, paths=paths, plan=plan, numeric=True
    )
    evidence = _stage_evidence(
        stage=stage,
        execution=execution,
        plan=plan,
        inventory=inventory,
        outcome=outcome,
        preflight=_preflight_reference(paths),
    )
    if production:
        assert_execution_context_current(execution, require_clean=True)
    _write_tracked_evidence(paths.evidence[stage], evidence, paths.project_root)
    _clear_successful_recovery_candidate(
        candidate=paths.candidates[stage], marker=recovery_marker
    )
    return verify_completion_evidence(
        stage=stage, paths=paths, plan=plan, production=production
    )


def verify_completion_evidence(
    *, stage: str, paths: MaterializationPaths, plan: MaterializationPlan,
    production: bool,
) -> dict[str, Any]:
    _reject_evidence_orphan(paths.evidence[stage])
    if paths.candidates[stage].exists() or paths.candidates[stage].is_symlink():
        raise OfficialTestMaterializationV3Error("stage candidate blocks verification")
    value = _load_json(paths.evidence[stage], f"{stage} evidence")
    _validate_stage_evidence(value, stage=stage, plan=plan, production=production)
    inventory, outcome = _completion_inventory(
        stage=stage, paths=paths, plan=plan, numeric=True
    )
    expected = _stage_evidence(
        stage=stage,
        execution=_execution_from_value(value["execution"]),
        plan=plan,
        inventory=inventory,
        outcome=outcome,
        preflight=_preflight_reference(paths),
    )
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationV3Error(f"{stage} evidence differs")
    return value


def _validate_preflight_local(
    paths: MaterializationPaths, plan: MaterializationPlan, directory: Path,
    *, marker_allowed: bool, numeric: bool,
) -> dict[str, Any]:
    expected = {
        "features.v3.json", "features.v3.safetensors", "labels.v3.json",
    }
    if marker_allowed:
        expected.add(ATTEMPT_NAME)
    if _directory_inventory(directory) != expected:
        raise OfficialTestMaterializationV3Error("preflight inventory differs")
    shard = _preflight_shard(plan)
    label = _load_json(directory / "labels.v3.json", "preflight labels")
    _validate_label_report(label, shard)
    feature = _load_json(directory / "features.v3.json", "preflight features")
    _validate_feature_report(
        feature,
        shard,
        directory / "features.v3.safetensors",
        numeric=numeric,
    )
    if feature["artifact"]["relative_path"] != (
        paths.preflight_final / "features.v3.safetensors"
    ).relative_to(paths.project_root).as_posix():
        raise OfficialTestMaterializationV3Error(
            "preflight feature tensor path binding differs"
        )
    expected_checks = {
        "feature_all_finite": True,
        "feature_all_rows_nonzero": True,
        "feature_shape_exact": True,
        "label_backend_valid": True,
        "row_binding_exact": True,
        "runtime_policy_exact": True,
        "warning_count_zero": True,
    }
    return {
        "checks": expected_checks,
        "feature_report": feature,
        "label_report": label,
    }


def _failure_adapter_mapping(
    tasks: Sequence[Any], shard: Shard
) -> Mapping[int, int]:
    try:
        _, mapping, _ = _derive_transient_tasks(tasks, shard)
    except Exception:
        return {}
    return mapping


def _sanitize_failure_text(
    text: str, transient_to_official: Mapping[int, int]
) -> str:
    result = text
    for transient, official in sorted(
        transient_to_official.items(), key=lambda item: len(str(item[0])), reverse=True
    ):
        result = re.sub(
            rf"(?<!\d){re.escape(str(transient))}(?!\d)",
            str(official),
            result,
        )
    return result


def _failure_record(
    error: Exception,
    *,
    operation: str,
    transient_to_official: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    redactions = transient_to_official or {}
    if isinstance(error, WarningCaptured):
        detail = deepcopy(error.metadata)
        if type(detail.get("message")) is str:
            detail["message"] = _sanitize_failure_text(
                detail["message"], redactions
            )
            detail["message_sha256"] = sha256_bytes(
                detail["message"].encode("utf-8")
            )
        outcome = "warning-captured"
    else:
        message = _sanitize_failure_text(str(error), redactions)
        if len(message) > 500 or any(ord(char) < 32 and char != "\t" for char in message):
            message = "unsafe-error-message-redacted"
        detail = {
            "category_module": type(error).__module__,
            "category_qualname": type(error).__qualname__,
            "message": message,
            "message_sha256": sha256_bytes(message.encode("utf-8")),
            "operation": operation,
        }
        outcome = "operation-failed-without-warning"
    return with_semantic(
        {
            "detail": dict(detail),
            "outcome": outcome,
            "scope": "phase1h-official-test-materialization-preflight-failure-v3",
            "status": "terminal-candidate-preserved",
        }
    )


def _preflight_evidence(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    execution: ExecutionContext, local: Mapping[str, Any],
) -> dict[str, Any]:
    inventory = [
        {
            "feature_report": _file_reference(
                paths.preflight_final / "features.v3.json",
                paths.project_root,
                semantic=local["feature_report"]["semantic_sha256"],
            ),
            "feature_tensor": _file_reference(
                paths.preflight_final / "features.v3.safetensors",
                paths.project_root,
                semantic=local["feature_report"]["artifact"]["semantic_sha256"],
            ),
            "label_report": _file_reference(
                paths.preflight_final / "labels.v3.json",
                paths.project_root,
                semantic=local["label_report"]["semantic_sha256"],
            ),
        }
    ]
    return _stage_evidence(
        stage="preflight",
        execution=execution,
        plan=plan,
        inventory=inventory,
        outcome={
            "outcome": "infrastructure-passed",
            "preflight_row_count": len(plan.preflight_rows),
            "warning_count": 0,
        },
    )


def verify_preflight(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    production: bool,
) -> dict[str, Any]:
    validate_paths(paths, production=production)
    _reject_evidence_orphan(paths.evidence["preflight"])
    if paths.candidates["preflight"].exists() or paths.candidates["preflight"].is_symlink():
        raise OfficialTestMaterializationV3Error(
            "orphan preflight candidate requires inspection"
        )
    local = _validate_preflight_local(
        paths, plan, paths.preflight_final, marker_allowed=False, numeric=True
    )
    evidence = _load_json(paths.evidence["preflight"], "preflight evidence")
    _validate_stage_evidence(
        evidence, stage="preflight", plan=plan, production=production
    )
    expected = _preflight_evidence(
        paths=paths,
        plan=plan,
        execution=_execution_from_value(evidence["execution"]),
        local=local,
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationV3Error("preflight evidence differs")
    return evidence


def run_preflight_transaction(
    *, paths: MaterializationPaths, tasks: Sequence[Any], plan: MaterializationPlan,
    execution: ExecutionContext,
    label_operation: Callable[[Sequence[Any], Shard], LabelOperationResult],
    feature_operation: Callable[[Sequence[Any], Shard], FeatureOperationResult],
    production: bool,
    _authorization: object | None = None,
) -> tuple[dict[str, Any], bool]:
    validate_paths(paths, production=production)
    if production and _authorization is not _PRODUCTION_AUTHORIZATION:
        raise OfficialTestMaterializationV3Error("production authorization is required")
    if not production and (
        label_operation is _run_production_label_operation
        or feature_operation is _run_production_feature_operation
        or len(plan.rows) == EXPECTED_ROW_COUNT
    ):
        raise OfficialTestMaterializationV3Error(
            "synthetic preflight cannot use production data or operations"
        )
    _reject_evidence_orphan(paths.evidence["preflight"])
    candidate = paths.candidates["preflight"]
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            "orphan preflight candidate requires inspection"
        )
    if production:
        assert_execution_context_current(execution, require_clean=True)
        if label_operation is not _run_production_label_operation or feature_operation is not _run_production_feature_operation:
            raise OfficialTestMaterializationV3Error("production preflight operation differs")
    if paths.evidence["preflight"].exists() or paths.evidence["preflight"].is_symlink():
        return verify_preflight(paths=paths, plan=plan, production=production), False
    if paths.preflight_final.exists() or paths.preflight_final.is_symlink():
        recovery_marker = _begin_recovery_candidate(
            stage="preflight",
            candidate=candidate,
            plan=plan,
            execution=execution,
            unit_sha256=_preflight_shard(plan).rows_sha256,
        )
        local = _validate_preflight_local(
            paths, plan, paths.preflight_final, marker_allowed=False, numeric=True
        )
        evidence = _preflight_evidence(
            paths=paths, plan=plan, execution=execution, local=local
        )
        if production:
            assert_execution_context_current(execution, require_clean=True)
        _write_tracked_evidence(
            paths.evidence["preflight"], evidence, paths.project_root
        )
        _clear_successful_recovery_candidate(
            candidate=candidate, marker=recovery_marker
        )
        return verify_preflight(paths=paths, plan=plan, production=production), False
    shard = _preflight_shard(plan)
    marker = _begin_candidate(
        stage="preflight",
        final=paths.preflight_final,
        candidate=candidate,
        execution=execution,
        plan=plan,
        unit_sha256=shard.rows_sha256,
    )
    task_by_id = _task_map(tasks)
    selected = [task_by_id[row.task_id] for row in shard.rows]
    operation_name = "label-operation"
    try:
        label_result = warning_terminal(
            operation_name, lambda: label_operation(selected, shard)
        )
        if type(label_result) is not LabelOperationResult:
            raise OfficialTestMaterializationV3Error("preflight label result differs")
        label_report = warning_terminal(
            "label-report-validation",
            lambda: build_label_report(shard=shard, result=label_result),
        )
        _write_exclusive(candidate / "labels.v3.json", pretty_json_bytes(label_report))
        operation_name = "feature-operation"
        feature_result = warning_terminal(
            operation_name, lambda: feature_operation(selected, shard)
        )
        if type(feature_result) is not FeatureOperationResult:
            raise OfficialTestMaterializationV3Error("preflight feature result differs")
        checkpoint = warning_terminal(
            "feature-checkpoint-write",
            lambda: _write_feature_checkpoint(
                candidate / "features.v3.safetensors", feature_result, shard
            ),
        )
        checkpoint = {
            **_file_reference(
                candidate / "features.v3.safetensors",
                paths.project_root,
                semantic=checkpoint["semantic_sha256"],
                destination=paths.preflight_final / "features.v3.safetensors",
            ),
            "inventory": checkpoint["inventory"],
        }
        feature_report = warning_terminal(
            "feature-report-validation",
            lambda: build_feature_report(
                shard=shard, result=feature_result, checkpoint=checkpoint
            ),
        )
        _write_exclusive(candidate / "features.v3.json", pretty_json_bytes(feature_report))
        if production:
            assert_execution_context_current(execution, require_clean=True)
        _finish_candidate(
            candidate=candidate,
            final=paths.preflight_final,
            expected_marker=marker,
            verifier=lambda directory, marker_present: _validate_preflight_local(
                paths,
                plan,
                directory,
                marker_allowed=marker_present,
                numeric=marker_present,
            ),
        )
    except Exception as error:
        # The marker remains durable.  A bounded, raw-free diagnostic is local
        # only; the same protocol version cannot be retried automatically.
        failure_path = candidate / "failure.v3.json"
        if candidate.is_dir() and not candidate.is_symlink() and not failure_path.exists() and not failure_path.is_symlink():
            _write_exclusive(
                failure_path,
                pretty_json_bytes(
                    _failure_record(
                        error,
                        operation=operation_name,
                        transient_to_official=_failure_adapter_mapping(
                            selected, shard
                        ),
                    )
                ),
            )
        raise
    local = _validate_preflight_local(
        paths, plan, paths.preflight_final, marker_allowed=False, numeric=True
    )
    evidence = _preflight_evidence(
        paths=paths, plan=plan, execution=execution, local=local
    )
    if production:
        assert_execution_context_current(execution, require_clean=True)
    _write_tracked_evidence(paths.evidence["preflight"], evidence, paths.project_root)
    return verify_preflight(paths=paths, plan=plan, production=production), True


def materialize_stage(
    *, stage: str, paths: MaterializationPaths, tasks: Sequence[Any],
    plan: MaterializationPlan, execution: ExecutionContext,
    operation: Callable[[Sequence[Any], Shard], LabelOperationResult | FeatureOperationResult],
    production: bool,
    _authorization: object | None = None,
) -> dict[str, Any]:
    if stage not in {"labels", "features"}:
        raise OfficialTestMaterializationV3Error("materialization stage differs")
    validate_paths(paths, production=production)
    if production and _authorization is not _PRODUCTION_AUTHORIZATION:
        raise OfficialTestMaterializationV3Error("production authorization is required")
    if production:
        assert_execution_context_current(execution, require_clean=True)
    if stage == "labels":
        verify_preflight(paths=paths, plan=plan, production=production)
    else:
        verify_completion_evidence(
            stage="labels", paths=paths, plan=plan, production=production
        )
    _reject_evidence_orphan(paths.evidence[stage])
    if paths.evidence[stage].exists() or paths.evidence[stage].is_symlink():
        evidence = verify_completion_evidence(
            stage=stage, paths=paths, plan=plan, production=production
        )
        return {
            "action": "skip",
            "evidence_sha256": sha256_file(paths.evidence[stage]),
            "ran_shards": 0,
            "row_count": evidence["outcome"]["row_count"],
            "skipped_shards": len(plan.shards),
            "stage": stage,
        }
    task_by_id = _task_map(tasks)
    ran = 0
    skipped = 0
    for shard in plan.shards:
        _, performed = run_materialization_shard(
            kind=stage,
            shard=shard,
            tasks_by_id=task_by_id,
            paths=paths,
            plan=plan,
            execution=execution,
            operation=operation,
            production=production,
            _authorization=_authorization,
        )
        ran += int(performed)
        skipped += int(not performed)
    evidence = write_completion_evidence(
        stage=stage,
        paths=paths,
        plan=plan,
        execution=execution,
        production=production,
        _authorization=_authorization,
    )
    return {
        "action": "run" if ran else "skip",
        "evidence_sha256": sha256_file(paths.evidence[stage]),
        "ran_shards": ran,
        "row_count": evidence["outcome"]["row_count"],
        "skipped_shards": skipped,
        "stage": stage,
    }


def _load_feature_arrays_for_shard(
    paths: MaterializationPaths, shard: Shard
) -> dict[str, Any]:
    _verify_feature_final(paths, shard, numeric=True)
    return _read_feature_checkpoint(_feature_tensor_final(paths, shard))


def _compact_artifacts(
    *, paths: MaterializationPaths, plan: MaterializationPlan, candidate: Path,
    production: bool,
) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import save

    label_by_id: dict[int, Mapping[str, Any]] = {}
    feature_by_id: dict[int, tuple[Mapping[str, Any], Any, int]] = {}
    for shard in plan.shards:
        label = _verify_label_final(shard_final(paths, "labels", shard), shard)
        feature = _verify_feature_final(paths, shard, numeric=True)
        arrays = _load_feature_arrays_for_shard(paths, shard)
        for item in label["observations"]:
            task_id = item["task_id"]
            if task_id in label_by_id:
                raise OfficialTestMaterializationV3Error("duplicate label task ID")
            label_by_id[task_id] = item
        for index, item in enumerate(feature["observations"]):
            task_id = item["task_id"]
            if int(arrays["task_ids"][index]) != task_id or task_id in feature_by_id:
                raise OfficialTestMaterializationV3Error("feature task binding differs")
            feature_by_id[task_id] = (
                item,
                np.ascontiguousarray(arrays["hidden_states"][index], dtype=np.float32),
                int(arrays["input_token_counts"][index]),
            )
    ordered_ids = [row.task_id for row in plan.rows]
    if set(label_by_id) != set(ordered_ids) or set(feature_by_id) != set(ordered_ids):
        raise OfficialTestMaterializationV3Error("compact row inventories differ")
    labels: list[dict[str, Any]] = []
    feature_records: list[dict[str, Any]] = []
    hidden = np.empty((len(plan.rows), *FEATURE_SHAPE), dtype=np.float32)
    counts = np.empty((len(plan.rows),), dtype=np.int64)
    for index, row in enumerate(plan.rows):
        label = label_by_id[row.task_id]
        feature, feature_values, token_count = feature_by_id[row.task_id]
        labels.append(
            {
                "category": row.category,
                "derived_tool_necessary": label["derived_tool_necessary"],
                "difficulty": row.difficulty,
                "environment": row.environment,
                "source_semantic_sha256": row.source_semantic_sha256,
                "status": label["status"],
                "task_id": row.task_id,
            }
        )
        hidden[index] = feature_values
        counts[index] = token_count
        feature_records.append(
            {
                "all_finite": True,
                "any_nonzero": True,
                "category": row.category,
                "difficulty": row.difficulty,
                "environment": row.environment,
                "feature_shape": list(FEATURE_SHAPE),
                "feature_values_sha256": feature["feature_values_sha256"],
                "input_token_count": token_count,
                "source_semantic_sha256": row.source_semantic_sha256,
                "task_id": row.task_id,
            }
        )
    if not bool(np.isfinite(hidden).all()) or bool(np.any(np.all(hidden == 0.0, axis=(1, 2)))):
        raise OfficialTestMaterializationV3Error("compact feature values differ")
    label_value = with_semantic(
        {
            "records": labels,
            "scope": "phase1h-official-test-compact-labels-v3",
            "status": "complete",
            "summary": _summary_counts(labels),
        }
    )
    _write_exclusive(candidate / "labels.v3.json", pretty_json_bytes(label_value))
    arrays = {
        "hidden_states": np.ascontiguousarray(hidden, dtype=np.float32),
        "input_token_counts": np.ascontiguousarray(counts, dtype=np.int64),
        "layer_indices": np.arange(FEATURE_SHAPE[0], dtype=np.int64),
        "task_ids": np.asarray(ordered_ids, dtype=np.int64),
    }
    tensor_payload = save(arrays, metadata=None)
    _write_exclusive(candidate / "features.v3.safetensors", tensor_payload)
    inventory = _tensor_inventory(arrays)
    tensor_semantic = sha256_bytes(canonical_json_bytes(inventory))
    tensor_reference = _file_reference(
        candidate / "features.v3.safetensors",
        paths.project_root,
        semantic=tensor_semantic,
        destination=paths.readiness_final / "features.v3.safetensors",
    )
    feature_value = with_semantic(
        {
            "artifact": {**tensor_reference, "inventory": inventory},
            "records": feature_records,
            "scope": "phase1h-official-test-compact-features-v3",
            "status": "complete",
            "summary": {
                "all_finite": True,
                "all_rows_nonzero": True,
                "feature_shape": [len(plan.rows), *FEATURE_SHAPE],
                "row_count": len(plan.rows),
            },
        }
    )
    _write_exclusive(candidate / "features.v3.json", pretty_json_bytes(feature_value))
    checks = {
        "exact-source-order-2250": len(plan.rows) == EXPECTED_ROW_COUNT,
        "feature-row-all-2250-finite-nonzero": len(plan.rows) == EXPECTED_ROW_COUNT,
        "feature-shape-2250x29x2048": tuple(hidden.shape) == (EXPECTED_ROW_COUNT, *FEATURE_SHAPE),
        "label-feature-source-order-exact": True,
        "label-observation-all-2250-including-null": len(labels) == EXPECTED_ROW_COUNT,
    }
    if production and not all(checks.values()):
        raise OfficialTestMaterializationV3Error("readiness checks failed")
    readiness = with_semantic(
        {
            "artifacts": {
                "feature_report": _file_reference(
                    candidate / "features.v3.json", paths.project_root,
                    semantic=feature_value["semantic_sha256"],
                    destination=paths.readiness_final / "features.v3.json",
                ),
                "feature_tensor": tensor_reference,
                "labels": _file_reference(
                    candidate / "labels.v3.json", paths.project_root,
                    semantic=label_value["semantic_sha256"],
                    destination=paths.readiness_final / "labels.v3.json",
                ),
            },
            "checks": checks,
            "gate": {
                "materialization_ready": all(checks.values()),
                "official_metric_evaluation_performed": False,
            },
            "plan_sha256": plan.plan_sha256,
            "scope": "phase1h-official-test-materialization-readiness-v3",
            "status": "complete",
            "summary": _summary_counts(labels),
        }
    )
    _write_exclusive(candidate / "readiness.v3.json", pretty_json_bytes(readiness))
    return readiness


def _validate_readiness_local(
    paths: MaterializationPaths, plan: MaterializationPlan, directory: Path,
    *, marker_allowed: bool, numeric: bool,
) -> dict[str, Any]:
    import numpy as np

    expected = {
        "features.v3.json", "features.v3.safetensors", "labels.v3.json",
        "readiness.v3.json",
    }
    if marker_allowed:
        expected.add(ATTEMPT_NAME)
    if _directory_inventory(directory) != expected:
        raise OfficialTestMaterializationV3Error("readiness inventory differs")
    labels = _load_json(directory / "labels.v3.json", "compact labels")
    if set(labels) != {"records", "scope", "semantic_sha256", "status", "summary"} or labels["scope"] != "phase1h-official-test-compact-labels-v3" or labels["status"] != "complete":
        raise OfficialTestMaterializationV3Error("compact label schema differs")
    records = labels["records"]
    if type(records) is not list or len(records) != len(plan.rows):
        raise OfficialTestMaterializationV3Error("compact label count differs")
    status_by_label = {0: "correct", 1: "wrong_value", None: "unresolved"}
    for row, item in zip(plan.rows, records, strict=True):
        label = item.get("derived_tool_necessary") if type(item) is dict else "invalid"
        expected_item = {
            "category": row.category,
            "derived_tool_necessary": label,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "source_semantic_sha256": row.source_semantic_sha256,
            "status": status_by_label.get(label),
            "task_id": row.task_id,
        }
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise OfficialTestMaterializationV3Error("compact label type differs")
        if item != expected_item:
            raise OfficialTestMaterializationV3Error("compact label binding differs")
    if labels["summary"] != _summary_counts(records):
        raise OfficialTestMaterializationV3Error("compact label summary differs")
    feature = _load_json(directory / "features.v3.json", "compact features")
    if set(feature) != {"artifact", "records", "scope", "semantic_sha256", "status", "summary"} or feature["scope"] != "phase1h-official-test-compact-features-v3" or feature["status"] != "complete":
        raise OfficialTestMaterializationV3Error("compact feature schema differs")
    arrays = _read_feature_checkpoint(directory / "features.v3.safetensors")
    if tuple(arrays["hidden_states"].shape) != (len(plan.rows), *FEATURE_SHAPE) or arrays["hidden_states"].dtype != np.float32 or tuple(arrays["task_ids"].shape) != (len(plan.rows),) or arrays["task_ids"].dtype != np.int64 or tuple(arrays["input_token_counts"].shape) != (len(plan.rows),) or arrays["input_token_counts"].dtype != np.int64 or not np.array_equal(arrays["layer_indices"], np.arange(FEATURE_SHAPE[0], dtype=np.int64)) or not np.array_equal(arrays["task_ids"], np.asarray([row.task_id for row in plan.rows], dtype=np.int64)):
        raise OfficialTestMaterializationV3Error("compact tensor schema differs")
    if numeric and (not bool(np.isfinite(arrays["hidden_states"]).all()) or bool(np.any(np.all(arrays["hidden_states"] == 0.0, axis=(1, 2))))):
        raise OfficialTestMaterializationV3Error("compact tensor values differ")
    feature_records = feature["records"]
    if type(feature_records) is not list or len(feature_records) != len(plan.rows):
        raise OfficialTestMaterializationV3Error("compact feature record count differs")
    for index, (row, item) in enumerate(zip(plan.rows, feature_records, strict=True)):
        expected_item = {
            "all_finite": True,
            "any_nonzero": True,
            "category": row.category,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "feature_shape": list(FEATURE_SHAPE),
            "feature_values_sha256": sha256_bytes(arrays["hidden_states"][index].tobytes(order="C")),
            "input_token_count": int(arrays["input_token_counts"][index]),
            "source_semantic_sha256": row.source_semantic_sha256,
            "task_id": row.task_id,
        }
        if item != expected_item:
            raise OfficialTestMaterializationV3Error("compact feature row differs")
    inventory = _tensor_inventory(arrays)
    expected_tensor = _file_reference(
        directory / "features.v3.safetensors",
        paths.project_root,
        semantic=sha256_bytes(canonical_json_bytes(inventory)),
        destination=paths.readiness_final / "features.v3.safetensors",
    )
    if feature["artifact"] != {**expected_tensor, "inventory": inventory} or feature["summary"] != {
        "all_finite": True,
        "all_rows_nonzero": True,
        "feature_shape": [len(plan.rows), *FEATURE_SHAPE],
        "row_count": len(plan.rows),
    }:
        raise OfficialTestMaterializationV3Error("compact feature binding differs")
    readiness = _load_json(directory / "readiness.v3.json", "readiness report")
    if set(readiness) != {"artifacts", "checks", "gate", "plan_sha256", "scope", "semantic_sha256", "status", "summary"} or readiness["scope"] != "phase1h-official-test-materialization-readiness-v3" or readiness["status"] != "complete" or readiness["plan_sha256"] != plan.plan_sha256:
        raise OfficialTestMaterializationV3Error("readiness schema differs")
    expected_checks = {
        "exact-source-order-2250": len(plan.rows) == EXPECTED_ROW_COUNT,
        "feature-row-all-2250-finite-nonzero": len(plan.rows) == EXPECTED_ROW_COUNT,
        "feature-shape-2250x29x2048": len(plan.rows) == EXPECTED_ROW_COUNT,
        "label-feature-source-order-exact": True,
        "label-observation-all-2250-including-null": len(plan.rows) == EXPECTED_ROW_COUNT,
    }
    expected_artifacts = {
        "feature_report": _file_reference(
            directory / "features.v3.json", paths.project_root,
            semantic=feature["semantic_sha256"],
            destination=paths.readiness_final / "features.v3.json",
        ),
        "feature_tensor": expected_tensor,
        "labels": _file_reference(
            directory / "labels.v3.json", paths.project_root,
            semantic=labels["semantic_sha256"],
            destination=paths.readiness_final / "labels.v3.json",
        ),
    }
    if readiness["semantic_sha256"] != semantic_sha256(readiness) or readiness["checks"] != expected_checks or readiness["artifacts"] != expected_artifacts or readiness["gate"] != {"materialization_ready": all(expected_checks.values()), "official_metric_evaluation_performed": False} or readiness["summary"] != _summary_counts(records):
        raise OfficialTestMaterializationV3Error("readiness binding differs")
    return readiness


def _upstream_references(paths: MaterializationPaths) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for stage in ("labels", "features"):
        value = _load_json(paths.evidence[stage], f"{stage} evidence")
        result[f"{stage[:-1]}_completion"] = _file_reference(
            paths.evidence[stage],
            paths.project_root,
            semantic=value["semantic_sha256"],
        )
    return result


def _readiness_evidence(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    execution: ExecutionContext, readiness: Mapping[str, Any],
) -> dict[str, Any]:
    return _stage_evidence(
        stage="readiness",
        execution=execution,
        plan=plan,
        inventory=[
            {
                "report": _file_reference(
                    paths.readiness_final / "readiness.v3.json",
                    paths.project_root,
                    semantic=readiness["semantic_sha256"],
                )
            }
        ],
        outcome={
            "checks": dict(readiness["checks"]),
            "gate": dict(readiness["gate"]),
            "row_count": len(plan.rows),
            "summary": dict(readiness["summary"]),
        },
        upstream=_upstream_references(paths),
    )


def _begin_recovery_candidate(
    *, stage: str, candidate: Path, plan: MaterializationPlan,
    execution: ExecutionContext, unit_sha256: str,
) -> dict[str, Any]:
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            f"orphan {stage} recovery candidate requires inspection"
        )
    candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(candidate)
    _fsync_directory(candidate.parent)
    marker = _marker_value(
        stage=stage,
        execution=execution,
        plan=plan,
        unit_sha256=unit_sha256,
    )
    _write_exclusive(candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    return marker


def _clear_successful_recovery_candidate(
    *, candidate: Path, marker: Mapping[str, Any]
) -> None:
    if _directory_inventory(candidate) != {ATTEMPT_NAME}:
        raise OfficialTestMaterializationV3Error("recovery candidate inventory differs")
    _validate_marker(
        _load_json(candidate / ATTEMPT_NAME, "recovery marker"), expected=marker
    )
    (candidate / ATTEMPT_NAME).unlink()
    _fsync_directory(candidate)
    os.rmdir(candidate)
    _fsync_directory(candidate.parent)


def verify_readiness(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    production: bool,
) -> dict[str, Any]:
    validate_paths(paths, production=production)
    _reject_evidence_orphan(paths.evidence["readiness"])
    if paths.candidates["readiness"].exists() or paths.candidates["readiness"].is_symlink():
        raise OfficialTestMaterializationV3Error(
            "orphan readiness candidate requires inspection"
        )
    readiness = warning_terminal(
        "readiness-verification",
        lambda: _validate_readiness_local(
            paths,
            plan,
            paths.readiness_final,
            marker_allowed=False,
            numeric=True,
        ),
    )
    evidence = _load_json(paths.evidence["readiness"], "readiness evidence")
    _validate_stage_evidence(
        evidence, stage="readiness", plan=plan, production=production
    )
    expected = _readiness_evidence(
        paths=paths,
        plan=plan,
        execution=_execution_from_value(evidence["execution"]),
        readiness=readiness,
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationV3Error("readiness evidence differs")
    return evidence


def run_readiness_transaction(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    execution: ExecutionContext, production: bool,
    _authorization: object | None = None,
) -> tuple[dict[str, Any], bool]:
    validate_paths(paths, production=production)
    if production and _authorization is not _PRODUCTION_AUTHORIZATION:
        raise OfficialTestMaterializationV3Error("production authorization is required")
    _reject_evidence_orphan(paths.evidence["readiness"])
    if production:
        assert_execution_context_current(execution, require_clean=True)
        _assert_stage_prerequisite(
            stage="readiness", paths=paths, context=execution
        )
    verify_completion_evidence(
        stage="labels", paths=paths, plan=plan, production=production
    )
    verify_completion_evidence(
        stage="features", paths=paths, plan=plan, production=production
    )
    candidate = paths.candidates["readiness"]
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationV3Error(
            "orphan readiness candidate requires inspection"
        )
    if paths.evidence["readiness"].exists() or paths.evidence["readiness"].is_symlink():
        return verify_readiness(paths=paths, plan=plan, production=production), False
    if paths.readiness_final.exists() or paths.readiness_final.is_symlink():
        marker = _begin_recovery_candidate(
            stage="readiness",
            candidate=candidate,
            plan=plan,
            execution=execution,
            unit_sha256=plan.plan_sha256,
        )
        readiness = warning_terminal(
            "readiness-recovery-verification",
            lambda: _validate_readiness_local(
                paths,
                plan,
                paths.readiness_final,
                marker_allowed=False,
                numeric=True,
            ),
        )
        evidence = _readiness_evidence(
            paths=paths,
            plan=plan,
            execution=execution,
            readiness=readiness,
        )
        _write_tracked_evidence(
            paths.evidence["readiness"], evidence, paths.project_root
        )
        _clear_successful_recovery_candidate(candidate=candidate, marker=marker)
        return verify_readiness(paths=paths, plan=plan, production=production), False
    marker = _begin_candidate(
        stage="readiness",
        final=paths.readiness_final,
        candidate=candidate,
        execution=execution,
        plan=plan,
        unit_sha256=plan.plan_sha256,
    )
    readiness = warning_terminal(
        "readiness-compaction",
        lambda: _compact_artifacts(
            paths=paths,
            plan=plan,
            candidate=candidate,
            production=production,
        ),
    )
    if production:
        assert_execution_context_current(execution, require_clean=True)
    _finish_candidate(
        candidate=candidate,
        final=paths.readiness_final,
        expected_marker=marker,
        verifier=lambda directory, marker_present: warning_terminal(
            "readiness-candidate-verification",
            lambda: _validate_readiness_local(
                paths,
                plan,
                directory,
                marker_allowed=marker_present,
                numeric=True,
            ),
        ),
    )
    evidence = _readiness_evidence(
        paths=paths,
        plan=plan,
        execution=execution,
        readiness=readiness,
    )
    if production:
        assert_execution_context_current(execution, require_clean=True)
    _write_tracked_evidence(
        paths.evidence["readiness"], evidence, paths.project_root
    )
    return verify_readiness(paths=paths, plan=plan, production=production), True


def run_production_preflight_campaign(
    *, paths: MaterializationPaths, execution: ExecutionContext,
) -> tuple[dict[str, Any], bool]:
    if paths != MaterializationPaths.production(PROJECT_ROOT):
        raise OfficialTestMaterializationV3Error("production paths differ")
    tasks, plan = load_source_and_plan(paths)
    return run_preflight_transaction(
        paths=paths,
        tasks=tasks,
        plan=plan,
        execution=execution,
        label_operation=_run_production_label_operation,
        feature_operation=_run_production_feature_operation,
        production=True,
        _authorization=_PRODUCTION_AUTHORIZATION,
    )


def run_production_materialization_stage(
    *, stage: str, paths: MaterializationPaths, execution: ExecutionContext,
) -> dict[str, Any]:
    if paths != MaterializationPaths.production(PROJECT_ROOT):
        raise OfficialTestMaterializationV3Error("production paths differ")
    tasks, plan = load_source_and_plan(paths)
    operation = (
        _run_production_label_operation
        if stage == "labels"
        else _run_production_feature_operation
    )
    return materialize_stage(
        stage=stage,
        paths=paths,
        tasks=tasks,
        plan=plan,
        execution=execution,
        operation=operation,
        production=True,
        _authorization=_PRODUCTION_AUTHORIZATION,
    )


def run_production_readiness_campaign(
    *, paths: MaterializationPaths, execution: ExecutionContext,
) -> tuple[dict[str, Any], bool]:
    if paths != MaterializationPaths.production(PROJECT_ROOT):
        raise OfficialTestMaterializationV3Error("production paths differ")
    _, plan = load_source_and_plan(paths)
    return run_readiness_transaction(
        paths=paths,
        plan=plan,
        execution=execution,
        production=True,
        _authorization=_PRODUCTION_AUTHORIZATION,
    )


def inspect_state(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    production: bool,
) -> dict[str, Any]:
    validate_paths(paths, production=production)
    candidates = {
        stage: path.exists() or path.is_symlink()
        for stage, path in paths.candidates.items()
    }
    evidence = {
        stage: path.exists() or path.is_symlink()
        for stage, path in paths.evidence.items()
    }
    return {
        "candidates": candidates,
        "evidence": evidence,
        "feature_shards_complete": sum(
            shard_final(paths, "features", shard).is_file()
            and _feature_tensor_final(paths, shard).is_file()
            for shard in plan.shards
        ),
        "label_shards_complete": sum(
            shard_final(paths, "labels", shard).is_file()
            for shard in plan.shards
        ),
        "preflight_final": paths.preflight_final.is_dir(),
        "readiness_final": paths.readiness_final.is_dir(),
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
    }


def verify_all(
    *, paths: MaterializationPaths, plan: MaterializationPlan,
    production: bool,
) -> dict[str, Any]:
    preflight = verify_preflight(paths=paths, plan=plan, production=production)
    labels = verify_completion_evidence(
        stage="labels", paths=paths, plan=plan, production=production
    )
    features = verify_completion_evidence(
        stage="features", paths=paths, plan=plan, production=production
    )
    readiness = verify_readiness(
        paths=paths, plan=plan, production=production
    )
    return {
        "feature_evidence_sha256": features["semantic_sha256"],
        "label_evidence_sha256": labels["semantic_sha256"],
        "preflight_evidence_sha256": preflight["semantic_sha256"],
        "readiness_evidence_sha256": readiness["semantic_sha256"],
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
        "status": "complete",
    }
