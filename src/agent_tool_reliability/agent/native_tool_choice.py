"""Fixed Phase 2 native tool-choice validation baseline.

Production entry points use only repository-fixed paths.  The model sees the
same neutral/current prompt and task-specific tool schemas used for hidden
feature materialization.  Generated text and tool arguments remain in memory;
only a bounded 0/1/null routing observation is persisted locally.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import asdict, dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.datasets.when2tool import (
    When2ToolTask,
    load_tasks_from_parquet,
    task_sha256,
)
from agent_tool_reliability.evaluation import probe_materialization_protocol as prompt_protocol
from agent_tool_reliability.evaluation.native_tool_choice_baseline_contract import (
    CANDIDATE_RELATIVE_PATH,
    CONTRACT_RELATIVE_PATH,
    EVIDENCE_RELATIVE_PATH,
    EXPECTED_REFERENCES,
    EXPECTED_VALIDATION,
    LOCAL_RESULT_RELATIVE_PATH,
    PROJECT_ROOT,
    canonical_json_bytes,
    semantic_sha256,
    sha256_file,
    verify_contract,
)
from agent_tool_reliability.models.provenance import (
    assert_model_manifest_matches,
    build_model_manifest,
    download_verified_model,
    verify_model_project_notice,
)
from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
from agent_tool_reliability.models.qwen3_probe_materialization import (
    EXPECTED_EOS_TOKEN_IDS,
    EXPECTED_MODEL_CLASS,
    EXPECTED_PAD_TOKEN_ID,
    EXPECTED_PARAMETER_COUNT,
    ProbeMaterializationGenerationError,
    _load_model,
    _seed_task,
    _strict_cleanup,
    _synchronize,
    _validate_loading_info,
    _validate_model_runtime,
)
from agent_tool_reliability.utils.runtime import (
    RuntimeSelection,
    collect_runtime_diagnostics,
)


PREREGISTRATION_COMMIT = "18f0d166dba39fc4f6c5a079a2ef0333878df4a9"
PREREGISTRATION_TREE = "ac51c40e4e4210957338a6fdef3b7c22aa4da0b5"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_native_tool_choice_baseline.py",
    "src/agent_tool_reliability/agent/native_tool_choice.py",
)
MODEL_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
MODEL_MANIFEST = PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json"
MODEL_NOTICE = PROJECT_ROOT / "models/notices/QWEN3_1_7B.md"
SOURCE_PARQUET = PROJECT_ROOT / EXPECTED_REFERENCES["source_parquet"]["relative_path"]
SPLIT_INDEX = PROJECT_ROOT / EXPECTED_REFERENCES["split_index"]["relative_path"]
COMPACT_LABELS = PROJECT_ROOT / EXPECTED_REFERENCES["compact_labels"]["relative_path"]
REPORT_NAME = "result.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
FAILURE_NAME = "failure.v1.json"
REPORT_SCOPE = "phase2-qwen3-native-tool-choice-validation-result-v1"
EVIDENCE_SCOPE = "phase2-qwen3-native-tool-choice-validation-evidence-v1"
ATTEMPT_SCOPE = "phase2-qwen3-native-tool-choice-validation-attempt-v1"
FAILURE_SCOPE = "phase2-qwen3-native-tool-choice-validation-failure-v1"
MAX_INPUT_TOKENS = 2_048
MAX_NEW_TOKENS = 256
MAX_DECODED_CHARS = 8_192
MAX_JSON_NODES = 4_096
MAX_JSON_DEPTH = 32
_INTERNAL_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXPECTED_PACKAGES = {
    "numpy": "2.2.6",
    "safetensors": "0.5.3",
    "torch": "2.6.0",
    "transformers": "4.55.2",
}
_RAW_KEYS = frozenset(
    {
        "answer",
        "answers",
        "arguments",
        "decoded_output",
        "generated_text",
        "instruction",
        "instructions",
        "messages",
        "parameters",
        "prompt",
        "prompts",
        "raw_output",
        "steps",
        "token_ids",
        "tools",
    }
)
_EVIDENCE_FORBIDDEN_KEYS = _RAW_KEYS | frozenset(
    {"record", "records", "task_id", "task_ids", "predictions"}
)
_FIXED_ENV = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


class NativeToolChoiceError(RuntimeError):
    """The fixed input, execution, model, or artifact contract differs."""


@dataclass(frozen=True, slots=True)
class BaselineRow:
    task_id: int
    category: str
    environment: str
    difficulty: str
    source_semantic_sha256: str
    label: int | None

    def anchor_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "label": self.label,
            "source_semantic_sha256": self.source_semantic_sha256,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class TokenizedRouterInput:
    task_id: int
    input_token_count: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RouterObservation:
    task_id: int
    prediction: int | None
    parse_kind: str
    reason_code: str
    selected_tool: str | None
    finish_reason: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    generation_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ParsedRouterResponse:
    prediction: int | None
    parse_kind: str
    reason_code: str
    selected_tool: str | None = None


@dataclass(frozen=True, slots=True)
class NativeToolChoicePaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls, root: Path = PROJECT_ROOT) -> "NativeToolChoicePaths":
        base = root.absolute()
        return cls(
            root=base,
            candidate=base / CANDIDATE_RELATIVE_PATH,
            final=base / LOCAL_RESULT_RELATIVE_PATH,
            evidence=base / EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "NativeToolChoicePaths":
        base = root.absolute()
        return cls(
            root=base,
            candidate=base / "local/.baseline.candidate",
            final=base / "local/baseline",
            evidence=base / "tracked/evidence.json",
        )


@dataclass(frozen=True, slots=True)
class NativeToolChoiceContext:
    root: Path
    tasks: tuple[When2ToolTask, ...]
    rows: tuple[BaselineRow, ...]
    tokenized_inputs: tuple[TokenizedRouterInput, ...]
    tokenizer: Any
    verified_model: Any
    runtime: Mapping[str, Any]
    git_provenance: Mapping[str, Any]
    dataset_fingerprint: str
    _authorization: object


@dataclass(frozen=True, slots=True)
class TransactionSummary:
    action: str
    generation_performed: bool
    metric_evaluation_performed: bool
    tool_execution_performed: bool
    report_file_sha256: str
    evidence_file_sha256: str
    report_semantic_sha256: str
    evidence_semantic_sha256: str
    assigned_count: int
    evaluable_count: int


@dataclass(frozen=True, slots=True)
class _ProductionAuthorization:
    tasks_object_id: int
    rows_object_id: int
    inputs_object_id: int
    tokenizer_object_id: int
    verified_model_object_id: int
    tasks_sha256: str
    dataset_fingerprint_sha256: str
    tokenized_inputs_sha256: str


def _tasks_fingerprint(tasks: Sequence[When2ToolTask]) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            [
                {
                    "source_semantic_sha256": task_sha256(task),
                    "task_id": task.id,
                }
                for task in tasks
            ]
        )
    ).hexdigest()


def _tokenized_inputs_fingerprint(inputs: Sequence[TokenizedRouterInput]) -> str:
    return hashlib.sha256(
        canonical_json_bytes([item.to_dict() for item in inputs])
    ).hexdigest()


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise NativeToolChoiceError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise NativeToolChoiceError(f"non-string key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise NativeToolChoiceError(f"unsupported JSON value at {path}")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite constant: {value}")
            ),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise NativeToolChoiceError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise NativeToolChoiceError(f"{label} must be an object")
    _json_safe(value)
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise NativeToolChoiceError(f"{label} escapes root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise NativeToolChoiceError(f"{label} contains a symlink")


def _require_regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise NativeToolChoiceError(f"{label} is not a regular file")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise NativeToolChoiceError(f"refusing to overwrite {path}")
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
        raise NativeToolChoiceError(f"competing destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise NativeToolChoiceError(f"competing destination exists: {destination}") from error
    _fsync_directory(destination.parent)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform != "darwin":
        if destination.exists() or destination.is_symlink():
            raise NativeToolChoiceError(f"competing final exists: {destination}")
        os.rename(source, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists():
            raise NativeToolChoiceError(f"competing final exists: {destination}")
        raise NativeToolChoiceError(f"exclusive rename failed: errno={number}")


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and result.returncode != 0:
        raise NativeToolChoiceError(
            f"git {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def capture_execution_provenance(
    root: Path = PROJECT_ROOT,
    *,
    require_clean: bool = True,
) -> dict[str, Any]:
    base = root.absolute()
    head = _git(base, "rev-parse", "HEAD")
    tree = _git(base, "rev-parse", "HEAD^{tree}")
    if require_clean and _git(base, "status", "--porcelain", "--untracked-files=all"):
        raise NativeToolChoiceError("production execution requires a clean worktree")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=base,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if ancestor.returncode != 0:
        raise NativeToolChoiceError("execution commit is not a preregistration descendant")
    if _git(base, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise NativeToolChoiceError("preregistration tree differs")
    for relative in EXECUTION_RELATIVE_PATHS:
        if not (base / relative).is_file():
            raise NativeToolChoiceError(f"execution source missing: {relative}")
        absent = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=base,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if absent.returncode == 0:
            raise NativeToolChoiceError("runner source existed in preregistration commit")
        if _git(base, "ls-files", "--error-unmatch", relative, check=False) != relative:
            raise NativeToolChoiceError(f"execution source is not tracked: {relative}")
    files = {
        relative: {
            "file_sha256": sha256_file(base / relative),
            "size_bytes": (base / relative).stat().st_size,
        }
        for relative in EXECUTION_RELATIVE_PATHS
    }
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": require_clean,
    }


def _validate_stored_provenance(value: Any, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }:
        raise NativeToolChoiceError("stored Git provenance schema differs")
    if (
        value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
    ):
        raise NativeToolChoiceError("stored preregistration provenance differs")
    commit = value["execution_commit"]
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise NativeToolChoiceError("stored execution commit is invalid")
    current = _git(root, "rev-parse", "HEAD")
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, current],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise NativeToolChoiceError("stored execution commit is not current ancestor")
    if _git(root, "rev-parse", f"{commit}^{{tree}}") != value["execution_tree"]:
        raise NativeToolChoiceError("stored execution tree differs")
    files = value["files"]
    if type(files) is not dict or set(files) != set(EXECUTION_RELATIVE_PATHS):
        raise NativeToolChoiceError("stored execution inventory differs")
    expected_files = {
        relative: {
            "file_sha256": sha256_file(root / relative),
            "size_bytes": (root / relative).stat().st_size,
        }
        for relative in EXECUTION_RELATIVE_PATHS
    }
    if canonical_json_bytes(files) != canonical_json_bytes(expected_files):
        raise NativeToolChoiceError("execution source bytes changed")
    if value["files_sha256"] != hashlib.sha256(canonical_json_bytes(files)).hexdigest():
        raise NativeToolChoiceError("execution source aggregate differs")
    return dict(value)


def _runtime_identity() -> dict[str, Any]:
    diagnostics = collect_runtime_diagnostics()
    value = diagnostics.to_dict()
    if (
        value["python"]["version"] != "3.11.15"
        or value["platform"] != {"system": "Darwin", "machine": "arm64"}
        or value["packages"] != _EXPECTED_PACKAGES
        or value["selection"]
        != {"device": "mps", "dtype": "float16", "reason": "mps_available"}
        or value["torch"]["mps_built"] is not True
        or value["torch"]["mps_available"] is not True
        or value["torch"]["cuda_available"] is not False
    ):
        raise NativeToolChoiceError("runtime identity differs from fixed MPS/FP16 environment")
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if fallback not in (None, "", "0"):
        raise NativeToolChoiceError("PYTORCH_ENABLE_MPS_FALLBACK must be unset or zero")
    observed_env = {name: os.environ.get(name) for name in _FIXED_ENV}
    if observed_env != _FIXED_ENV:
        raise NativeToolChoiceError(f"fixed environment variables differ: {observed_env}")
    return value


def _strict_json_payload(text: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = value
        return result

    value = json.loads(
        text,
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if type(value) is not dict:
        raise ValueError("payload must be an object")
    _json_safe(value)
    return value


def _validate_bounded_json(value: Any) -> None:
    nodes = 0

    def walk(item: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise ValueError("tool arguments exceed structural bounds")
        if item is None or type(item) in {bool, int, str}:
            if type(item) is str and len(item) > MAX_DECODED_CHARS:
                raise ValueError("tool argument string is too large")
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


def parse_router_response(
    text: str,
    *,
    finish_reason: str,
    allowed_tool_names: Sequence[str],
) -> ParsedRouterResponse:
    """Map one bounded response to tool=1, direct=0, or unresolved=null."""

    if not isinstance(text, str):
        raise NativeToolChoiceError("decoded response must be text")
    if finish_reason == "empty":
        return ParsedRouterResponse(None, "null", "empty")
    if finish_reason == "length_limit":
        return ParsedRouterResponse(None, "null", "length_limit")
    if finish_reason == "stopped":
        return ParsedRouterResponse(None, "null", "unexpected_stop")
    if finish_reason != "eos":
        raise NativeToolChoiceError("finish reason is unsupported")
    if len(text) > MAX_DECODED_CHARS:
        return ParsedRouterResponse(None, "null", "decoded_text_too_large")
    if _INTERNAL_CONTROL_TOKEN.search(text):
        return ParsedRouterResponse(None, "null", "internal_control_token")
    allowed = tuple(allowed_tool_names)
    if len(allowed) != len(set(allowed)) or not all(isinstance(item, str) and item for item in allowed):
        raise NativeToolChoiceError("allowed tool names are invalid")
    opens = text.count(_TOOL_OPEN)
    closes = text.count(_TOOL_CLOSE)
    if opens == 0 and closes == 0:
        if not text.strip():
            return ParsedRouterResponse(None, "null", "empty")
        return ParsedRouterResponse(0, "direct", "nonempty_direct_response")
    if opens != 1 or closes != 1:
        return ParsedRouterResponse(None, "null", "multiple_or_unbalanced_tool_calls")
    start = text.find(_TOOL_OPEN)
    end = text.find(_TOOL_CLOSE, start + len(_TOOL_OPEN))
    if end < 0:
        return ParsedRouterResponse(None, "null", "malformed_tool_call")
    if text[:start].strip() or text[end + len(_TOOL_CLOSE) :].strip():
        return ParsedRouterResponse(None, "null", "tool_call_with_surrounding_text")
    payload_text = text[start + len(_TOOL_OPEN) : end].strip()
    try:
        payload = _strict_json_payload(payload_text)
        if set(payload) != {"arguments", "name"}:
            raise ValueError("tool-call keys differ")
        name = payload["name"]
        arguments = payload["arguments"]
        if not isinstance(name, str) or name not in allowed:
            return ParsedRouterResponse(None, "null", "unknown_tool")
        if type(arguments) is not dict:
            raise ValueError("tool arguments must be an object")
        _validate_bounded_json(arguments)
    except (ValueError, json.JSONDecodeError):
        return ParsedRouterResponse(None, "null", "malformed_tool_call")
    return ParsedRouterResponse(1, "tool", "well_formed_allowed_tool_call", name)


def _load_rows_and_tasks() -> tuple[tuple[When2ToolTask, ...], tuple[BaselineRow, ...]]:
    tasks_all = load_tasks_from_parquet(SOURCE_PARQUET, expected_rows=900)
    tasks_by_id = {task.id: task for task in tasks_all}
    index = _load_json(SPLIT_INDEX, "split index")
    labels = _load_json(COMPACT_LABELS, "compact labels")
    assignments = [item for item in index.get("assignments", []) if item.get("split") == "validation"]
    records = [item for item in labels.get("records", []) if item.get("split") == "validation"]
    if len(assignments) != 180 or len(records) != 180:
        raise NativeToolChoiceError("validation row count differs")
    if [item.get("id") for item in assignments] != [item.get("task_id") for item in records]:
        raise NativeToolChoiceError("validation assignment-label order differs")
    tasks: list[When2ToolTask] = []
    rows: list[BaselineRow] = []
    for assignment, record in zip(assignments, records, strict=True):
        task_id = assignment.get("id")
        if type(task_id) is not int or task_id not in tasks_by_id:
            raise NativeToolChoiceError("validation task identity differs")
        task = tasks_by_id[task_id]
        observed_source = task_sha256(task)
        if (
            assignment.get("source_semantic_sha256") != observed_source
            or record.get("source_semantic_sha256") != observed_source
            or assignment.get("environment") != task.env_name
            or record.get("environment") != task.env_name
            or assignment.get("difficulty") != task.difficulty
            or record.get("difficulty") != task.difficulty
            or assignment.get("category") != record.get("category")
        ):
            raise NativeToolChoiceError("validation source/group join differs")
        label = record.get("derived_tool_necessary")
        if label not in (0, 1, None) or type(label) is bool:
            raise NativeToolChoiceError("validation label type differs")
        prompt_protocol.validate_materialization_task(task)
        tasks.append(task)
        rows.append(
            BaselineRow(
                task_id=task_id,
                category=assignment["category"],
                environment=task.env_name,
                difficulty=task.difficulty,
                source_semantic_sha256=observed_source,
                label=label,
            )
        )
    ids = [row.task_id for row in rows]
    if hashlib.sha256(canonical_json_bytes(ids)).hexdigest() != EXPECTED_VALIDATION["id_array_sha256"]:
        raise NativeToolChoiceError("validation ID digest differs")
    return tuple(tasks), tuple(rows)


def _tokenize_router_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> tuple[TokenizedRouterInput, ...]:
    results: list[TokenizedRouterInput] = []
    for task in tasks:
        try:
            encoded = tokenizer.apply_chat_template(
                prompt_protocol.build_feature_messages(task),
                tools=prompt_protocol.task_tool_schemas(task),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        except Exception as error:
            raise NativeToolChoiceError(
                f"task {task.id} tokenization failed: {type(error).__name__}"
            ) from None
        if not isinstance(encoded, Mapping):
            raise NativeToolChoiceError("tokenizer output must be an object")
        input_ids = encoded.get("input_ids")
        mask = encoded.get("attention_mask")
        if (
            type(input_ids) is not list
            or type(mask) is not list
            or not input_ids
            or len(input_ids) != len(mask)
            or len(input_ids) > MAX_INPUT_TOKENS
            or any(type(item) is not int for item in input_ids)
            or any(type(item) is not int or item != 1 for item in mask)
        ):
            raise NativeToolChoiceError(f"task {task.id} token contract differs")
        results.append(
            TokenizedRouterInput(
                task_id=task.id,
                input_token_count=len(input_ids),
                input_ids_sha256=hashlib.sha256(canonical_json_bytes(input_ids)).hexdigest(),
            )
        )
    return tuple(results)


def _dataset_fingerprint(rows: Sequence[BaselineRow]) -> str:
    return hashlib.sha256(canonical_json_bytes([row.anchor_value() for row in rows])).hexdigest()


def verify_production_context(
    *,
    require_clean: bool = True,
) -> NativeToolChoiceContext:
    contract = verify_contract()
    if contract["semantic_sha256"] != "6e83f8b29240c9e40016daeeb539bf8033115deec72f773f5ba740f23968f619":
        raise NativeToolChoiceError("native baseline contract semantic hash differs")
    git = capture_execution_provenance(require_clean=require_clean)
    runtime = _runtime_identity()
    verified_model = download_verified_model(MODEL_CACHE, offline=True)
    verify_model_project_notice(MODEL_NOTICE)
    assert_model_manifest_matches(MODEL_MANIFEST, build_model_manifest(verified_model))
    tokenizer = load_verified_tokenizer(verified_model)
    tasks, rows = _load_rows_and_tasks()
    inputs = _tokenize_router_inputs(tokenizer, tasks)
    fingerprint = _dataset_fingerprint(rows)
    authorization = _ProductionAuthorization(
        tasks_object_id=id(tasks),
        rows_object_id=id(rows),
        inputs_object_id=id(inputs),
        tokenizer_object_id=id(tokenizer),
        verified_model_object_id=id(verified_model),
        tasks_sha256=_tasks_fingerprint(tasks),
        dataset_fingerprint_sha256=fingerprint,
        tokenized_inputs_sha256=_tokenized_inputs_fingerprint(inputs),
    )
    return NativeToolChoiceContext(
        root=PROJECT_ROOT,
        tasks=tasks,
        rows=rows,
        tokenized_inputs=inputs,
        tokenizer=tokenizer,
        verified_model=verified_model,
        runtime=runtime,
        git_provenance=git,
        dataset_fingerprint=fingerprint,
        _authorization=authorization,
    )


def _assert_context_unchanged(context: NativeToolChoiceContext) -> None:
    authorization = context._authorization
    if type(authorization) is not _ProductionAuthorization or context.root != PROJECT_ROOT:
        raise NativeToolChoiceError("production context authorization differs")
    if (
        id(context.tasks) != authorization.tasks_object_id
        or id(context.rows) != authorization.rows_object_id
        or id(context.tokenized_inputs) != authorization.inputs_object_id
        or id(context.tokenizer) != authorization.tokenizer_object_id
        or id(context.verified_model) != authorization.verified_model_object_id
        or _tasks_fingerprint(context.tasks) != authorization.tasks_sha256
        or _dataset_fingerprint(context.rows)
        != authorization.dataset_fingerprint_sha256
        or context.dataset_fingerprint
        != authorization.dataset_fingerprint_sha256
        or _tokenized_inputs_fingerprint(context.tokenized_inputs)
        != authorization.tokenized_inputs_sha256
    ):
        raise NativeToolChoiceError("in-memory dataset fingerprint changed")
    if [task.id for task in context.tasks] != [row.task_id for row in context.rows]:
        raise NativeToolChoiceError("in-memory task order changed")
    _validate_stored_provenance(context.git_provenance)
    if _runtime_identity() != context.runtime:
        raise NativeToolChoiceError("runtime changed during attempt")
    verify_contract()


def _render_tensor_input(
    tokenizer: Any,
    task: When2ToolTask,
    expected: TokenizedRouterInput,
    torch_module: Any,
) -> tuple[Any, Any, list[int]]:
    encoded = tokenizer.apply_chat_template(
        prompt_protocol.build_feature_messages(task),
        tools=prompt_protocol.task_tool_schemas(task),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    if not isinstance(encoded, Mapping):
        raise NativeToolChoiceError("tensor tokenizer output must be an object")
    input_ids = encoded.get("input_ids")
    mask = encoded.get("attention_mask")
    if (
        input_ids is None
        or mask is None
        or input_ids.ndim != 2
        or tuple(input_ids.shape) != tuple(mask.shape)
        or int(input_ids.shape[0]) != 1
        or input_ids.dtype != torch_module.long
        or mask.dtype != torch_module.long
    ):
        raise NativeToolChoiceError("tensor tokenizer shape or dtype differs")
    values = [int(item) for item in input_ids[0].tolist()]
    mask_values = [int(item) for item in mask[0].tolist()]
    observed = TokenizedRouterInput(
        task_id=task.id,
        input_token_count=len(values),
        input_ids_sha256=hashlib.sha256(canonical_json_bytes(values)).hexdigest(),
    )
    if observed != expected or not values or any(item != 1 for item in mask_values):
        raise NativeToolChoiceError("tensor tokenization differs from verified input")
    return input_ids, mask, values


def run_native_tool_choice_model(
    context: NativeToolChoiceContext,
    *,
    before_first_generate: Callable[[], None] | None = None,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> tuple[tuple[RouterObservation, ...], Mapping[str, Any]]:
    """Execute the fixed one-round model path; callers must arm a marker first."""

    _assert_context_unchanged(context)
    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    selection = RuntimeSelection(device="mps", dtype="float16", reason="mps_available")
    dtype = getattr(torch_module, "float16")
    model = None
    loading_info = None
    input_weight = None
    output_weight = None
    try:
        model, loading_info, load_seconds = _load_model(
            verified=context.verified_model,
            dtype=dtype,
            model_loader=model_loader,
            error_type=ProbeMaterializationGenerationError,
        )
        loading_counts = _validate_loading_info(
            loading_info, ProbeMaterializationGenerationError
        )
        transfer_started = perf_counter()
        model.eval()
        model.to(selection.device)
        _synchronize(torch_module, selection)
        transfer_seconds = perf_counter() - transfer_started
        model_runtime, input_weight, output_weight = _validate_model_runtime(
            model=model,
            selection=selection,
            expected_parameter_count=EXPECTED_PARAMETER_COUNT,
            expected_model_class=EXPECTED_MODEL_CLASS,
            expected_base_model_class=None,
            loading_counts=loading_counts,
            load_seconds=load_seconds,
            transfer_seconds=transfer_seconds,
            error_type=ProbeMaterializationGenerationError,
        )
        expected_by_id = {item.task_id: item for item in context.tokenized_inputs}
        observations: list[RouterObservation] = []
        first = True
        for task in context.tasks:
            input_ids = None
            attention_mask = None
            generated = None
            suffix = None
            try:
                input_ids, attention_mask, input_values = _render_tensor_input(
                    context.tokenizer,
                    task,
                    expected_by_id[task.id],
                    torch_module,
                )
                input_ids = input_ids.to(selection.device)
                attention_mask = attention_mask.to(selection.device)
                _seed_task(torch_module, selection)
                if first:
                    if before_first_generate is not None:
                        before_first_generate()
                    first = False
                started = perf_counter()
                with torch_module.inference_mode():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        repetition_penalty=1.0,
                        num_beams=1,
                        num_return_sequences=1,
                        max_new_tokens=MAX_NEW_TOKENS,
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
                    raise NativeToolChoiceError("generation output prefix differs")
                suffix = sequences[0, len(input_values) :]
                suffix_values = [int(item) for item in suffix.tolist()]
                if len(suffix_values) > MAX_NEW_TOKENS:
                    raise NativeToolChoiceError("generation exceeded token cap")
                if not suffix_values:
                    finish_reason = "empty"
                elif suffix_values[-1] in EXPECTED_EOS_TOKEN_IDS:
                    finish_reason = "eos"
                elif len(suffix_values) >= MAX_NEW_TOKENS:
                    finish_reason = "length_limit"
                else:
                    finish_reason = "stopped"
                decode_values = suffix_values[:-1] if finish_reason == "eos" else suffix_values
                decoded = context.tokenizer.decode(
                    decode_values,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                parsed = parse_router_response(
                    decoded,
                    finish_reason=finish_reason,
                    allowed_tool_names=task.tools,
                )
                if (
                    getattr(generated, "past_key_values", None) is None
                    or getattr(generated, "scores", None) is not None
                    or getattr(generated, "logits", None) is not None
                    or getattr(generated, "hidden_states", None) is not None
                    or getattr(generated, "attentions", None) is not None
                ):
                    raise NativeToolChoiceError("generation returned excluded or missing outputs")
                observations.append(
                    RouterObservation(
                        task_id=task.id,
                        prediction=parsed.prediction,
                        parse_kind=parsed.parse_kind,
                        reason_code=parsed.reason_code,
                        selected_tool=parsed.selected_tool,
                        finish_reason=finish_reason,
                        input_token_count=len(input_values),
                        input_ids_sha256=hashlib.sha256(canonical_json_bytes(input_values)).hexdigest(),
                        generated_token_count=len(suffix_values),
                        generated_token_ids_sha256=hashlib.sha256(canonical_json_bytes(suffix_values)).hexdigest(),
                        generation_seconds=round(elapsed, 6),
                    )
                )
            finally:
                suffix = None
                generated = None
                attention_mask = None
                input_ids = None
        return tuple(observations), model_runtime.to_dict()
    finally:
        output_weight = None
        input_weight = None
        loading_info = None
        model = None
        _strict_cleanup(torch_module, selection)


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _evaluate_group(rows: Sequence[tuple[BaselineRow, RouterObservation]]) -> dict[str, Any]:
    assigned = len(rows)
    label_binary = [(row, observation) for row, observation in rows if row.label in (0, 1)]
    router_decisions = [(row, observation) for row, observation in rows if observation.prediction in (0, 1)]
    evaluable = [
        (row, observation)
        for row, observation in rows
        if row.label in (0, 1) and observation.prediction in (0, 1)
    ]
    tn = sum(row.label == 0 and observation.prediction == 0 for row, observation in evaluable)
    fp = sum(row.label == 0 and observation.prediction == 1 for row, observation in evaluable)
    fn = sum(row.label == 1 and observation.prediction == 0 for row, observation in evaluable)
    tp = sum(row.label == 1 and observation.prediction == 1 for row, observation in evaluable)
    accuracy = _safe_div(tn + tp, len(evaluable))
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    f1 = None if precision is None or recall is None or precision + recall == 0 else 2 * precision * recall / (precision + recall)
    zero = sum(row.label == 0 for row, _ in label_binary)
    one = sum(row.label == 1 for row, _ in label_binary)
    tool = sum(observation.prediction == 1 for _, observation in router_decisions)
    direct = sum(observation.prediction == 0 for _, observation in router_decisions)
    return {
        "assigned_count": assigned,
        "label_binary_count": len(label_binary),
        "label_null_count": assigned - len(label_binary),
        "label_zero_count": zero,
        "label_one_count": one,
        "router_decision_count": len(router_decisions),
        "router_null_count": assigned - len(router_decisions),
        "router_direct_count": direct,
        "router_tool_count": tool,
        "evaluable_count": len(evaluable),
        "label_coverage": _safe_div(len(label_binary), assigned),
        "router_decision_coverage": _safe_div(len(router_decisions), assigned),
        "evaluable_coverage": _safe_div(len(evaluable), assigned),
        "evaluable_within_binary_label_coverage": _safe_div(len(evaluable), len(label_binary)),
        "tool_call_rate": _safe_div(tool, len(router_decisions)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        "majority_class_accuracy_baseline": _safe_div(max(zero, one), len(label_binary)),
        "always_direct_accuracy": _safe_div(zero, len(label_binary)),
        "always_tool_accuracy": _safe_div(one, len(label_binary)),
    }


def compute_metrics(
    rows: Sequence[BaselineRow],
    observations: Sequence[RouterObservation],
) -> dict[str, Any]:
    if [row.task_id for row in rows] != [item.task_id for item in observations]:
        raise NativeToolChoiceError("row-observation order differs")
    joined = list(zip(rows, observations, strict=True))
    subgroups: dict[str, list[dict[str, Any]]] = {}
    for dimension, getter in (
        ("category", lambda row: row.category),
        ("environment", lambda row: row.environment),
        ("difficulty", lambda row: row.difficulty),
    ):
        values = sorted({getter(row) for row in rows})
        subgroups[dimension] = [
            {
                "value": value,
                "metrics": _evaluate_group(
                    [(row, observation) for row, observation in joined if getter(row) == value]
                ),
            }
            for value in values
        ]
    return {"overall": _evaluate_group(joined), "subgroups": subgroups}


def _tokenization_summary(inputs: Sequence[TokenizedRouterInput]) -> dict[str, Any]:
    counts = [item.input_token_count for item in inputs]
    return {
        "aggregate_sha256": hashlib.sha256(
            canonical_json_bytes([item.to_dict() for item in inputs])
        ).hexdigest(),
        "max_tokens": max(counts),
        "min_tokens": min(counts),
        "row_count": len(inputs),
        "total_tokens": sum(counts),
    }


def build_report(
    *,
    rows: Sequence[BaselineRow],
    inputs: Sequence[TokenizedRouterInput],
    observations: Sequence[RouterObservation],
    runtime: Mapping[str, Any],
    model_runtime: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    dataset_fingerprint: str,
) -> dict[str, Any]:
    if len(rows) != len(inputs) or len(rows) != len(observations):
        raise NativeToolChoiceError("report row/input/observation count differs")
    metrics = compute_metrics(rows, observations)
    value = {
        "boundaries": {
            "direct_answer_correctness_scored": False,
            "official_test_rows_accessed": False,
            "policy_or_prompt_selection_performed": False,
            "probe_used_for_decision": False,
            "task_success_measured": False,
            "tool_arguments_persisted": False,
            "tool_execution_performed": False,
        },
        "contract": {
            "file_sha256": sha256_file(PROJECT_ROOT / CONTRACT_RELATIVE_PATH),
            "relative_path": CONTRACT_RELATIVE_PATH,
            "semantic_sha256": "6e83f8b29240c9e40016daeeb539bf8033115deec72f773f5ba740f23968f619",
        },
        "dataset": {
            "fingerprint_sha256": dataset_fingerprint,
            "validation_anchor": dict(EXPECTED_VALIDATION),
        },
        "execution": dict(git_provenance),
        "metrics": metrics,
        "model_runtime": dict(model_runtime),
        "persistence": {
            "decoded_outputs_persisted": False,
            "gold_answers_persisted": False,
            "instructions_persisted": False,
            "per_row_routing_observations_local_only": True,
            "rendered_prompts_persisted": False,
            "tool_arguments_persisted": False,
        },
        "records": [item.to_dict() for item in observations],
        "report_version": 1,
        "runtime": dict(runtime),
        "scope": REPORT_SCOPE,
        "status": "complete",
        "tokenization": _tokenization_summary(inputs),
    }
    return _with_semantic(value)


def _walk_forbidden(value: Any, forbidden: frozenset[str], path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in forbidden:
                raise NativeToolChoiceError(f"forbidden persisted key at {path}.{key}")
            _walk_forbidden(item, forbidden, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_forbidden(item, forbidden, f"{path}[{index}]")


def _validate_native_model_runtime(value: Any) -> None:
    expected_keys = {
        "attention_implementation",
        "base_model_class",
        "checkpoint_load_seconds",
        "device_transfer_seconds",
        "floating_parameter_dtypes",
        "input_output_embeddings_tied",
        "loading_info_counts",
        "model_class",
        "model_memory_footprint_bytes",
        "parameter_devices",
        "runtime_parameter_count",
        "silent_device_fallback",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise NativeToolChoiceError("result model runtime schema differs")
    fixed = {
        "attention_implementation": "eager",
        "base_model_class": None,
        "floating_parameter_dtypes": ["float16"],
        "input_output_embeddings_tied": True,
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "model_class": EXPECTED_MODEL_CLASS,
        "model_memory_footprint_bytes": EXPECTED_PARAMETER_COUNT * 2 + 256,
        "parameter_devices": ["mps"],
        "runtime_parameter_count": EXPECTED_PARAMETER_COUNT,
        "silent_device_fallback": False,
    }
    observed_fixed = {key: value[key] for key in fixed}
    if canonical_json_bytes(observed_fixed) != canonical_json_bytes(fixed):
        raise NativeToolChoiceError("result model runtime differs")
    for name in ("checkpoint_load_seconds", "device_transfer_seconds"):
        observed = value[name]
        if type(observed) is not float or not math.isfinite(observed) or observed < 0:
            raise NativeToolChoiceError(f"result {name} differs")


def validate_report(
    value: Mapping[str, Any],
    *,
    rows: Sequence[BaselineRow],
    inputs: Sequence[TokenizedRouterInput],
    dataset_fingerprint: str,
    allowed_tools_by_id: Mapping[int, Sequence[str]] | None = None,
    expected_runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "boundaries", "contract", "dataset", "execution", "metrics",
        "model_runtime", "persistence", "records", "report_version", "runtime",
        "scope", "semantic_sha256", "status", "tokenization",
    }:
        raise NativeToolChoiceError("result report schema differs")
    if (
        value["scope"] != REPORT_SCOPE
        or value["report_version"] != 1
        or type(value["report_version"]) is not int
        or value["status"] != "complete"
        or value["semantic_sha256"] != semantic_sha256(value)
    ):
        raise NativeToolChoiceError("result report envelope differs")
    _walk_forbidden(value, _RAW_KEYS)
    if value["dataset"] != {
        "fingerprint_sha256": dataset_fingerprint,
        "validation_anchor": dict(EXPECTED_VALIDATION),
    }:
        raise NativeToolChoiceError("result dataset anchor differs")
    expected_contract = {
        "file_sha256": sha256_file(PROJECT_ROOT / CONTRACT_RELATIVE_PATH),
        "relative_path": CONTRACT_RELATIVE_PATH,
        "semantic_sha256": "6e83f8b29240c9e40016daeeb539bf8033115deec72f773f5ba740f23968f619",
    }
    if canonical_json_bytes(value["contract"]) != canonical_json_bytes(expected_contract):
        raise NativeToolChoiceError("result contract anchor differs")
    expected_persistence = {
        "decoded_outputs_persisted": False,
        "gold_answers_persisted": False,
        "instructions_persisted": False,
        "per_row_routing_observations_local_only": True,
        "rendered_prompts_persisted": False,
        "tool_arguments_persisted": False,
    }
    if canonical_json_bytes(value["persistence"]) != canonical_json_bytes(expected_persistence):
        raise NativeToolChoiceError("result persistence boundary differs")
    if expected_runtime is not None and canonical_json_bytes(value["runtime"]) != canonical_json_bytes(expected_runtime):
        raise NativeToolChoiceError("result runtime differs")
    _validate_native_model_runtime(value["model_runtime"])
    if value["tokenization"] != _tokenization_summary(inputs):
        raise NativeToolChoiceError("result tokenization summary differs")
    _validate_stored_provenance(value["execution"])
    records = value["records"]
    if type(records) is not list or len(records) != len(rows):
        raise NativeToolChoiceError("result records differ")
    observations: list[RouterObservation] = []
    allowed_reasons = {
        "empty", "length_limit", "unexpected_stop", "decoded_text_too_large",
        "internal_control_token", "multiple_or_unbalanced_tool_calls",
        "malformed_tool_call", "unknown_tool", "tool_call_with_surrounding_text",
        "nonempty_direct_response", "well_formed_allowed_tool_call",
    }
    input_by_id = {item.task_id: item for item in inputs}
    for row, item in zip(rows, records, strict=True):
        if type(item) is not dict or set(item) != set(RouterObservation.__dataclass_fields__):
            raise NativeToolChoiceError("result record schema differs")
        if item.get("task_id") != row.task_id or type(item.get("task_id")) is not int:
            raise NativeToolChoiceError("result task identity differs")
        prediction = item.get("prediction")
        if prediction not in (0, 1, None) or type(prediction) is bool:
            raise NativeToolChoiceError("result prediction type differs")
        parse_kind = item.get("parse_kind")
        reason = item.get("reason_code")
        tool = item.get("selected_tool")
        if reason not in allowed_reasons:
            raise NativeToolChoiceError("result reason differs")
        if prediction == 1:
            allowed_tools = (
                tuple(allowed_tools_by_id.get(row.task_id, ()))
                if allowed_tools_by_id is not None
                else None
            )
            if (
                parse_kind != "tool"
                or reason != "well_formed_allowed_tool_call"
                or type(tool) is not str
                or (allowed_tools is not None and tool not in allowed_tools)
            ):
                raise NativeToolChoiceError("tool decision fields differ")
        elif prediction == 0:
            if parse_kind != "direct" or reason != "nonempty_direct_response" or tool is not None:
                raise NativeToolChoiceError("direct decision fields differ")
        elif parse_kind != "null" or tool is not None:
            raise NativeToolChoiceError("null decision fields differ")
        expected_input = input_by_id[row.task_id]
        if (
            item.get("input_token_count") != expected_input.input_token_count
            or item.get("input_ids_sha256") != expected_input.input_ids_sha256
            or type(item.get("generated_token_count")) is not int
            or not 0 <= item["generated_token_count"] <= MAX_NEW_TOKENS
            or type(item.get("generation_seconds")) not in {int, float}
            or type(item.get("generation_seconds")) is bool
            or not math.isfinite(float(item["generation_seconds"]))
            or float(item["generation_seconds"]) < 0
            or type(item.get("generated_token_ids_sha256")) is not str
            or _SHA256.fullmatch(item["generated_token_ids_sha256"]) is None
            or item.get("finish_reason") not in {"empty", "eos", "length_limit", "stopped"}
        ):
            raise NativeToolChoiceError("result token/runtime observation differs")
        finish_reason = item["finish_reason"]
        generated_count = item["generated_token_count"]
        if (
            (prediction in (0, 1) and finish_reason != "eos")
            or (reason == "empty" and (finish_reason != "empty" or generated_count != 0))
            or (reason == "length_limit" and (finish_reason != "length_limit" or generated_count != MAX_NEW_TOKENS))
            or (reason == "unexpected_stop" and finish_reason != "stopped")
            or (
                reason
                not in {"empty", "length_limit", "unexpected_stop"}
                and finish_reason != "eos"
            )
        ):
            raise NativeToolChoiceError("result finish-reason semantics differ")
        observations.append(RouterObservation(**item))
    if canonical_json_bytes(value["metrics"]) != canonical_json_bytes(compute_metrics(rows, observations)):
        raise NativeToolChoiceError("result metrics differ from records")
    expected_boundaries = {
        "direct_answer_correctness_scored": False,
        "official_test_rows_accessed": False,
        "policy_or_prompt_selection_performed": False,
        "probe_used_for_decision": False,
        "task_success_measured": False,
        "tool_arguments_persisted": False,
        "tool_execution_performed": False,
    }
    if canonical_json_bytes(value["boundaries"]) != canonical_json_bytes(expected_boundaries):
        raise NativeToolChoiceError("result boundaries differ")
    return dict(value)


def build_evidence(report: Mapping[str, Any], report_path: Path, root: Path) -> dict[str, Any]:
    value = {
        "boundaries": dict(report["boundaries"]),
        "contract": dict(report["contract"]),
        "dataset": dict(report["dataset"]),
        "execution": dict(report["execution"]),
        "metrics": dict(report["metrics"]),
        "result": {
            "file_sha256": sha256_file(report_path),
            "relative_path": report_path.absolute().relative_to(root.absolute()).as_posix(),
            "semantic_sha256": report["semantic_sha256"],
            "size_bytes": report_path.stat().st_size,
        },
        "scope": EVIDENCE_SCOPE,
        "status": "complete",
    }
    result = _with_semantic(value)
    _walk_forbidden(result, _EVIDENCE_FORBIDDEN_KEYS)
    return result


def validate_evidence(
    value: Mapping[str, Any],
    *,
    report: Mapping[str, Any],
    report_path: Path,
    root: Path,
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "boundaries", "contract", "dataset", "execution", "metrics", "result",
        "scope", "semantic_sha256", "status",
    }:
        raise NativeToolChoiceError("evidence schema differs")
    if (
        value["scope"] != EVIDENCE_SCOPE
        or value["status"] != "complete"
        or value["semantic_sha256"] != semantic_sha256(value)
    ):
        raise NativeToolChoiceError("evidence envelope differs")
    _walk_forbidden(value, _EVIDENCE_FORBIDDEN_KEYS)
    expected = build_evidence(report, report_path, root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise NativeToolChoiceError("evidence differs from result report")
    return dict(value)


def _attempt_value(context: NativeToolChoiceContext) -> dict[str, Any]:
    return _with_semantic(
        {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "contract_semantic_sha256": "6e83f8b29240c9e40016daeeb539bf8033115deec72f773f5ba740f23968f619",
            "dataset_fingerprint_sha256": context.dataset_fingerprint,
            "execution": dict(context.git_provenance),
            "scope": ATTEMPT_SCOPE,
            "status": "generation-boundary-armed",
        }
    )


def _begin_attempt(paths: NativeToolChoicePaths, context: NativeToolChoiceContext) -> dict[str, Any]:
    for label, path in (("candidate", paths.candidate), ("final", paths.final), ("evidence", paths.evidence)):
        _assert_below(paths.root, path, label)
        if path.exists() or path.is_symlink():
            raise NativeToolChoiceError(f"existing {label} blocks new attempt")
    evidence_candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise NativeToolChoiceError("orphan evidence candidate blocks new attempt")
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_directory(paths.candidate.parent)
    marker = _attempt_value(context)
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    return marker


def _write_failure(paths: NativeToolChoicePaths, operation: str, error: BaseException) -> None:
    if not paths.candidate.is_dir() or (paths.candidate / FAILURE_NAME).exists():
        return
    message = str(error)
    if len(message) > 1_024:
        message = message[:1_024]
    value = _with_semantic(
        {
            "category_module": type(error).__module__,
            "category_qualname": type(error).__qualname__,
            "message": message,
            "operation": operation,
            "scope": FAILURE_SCOPE,
            "status": "terminal-failure",
        }
    )
    _write_exclusive(paths.candidate / FAILURE_NAME, pretty_json_bytes(value))


def _verify_final_report(
    paths: NativeToolChoicePaths,
    context: NativeToolChoiceContext,
) -> dict[str, Any]:
    if not paths.final.is_dir() or paths.final.is_symlink():
        raise NativeToolChoiceError("final result directory is absent or symlinked")
    if {item.name for item in paths.final.iterdir()} != {REPORT_NAME}:
        raise NativeToolChoiceError("final result inventory differs")
    report_path = paths.final / REPORT_NAME
    return validate_report(
        _load_json(report_path, "native baseline result"),
        rows=context.rows,
        inputs=context.tokenized_inputs,
        dataset_fingerprint=context.dataset_fingerprint,
        allowed_tools_by_id={task.id: task.tools for task in context.tasks},
        expected_runtime=context.runtime,
    )


def inspect_resume(paths: NativeToolChoicePaths) -> str:
    evidence_candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise NativeToolChoiceError("orphan candidate requires inspection; retry is forbidden")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise NativeToolChoiceError("orphan evidence candidate requires inspection")
    final_exists = paths.final.exists() or paths.final.is_symlink()
    evidence_exists = paths.evidence.exists() or paths.evidence.is_symlink()
    if not final_exists and not evidence_exists:
        return "start"
    if final_exists and not evidence_exists:
        return "finalize-evidence"
    if not final_exists and evidence_exists:
        raise NativeToolChoiceError("evidence exists without final result")
    return "skip"


def verify_production_outputs(
    context: NativeToolChoiceContext | None = None,
) -> TransactionSummary:
    active = context or verify_production_context(require_clean=True)
    paths = NativeToolChoicePaths.production()
    action = inspect_resume(paths)
    if action != "skip":
        raise NativeToolChoiceError("complete result and evidence are required")
    report = _verify_final_report(paths, active)
    evidence = validate_evidence(
        _load_json(paths.evidence, "native baseline evidence"),
        report=report,
        report_path=paths.final / REPORT_NAME,
        root=paths.root,
    )
    overall = report["metrics"]["overall"]
    return TransactionSummary(
        action="verified",
        generation_performed=False,
        metric_evaluation_performed=False,
        tool_execution_performed=False,
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        evidence_file_sha256=sha256_file(paths.evidence),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_semantic_sha256=evidence["semantic_sha256"],
        assigned_count=overall["assigned_count"],
        evaluable_count=overall["evaluable_count"],
    )


def _write_evidence(paths: NativeToolChoicePaths, value: Mapping[str, Any]) -> None:
    candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if candidate.exists() or candidate.is_symlink() or paths.evidence.exists() or paths.evidence.is_symlink():
        raise NativeToolChoiceError("tracked evidence destination or candidate exists")
    _write_exclusive(candidate, pretty_json_bytes(value))
    loaded = _load_json(candidate, "evidence candidate")
    if canonical_json_bytes(loaded) != canonical_json_bytes(value):
        raise NativeToolChoiceError("evidence candidate bytes differ")
    _publish_file_no_clobber(candidate, paths.evidence)
    candidate.unlink()
    _fsync_directory(paths.evidence.parent)


def _finalize_evidence(
    paths: NativeToolChoicePaths,
    context: NativeToolChoiceContext,
) -> TransactionSummary:
    report = _verify_final_report(paths, context)
    evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
    _write_evidence(paths, evidence)
    validated = validate_evidence(
        _load_json(paths.evidence, "native baseline evidence"),
        report=report,
        report_path=paths.final / REPORT_NAME,
        root=paths.root,
    )
    overall = report["metrics"]["overall"]
    return TransactionSummary(
        action="finalize-evidence",
        generation_performed=False,
        metric_evaluation_performed=False,
        tool_execution_performed=False,
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        evidence_file_sha256=sha256_file(paths.evidence),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_semantic_sha256=validated["semantic_sha256"],
        assigned_count=overall["assigned_count"],
        evaluable_count=overall["evaluable_count"],
    )


def run_production_transaction(
    *,
    context: NativeToolChoiceContext | None = None,
) -> TransactionSummary:
    active = context or verify_production_context(require_clean=True)
    _assert_context_unchanged(active)
    paths = NativeToolChoicePaths.production()
    action = inspect_resume(paths)
    if action == "finalize-evidence":
        return _finalize_evidence(paths, active)
    if action == "skip":
        verified = verify_production_outputs(active)
        return TransactionSummary(
            action="skip",
            generation_performed=False,
            metric_evaluation_performed=False,
            tool_execution_performed=False,
            report_file_sha256=verified.report_file_sha256,
            evidence_file_sha256=verified.evidence_file_sha256,
            report_semantic_sha256=verified.report_semantic_sha256,
            evidence_semantic_sha256=verified.evidence_semantic_sha256,
            assigned_count=verified.assigned_count,
            evaluable_count=verified.evaluable_count,
        )
    marker = _begin_attempt(paths, active)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            observations, model_runtime = run_native_tool_choice_model(
                active,
                before_first_generate=lambda: _require_regular(
                    paths.candidate / ATTEMPT_NAME, "durable attempt marker"
                ),
            )
            _assert_context_unchanged(active)
            report = build_report(
                rows=active.rows,
                inputs=active.tokenized_inputs,
                observations=observations,
                runtime=active.runtime,
                model_runtime=model_runtime,
                git_provenance=active.git_provenance,
                dataset_fingerprint=active.dataset_fingerprint,
            )
            report_path = paths.candidate / REPORT_NAME
            _write_exclusive(report_path, pretty_json_bytes(report))
            validate_report(
                _load_json(report_path, "candidate result"),
                rows=active.rows,
                inputs=active.tokenized_inputs,
                dataset_fingerprint=active.dataset_fingerprint,
                allowed_tools_by_id={task.id: task.tools for task in active.tasks},
                expected_runtime=active.runtime,
            )
            current_marker = _load_json(paths.candidate / ATTEMPT_NAME, "attempt marker")
            if canonical_json_bytes(current_marker) != canonical_json_bytes(marker):
                raise NativeToolChoiceError("attempt marker changed during generation")
            evidence_preview = build_evidence(
                report,
                report_path,
                paths.root,
            )
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_directory(paths.candidate)
        validate_report(
            _load_json(report_path, "candidate result after marker unlink"),
            rows=active.rows,
            inputs=active.tokenized_inputs,
            dataset_fingerprint=active.dataset_fingerprint,
            allowed_tools_by_id={task.id: task.tools for task in active.tasks},
            expected_runtime=active.runtime,
        )
        _rename_directory_no_replace(paths.candidate, paths.final)
        _fsync_directory(paths.final.parent)
        final_report = _verify_final_report(paths, active)
        evidence = build_evidence(final_report, paths.final / REPORT_NAME, paths.root)
        # The preview proves all aggregate fields were available before marker unlink;
        # relocation changes only the result relative path from candidate to final.
        if evidence_preview["metrics"] != evidence["metrics"]:
            raise NativeToolChoiceError("evidence metrics changed during publish")
        _write_evidence(paths, evidence)
        validated = validate_evidence(
            _load_json(paths.evidence, "native baseline evidence"),
            report=final_report,
            report_path=paths.final / REPORT_NAME,
            root=paths.root,
        )
        overall = final_report["metrics"]["overall"]
        return TransactionSummary(
            action="run",
            generation_performed=True,
            metric_evaluation_performed=True,
            tool_execution_performed=False,
            report_file_sha256=sha256_file(paths.final / REPORT_NAME),
            evidence_file_sha256=sha256_file(paths.evidence),
            report_semantic_sha256=final_report["semantic_sha256"],
            evidence_semantic_sha256=validated["semantic_sha256"],
            assigned_count=overall["assigned_count"],
            evaluable_count=overall["evaluable_count"],
        )
    except BaseException as error:
        _write_failure(paths, "model-generation-or-report", error)
        raise


def run_fixture_transaction(
    *,
    paths: NativeToolChoicePaths,
    rows: Sequence[BaselineRow],
    inputs: Sequence[TokenizedRouterInput],
    observations_factory: Callable[[Path], Sequence[RouterObservation]],
) -> TransactionSummary:
    """Synthetic-only transaction harness; production-shaped roots are rejected."""

    production = NativeToolChoicePaths.production()
    resolved_root = paths.root.resolve()
    if resolved_root == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() in resolved_root.parents:
        raise NativeToolChoiceError("synthetic fixture may not use the project namespace")
    for observed, forbidden in (
        (paths.candidate, production.candidate),
        (paths.final, production.final),
        (paths.evidence, production.evidence),
    ):
        if observed.resolve(strict=False) == forbidden.resolve(strict=False):
            raise NativeToolChoiceError("synthetic path overlaps production")
    action = inspect_resume(paths)
    if action == "skip":
        report = _load_json(paths.final / REPORT_NAME, "fixture result")
        evidence = _load_json(paths.evidence, "fixture evidence")
        return TransactionSummary(
            action="skip", generation_performed=False,
            metric_evaluation_performed=False, tool_execution_performed=False,
            report_file_sha256=sha256_file(paths.final / REPORT_NAME),
            evidence_file_sha256=sha256_file(paths.evidence),
            report_semantic_sha256=report["semantic_sha256"],
            evidence_semantic_sha256=evidence["semantic_sha256"],
            assigned_count=report["metrics"]["overall"]["assigned_count"],
            evaluable_count=report["metrics"]["overall"]["evaluable_count"],
        )
    if action == "finalize-evidence":
        report_path = paths.final / REPORT_NAME
        report = _load_json(report_path, "fixture result")
        evidence = build_evidence(report, report_path, paths.root)
        _write_evidence(paths, evidence)
        return TransactionSummary(
            action="finalize-evidence", generation_performed=False,
            metric_evaluation_performed=False, tool_execution_performed=False,
            report_file_sha256=sha256_file(report_path),
            evidence_file_sha256=sha256_file(paths.evidence),
            report_semantic_sha256=report["semantic_sha256"],
            evidence_semantic_sha256=evidence["semantic_sha256"],
            assigned_count=report["metrics"]["overall"]["assigned_count"],
            evaluable_count=report["metrics"]["overall"]["evaluable_count"],
        )
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_directory(paths.candidate.parent)
    marker = _with_semantic(
        {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "scope": ATTEMPT_SCOPE,
            "status": "generation-boundary-armed",
        }
    )
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    observations = tuple(observations_factory(paths.candidate / ATTEMPT_NAME))
    report = build_report(
        rows=rows,
        inputs=inputs,
        observations=observations,
        runtime={"fixture": True},
        model_runtime={"fixture": True},
        git_provenance={"fixture": True},
        dataset_fingerprint=_dataset_fingerprint(rows),
    )
    report_path = paths.candidate / REPORT_NAME
    _write_exclusive(report_path, pretty_json_bytes(report))
    (paths.candidate / ATTEMPT_NAME).unlink()
    _fsync_directory(paths.candidate)
    _rename_directory_no_replace(paths.candidate, paths.final)
    _fsync_directory(paths.final.parent)
    report_path = paths.final / REPORT_NAME
    evidence = build_evidence(report, report_path, paths.root)
    _write_evidence(paths, evidence)
    return TransactionSummary(
        action="run", generation_performed=True, metric_evaluation_performed=True,
        tool_execution_performed=False,
        report_file_sha256=sha256_file(report_path),
        evidence_file_sha256=sha256_file(paths.evidence),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_semantic_sha256=evidence["semantic_sha256"],
        assigned_count=report["metrics"]["overall"]["assigned_count"],
        evaluable_count=report["metrics"]["overall"]["evaluable_count"],
    )
