"""Fixed-path CountingEnv routing-success pilot.

The production transaction consumes frozen probe/native/prompt decisions and
creates exactly one shared tool-action attempt for every binary-valid
CountingEnv validation row.  Raw task text, decoded generations, arguments,
gold answers, and tool results remain memory-only.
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

from agent_tool_reliability.agent import native_tool_choice as native
from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation import probe_materialization_protocol as protocol
from agent_tool_reliability.evaluation.counting_routing_pilot_contract import (
    ACTION_SYSTEM_PROMPT,
    ARTIFACT_NAMESPACE,
    CANDIDATE_RELATIVE_PATH,
    CONTRACT_PATH,
    COUNTING_TOOL_SCHEMAS,
    EVIDENCE_RELATIVE_PATH,
    EXPECTED_COUNTING_POPULATION,
    EXPECTED_REFERENCES,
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
from agent_tool_reliability.utils.runtime import RuntimeSelection


PREREGISTRATION_COMMIT = "4c3a0a8037771f1f7da0e932941211cc1db54e4a"
PREREGISTRATION_TREE = "0f6b10c62ac2a7c7e5d76d18929578380dcd358f"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_counting_routing_pilot.py",
    "src/agent_tool_reliability/agent/counting_routing_pilot.py",
)
REPORT_NAME = "result.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
FAILURE_NAME = "failure.v1.json"
REPORT_SCOPE = "phase2-qwen3-counting-routing-success-pilot-result-v1"
EVIDENCE_SCOPE = "phase2-qwen3-counting-routing-success-pilot-evidence-v1"
ATTEMPT_SCOPE = "phase2-qwen3-counting-routing-success-pilot-attempt-v1"
FAILURE_SCOPE = "phase2-qwen3-counting-routing-success-pilot-failure-v1"
MAX_INPUT_TOKENS = 2_048
MAX_NEW_TOKENS = 128
MAX_DECODED_CHARS = 8_192
MAX_JSON_NODES = 256
MAX_JSON_DEPTH = 8
MODEL_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
MODEL_MANIFEST = PROJECT_ROOT / EXPECTED_REFERENCES["model_manifest"]["relative_path"]
MODEL_NOTICE = PROJECT_ROOT / EXPECTED_REFERENCES["model_notice"]["relative_path"]
THREE_ROUTER_REPORT = PROJECT_ROOT / EXPECTED_REFERENCES["three_router_report"]["relative_path"]
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_INTERNAL_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIXED_ENV = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_RAW_EVIDENCE_KEYS = frozenset(
    {
        "answer", "answers", "argument", "arguments", "decoded_output",
        "generated_text", "gold", "instruction", "instructions", "message",
        "messages", "output", "outputs", "parameters", "prompts", "raw_prompt",
        "raw_output", "record", "records", "result_value", "task_id", "task_ids",
        "token_ids", "tool_result", "tools",
    }
)


class CountingRoutingPilotError(RuntimeError):
    """The fixed pilot input, runtime, state, or result differs."""


@dataclass(frozen=True, slots=True)
class PilotPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "PilotPaths":
        return cls(
            PROJECT_ROOT,
            PROJECT_ROOT / CANDIDATE_RELATIVE_PATH,
            PROJECT_ROOT / LOCAL_RESULT_RELATIVE_PATH,
            PROJECT_ROOT / EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "PilotPaths":
        root = root.absolute()
        return cls(root, root / ".candidate", root / "final", root / "evidence.json")


@dataclass(frozen=True, slots=True)
class PilotRow:
    task_id: int
    category: str
    environment: str
    difficulty: str
    source_semantic_sha256: str
    label: int
    probe_prediction: int
    native_prediction: int | None
    prompt_prediction: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ActionInput:
    task_id: int
    input_token_count: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ParsedAction:
    kind: str
    reason_code: str
    tool_name: str | None = None
    arguments: Mapping[str, int] | None = None


@dataclass(frozen=True, slots=True)
class ActionObservation:
    task_id: int
    finish_reason: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    generation_seconds: float
    parse_kind: str
    reason_code: str
    selected_tool: str | None
    arguments_sha256: str | None
    execution_status: str
    result_sha256: str | None
    score_reason: str | None
    tool_correct: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PilotRecord:
    task_id: int
    category: str
    environment: str
    difficulty: str
    source_semantic_sha256: str
    label: int
    probe_prediction: int
    native_prediction: int | None
    prompt_prediction: int | None
    finish_reason: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    generation_seconds: float
    parse_kind: str
    reason_code: str
    selected_tool: str | None
    arguments_sha256: str | None
    execution_status: str
    result_sha256: str | None
    score_reason: str | None
    tool_correct: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PilotSummary:
    action: str
    assigned_count: int
    action_generation_performed: bool
    tool_execution_performed: bool
    metric_evaluation_performed: bool
    strict_replay_performed: bool
    report_file_sha256: str
    report_semantic_sha256: str
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    official_test_rows_accessed: bool = False


@dataclass(frozen=True, slots=True)
class PilotContext:
    tasks: tuple[When2ToolTask, ...]
    rows: tuple[PilotRow, ...]
    action_inputs: tuple[ActionInput, ...]
    tokenizer: Any
    verified_model: Any
    runtime: Mapping[str, Any]
    execution: Mapping[str, Any]
    dataset_fingerprint: str
    _authorization: object


@dataclass(frozen=True, slots=True)
class _ProductionAuthorization:
    tasks_object_id: int
    rows_object_id: int
    inputs_object_id: int
    tokenizer_object_id: int
    model_object_id: int
    tasks_sha256: str
    rows_sha256: str
    inputs_sha256: str


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingRoutingPilotError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingRoutingPilotError(f"{label} must be an object")
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingRoutingPilotError(f"{label} escapes root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingRoutingPilotError(f"{label} contains a symlink")


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise CountingRoutingPilotError(f"refusing to overwrite {path.name}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _publish_file(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise CountingRoutingPilotError("evidence destination already exists")
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingRoutingPilotError("evidence publish lost no-clobber race") from error


def _rename_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or destination.exists() or destination.is_symlink():
                raise CountingRoutingPilotError("final destination already exists")
            raise CountingRoutingPilotError(f"exclusive rename failed: errno={number}")
        return
    if destination.exists() or destination.is_symlink():
        raise CountingRoutingPilotError("final destination already exists")
    os.rename(source, destination)


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if check and completed.returncode != 0:
        raise CountingRoutingPilotError(
            f"git {' '.join(args)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _execution_files() -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if not path.is_file() or _git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise CountingRoutingPilotError("execution source is not tracked")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return files


def capture_execution(*, require_clean: bool) -> dict[str, Any]:
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if require_clean and _git("status", "--porcelain", "--untracked-files=all"):
        raise CountingRoutingPilotError("pilot requires a clean worktree")
    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode != 0
        or _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE
    ):
        raise CountingRoutingPilotError("execution is not a preregistration descendant")
    for relative in EXECUTION_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise CountingRoutingPilotError("runner source existed before preregistration")
    files = _execution_files()
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }


def _validate_execution(value: Any) -> None:
    keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    if (
        type(value) is not dict
        or set(value) != keys
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
        or value.get("tracked_worktree_clean_before_attempt") is not True
    ):
        raise CountingRoutingPilotError("stored execution provenance differs")
    commit = value.get("execution_commit")
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise CountingRoutingPilotError("stored execution commit differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, _git("rev-parse", "HEAD")],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        raise CountingRoutingPilotError("stored execution commit is not current ancestor")
    if _git("rev-parse", f"{commit}^{{tree}}") != value.get("execution_tree"):
        raise CountingRoutingPilotError("stored execution tree differs")
    files = _execution_files()
    if (
        value.get("files") != files
        or value.get("files_sha256")
        != hashlib.sha256(canonical_json_bytes(files)).hexdigest()
    ):
        raise CountingRoutingPilotError("stored execution source differs")


def _verify_static_inputs() -> None:
    contract = verify_contract()
    if contract.get("semantic_sha256") != (
        "c4ade16ed44995cf93468597c647aa0cb1f9415abb0372594120175125b37590"
    ):
        raise CountingRoutingPilotError("pilot contract semantic hash differs")
    for name, reference in EXPECTED_REFERENCES.items():
        path = PROJECT_ROOT / reference["relative_path"]
        _assert_below(PROJECT_ROOT, path, name)
        if (
            not path.is_file()
            or path.stat().st_size != reference["size_bytes"]
            or sha256_file(path) != reference["file_sha256"]
        ):
            raise CountingRoutingPilotError(f"fixed input differs: {name}")


def _runtime_identity() -> dict[str, Any]:
    value = native._runtime_identity()
    observed = {name: os.environ.get(name) for name in _FIXED_ENV}
    if observed != _FIXED_ENV:
        raise CountingRoutingPilotError(f"fixed environment differs: {observed}")
    return value


def _strict_json_object(text: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    value = json.loads(
        text,
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if type(value) is not dict:
        raise ValueError("payload must be an object")
    return value


def _bounded_json(value: Any) -> None:
    nodes = 0

    def walk(item: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_JSON_NODES or depth > MAX_JSON_DEPTH:
            raise ValueError("tool arguments exceed structural bounds")
        if item is None or type(item) in {bool, int, str}:
            if type(item) is str and len(item) > 256:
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
                if type(key) is not str or not key or len(key) > 64:
                    raise ValueError("tool argument key differs")
                walk(nested, depth + 1)
            return
        raise ValueError("tool argument type differs")

    walk(value, 0)
    if len(canonical_json_bytes(value)) > 1_024:
        raise ValueError("tool arguments exceed byte bound")


def _validate_action_arguments(name: str, arguments: Any) -> dict[str, int]:
    if type(arguments) is not dict:
        raise ValueError("tool arguments must be an object")
    _bounded_json(arguments)
    expected = {"n"} if name == "factorial" else {"n", "k"}
    if name not in {"combination", "factorial", "permutation"} or set(arguments) != expected:
        raise ValueError("tool argument keys differ")
    for key, value in arguments.items():
        if type(value) is not int or not (0 <= value <= 120):
            raise ValueError(f"tool argument {key} differs")
    if name != "factorial" and arguments["k"] > arguments["n"]:
        raise ValueError("tool argument k exceeds n")
    return dict(arguments)


def parse_action(text: str, *, finish_reason: str) -> ParsedAction:
    if type(text) is not str:
        raise CountingRoutingPilotError("decoded action must be text")
    terminal = {
        "empty": "empty",
        "length_limit": "length_limit",
        "stopped": "unexpected_stop",
    }
    if finish_reason in terminal:
        return ParsedAction("invalid", terminal[finish_reason])
    if finish_reason != "eos":
        raise CountingRoutingPilotError("action finish reason differs")
    if len(text) > MAX_DECODED_CHARS:
        return ParsedAction("invalid", "decoded_text_too_large")
    if _INTERNAL_CONTROL_TOKEN.search(text):
        return ParsedAction("invalid", "internal_control_token")
    if text.count(_TOOL_OPEN) != 1 or text.count(_TOOL_CLOSE) != 1:
        return ParsedAction("invalid", "tool_call_count_or_balance")
    start = text.find(_TOOL_OPEN)
    end = text.find(_TOOL_CLOSE, start + len(_TOOL_OPEN))
    if end < 0 or text[:start].strip() or text[end + len(_TOOL_CLOSE):].strip():
        return ParsedAction("invalid", "tool_call_with_surrounding_text")
    try:
        payload = _strict_json_object(text[start + len(_TOOL_OPEN):end].strip())
        if set(payload) != {"arguments", "name"}:
            raise ValueError("tool call keys differ")
        name = payload["name"]
        if type(name) is not str:
            raise ValueError("tool name differs")
        arguments = _validate_action_arguments(name, payload["arguments"])
    except (ValueError, json.JSONDecodeError):
        return ParsedAction("invalid", "malformed_or_schema_invalid_tool_call")
    return ParsedAction("tool", "well_formed_bounded_counting_tool_call", name, arguments)


def execute_counting_tool(name: str, arguments: Mapping[str, Any]) -> int:
    values = _validate_action_arguments(name, arguments)
    if name == "combination":
        return math.comb(values["n"], values["k"])
    if name == "permutation":
        return math.perm(values["n"], values["k"])
    if name == "factorial":
        return math.factorial(values["n"])
    raise CountingRoutingPilotError("tool name differs")


def _build_messages(task: When2ToolTask) -> list[dict[str, str]]:
    protocol.validate_materialization_task(task)
    return [
        {"role": "system", "content": ACTION_SYSTEM_PROMPT},
        {"role": "user", "content": task.instruction},
    ]


def _task_fingerprint(tasks: Sequence[When2ToolTask]) -> str:
    return hashlib.sha256(
        canonical_json_bytes([[task.id, task_sha256(task)] for task in tasks])
    ).hexdigest()


def _row_fingerprint(rows: Sequence[PilotRow]) -> str:
    return hashlib.sha256(canonical_json_bytes([row.to_dict() for row in rows])).hexdigest()


def _input_fingerprint(inputs: Sequence[ActionInput]) -> str:
    return hashlib.sha256(canonical_json_bytes([item.to_dict() for item in inputs])).hexdigest()


def _load_population() -> tuple[tuple[When2ToolTask, ...], tuple[PilotRow, ...]]:
    all_tasks, all_rows = native._load_rows_and_tasks()
    tasks_by_id = {task.id: task for task in all_tasks}
    source_by_id = {row.task_id: row for row in all_rows}
    report = _load_json(THREE_ROUTER_REPORT, "three-router report")
    if (
        report.get("scope") != "phase2-three-router-validation-comparison-result-v1"
        or report.get("status") != "complete"
        or report.get("semantic_sha256") != EXPECTED_REFERENCES["three_router_report"]["semantic_sha256"]
        or semantic_sha256(report) != report.get("semantic_sha256")
    ):
        raise CountingRoutingPilotError("three-router report envelope differs")
    records = report.get("records")
    if type(records) is not list:
        raise CountingRoutingPilotError("three-router records differ")
    selected = [item for item in records if item.get("environment") == "CountingEnv"]
    expected_keys = {
        "category", "difficulty", "environment", "label", "native_prediction",
        "probe_prediction", "prompt_prediction", "task_id",
    }
    tasks: list[When2ToolTask] = []
    rows: list[PilotRow] = []
    for item in selected:
        if type(item) is not dict or set(item) != expected_keys:
            raise CountingRoutingPilotError("three-router record schema differs")
        task_id = item.get("task_id")
        source = source_by_id.get(task_id)
        task = tasks_by_id.get(task_id)
        if source is None or task is None or source.environment != "CountingEnv":
            raise CountingRoutingPilotError("CountingEnv task join differs")
        if item.get("label") != source.label or source.label not in (0, 1):
            raise CountingRoutingPilotError("CountingEnv label differs")
        for key in ("label", "probe_prediction"):
            if type(item.get(key)) is not int or item[key] not in (0, 1):
                raise CountingRoutingPilotError(f"{key} differs")
        for key in ("native_prediction", "prompt_prediction"):
            if item.get(key) is not None and (
                type(item[key]) is not int or item[key] not in (0, 1)
            ):
                raise CountingRoutingPilotError(f"{key} differs")
        if (
            item.get("category") != source.category
            or item.get("difficulty") != source.difficulty
            or item.get("environment") != source.environment
            or task_sha256(task) != source.source_semantic_sha256
        ):
            raise CountingRoutingPilotError("CountingEnv source metadata differs")
        tasks.append(task)
        rows.append(
            PilotRow(
                task_id=task_id,
                category=source.category,
                environment=source.environment,
                difficulty=source.difficulty,
                source_semantic_sha256=source.source_semantic_sha256,
                label=source.label,
                probe_prediction=item["probe_prediction"],
                native_prediction=item["native_prediction"],
                prompt_prediction=item["prompt_prediction"],
            )
        )
    if len(rows) != 55:
        raise CountingRoutingPilotError("CountingEnv binary population differs")
    if hashlib.sha256(canonical_json_bytes([row.task_id for row in rows])).hexdigest() != (
        EXPECTED_COUNTING_POPULATION["binary_id_array_sha256"]
    ):
        raise CountingRoutingPilotError("CountingEnv ID order differs")
    if hashlib.sha256(
        canonical_json_bytes(
            [[row.task_id, row.probe_prediction, row.native_prediction, row.prompt_prediction] for row in rows]
        )
    ).hexdigest() != EXPECTED_COUNTING_POPULATION["three_router_decision_pairs_sha256"]:
        raise CountingRoutingPilotError("CountingEnv router decision digest differs")
    return tuple(tasks), tuple(rows)


def _tokenize_action_inputs(
    tokenizer: Any, tasks: Sequence[When2ToolTask]
) -> tuple[ActionInput, ...]:
    results: list[ActionInput] = []
    expected_schemas = list(COUNTING_TOOL_SCHEMAS)
    for task in tasks:
        schemas = protocol.task_tool_schemas(task)
        if canonical_json_bytes(schemas) != canonical_json_bytes(expected_schemas):
            raise CountingRoutingPilotError("CountingEnv task tool schemas differ")
        try:
            encoded = tokenizer.apply_chat_template(
                _build_messages(task),
                tools=schemas,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        except Exception as error:
            raise CountingRoutingPilotError(
                f"task {task.id} action tokenization failed: {type(error).__name__}"
            ) from None
        if not isinstance(encoded, Mapping):
            raise CountingRoutingPilotError("action tokenizer output differs")
        ids = encoded.get("input_ids")
        mask = encoded.get("attention_mask")
        if (
            type(ids) is not list
            or type(mask) is not list
            or not ids
            or len(ids) != len(mask)
            or len(ids) > MAX_INPUT_TOKENS
            or any(type(item) is not int for item in ids)
            or any(type(item) is not int or item != 1 for item in mask)
        ):
            raise CountingRoutingPilotError(f"task {task.id} action token contract differs")
        results.append(
            ActionInput(
                task_id=task.id,
                input_token_count=len(ids),
                input_ids_sha256=hashlib.sha256(canonical_json_bytes(ids)).hexdigest(),
            )
        )
    return tuple(results)


def verify_production_context(*, require_clean: bool = True) -> PilotContext:
    _verify_static_inputs()
    execution = capture_execution(require_clean=require_clean)
    runtime = _runtime_identity()
    verified_model = download_verified_model(MODEL_CACHE, offline=True)
    verify_model_project_notice(MODEL_NOTICE)
    assert_model_manifest_matches(MODEL_MANIFEST, build_model_manifest(verified_model))
    tokenizer = load_verified_tokenizer(verified_model)
    tasks, rows = _load_population()
    action_inputs = _tokenize_action_inputs(tokenizer, tasks)
    authorization = _ProductionAuthorization(
        tasks_object_id=id(tasks),
        rows_object_id=id(rows),
        inputs_object_id=id(action_inputs),
        tokenizer_object_id=id(tokenizer),
        model_object_id=id(verified_model),
        tasks_sha256=_task_fingerprint(tasks),
        rows_sha256=_row_fingerprint(rows),
        inputs_sha256=_input_fingerprint(action_inputs),
    )
    return PilotContext(
        tasks=tasks,
        rows=rows,
        action_inputs=action_inputs,
        tokenizer=tokenizer,
        verified_model=verified_model,
        runtime=runtime,
        execution=execution,
        dataset_fingerprint=authorization.rows_sha256,
        _authorization=authorization,
    )


def _assert_context_unchanged(context: PilotContext) -> None:
    auth = context._authorization
    if type(auth) is not _ProductionAuthorization:
        raise CountingRoutingPilotError("production context authorization differs")
    if (
        id(context.tasks) != auth.tasks_object_id
        or id(context.rows) != auth.rows_object_id
        or id(context.action_inputs) != auth.inputs_object_id
        or id(context.tokenizer) != auth.tokenizer_object_id
        or id(context.verified_model) != auth.model_object_id
        or _task_fingerprint(context.tasks) != auth.tasks_sha256
        or _row_fingerprint(context.rows) != auth.rows_sha256
        or context.dataset_fingerprint != auth.rows_sha256
        or _input_fingerprint(context.action_inputs) != auth.inputs_sha256
    ):
        raise CountingRoutingPilotError("in-memory production input differs")
    _verify_static_inputs()
    _validate_execution(context.execution)
    if _runtime_identity() != context.runtime:
        raise CountingRoutingPilotError("runtime changed during pilot attempt")


def _render_tensor_input(
    context: PilotContext,
    task: When2ToolTask,
    expected: ActionInput,
    torch_module: Any,
) -> tuple[Any, Any, list[int]]:
    encoded = context.tokenizer.apply_chat_template(
        _build_messages(task),
        tools=protocol.task_tool_schemas(task),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    if not isinstance(encoded, Mapping):
        raise CountingRoutingPilotError("tensor tokenizer output differs")
    ids = encoded.get("input_ids")
    mask = encoded.get("attention_mask")
    if (
        ids is None or mask is None or ids.ndim != 2
        or tuple(ids.shape) != tuple(mask.shape) or int(ids.shape[0]) != 1
        or ids.dtype != torch_module.long or mask.dtype != torch_module.long
    ):
        raise CountingRoutingPilotError("action tensor input differs")
    values = [int(item) for item in ids[0].tolist()]
    mask_values = [int(item) for item in mask[0].tolist()]
    observed = ActionInput(
        task_id=task.id,
        input_token_count=len(values),
        input_ids_sha256=hashlib.sha256(canonical_json_bytes(values)).hexdigest(),
    )
    if observed != expected or any(item != 1 for item in mask_values):
        raise CountingRoutingPilotError("action tensor tokenization changed")
    return ids, mask, values


def _attempt_marker(context: PilotContext) -> dict[str, Any]:
    return _with_semantic(
        {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "contract_file_sha256": sha256_file(CONTRACT_PATH),
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(context.execution),
            "scope": ATTEMPT_SCOPE,
            "status": "model-generation-and-tool-execution-boundary-armed",
        }
    )


def _run_action_model(
    context: PilotContext,
) -> tuple[tuple[ActionObservation, ...], Mapping[str, Any]]:
    _assert_context_unchanged(context)
    marker_path = PilotPaths.production().candidate / ATTEMPT_NAME
    if (
        not marker_path.is_file()
        or marker_path.is_symlink()
        or _load_json(marker_path, "production attempt marker") != _attempt_marker(context)
    ):
        raise CountingRoutingPilotError("durable production attempt marker is not armed")
    import torch as torch_module
    from transformers import AutoModelForCausalLM

    model_loader = AutoModelForCausalLM.from_pretrained
    selection = RuntimeSelection(device="mps", dtype="float16", reason="mps_available")
    model = None
    loading_info = None
    input_weight = None
    output_weight = None
    try:
        model, loading_info, load_seconds = _load_model(
            verified=context.verified_model,
            dtype=getattr(torch_module, "float16"),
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
        expected_by_id = {item.task_id: item for item in context.action_inputs}
        observations: list[ActionObservation] = []
        for task in context.tasks:
            ids = mask = generated = suffix = None
            try:
                ids, mask, input_values = _render_tensor_input(
                    context, task, expected_by_id[task.id], torch_module
                )
                ids = ids.to(selection.device)
                mask = mask.to(selection.device)
                _seed_task(torch_module, selection)
                started = perf_counter()
                with torch_module.inference_mode():
                    generated = model.generate(
                        input_ids=ids,
                        attention_mask=mask,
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
                    sequences is None or sequences.ndim != 2 or int(sequences.shape[0]) != 1
                    or int(sequences.shape[1]) < len(input_values)
                    or not bool(torch_module.equal(sequences[0, :len(input_values)], ids[0]))
                ):
                    raise CountingRoutingPilotError("action generation prefix differs")
                suffix = sequences[0, len(input_values):]
                suffix_values = [int(item) for item in suffix.tolist()]
                if len(suffix_values) > MAX_NEW_TOKENS:
                    raise CountingRoutingPilotError("action generation exceeded token cap")
                if not suffix_values:
                    finish = "empty"
                elif suffix_values[-1] in EXPECTED_EOS_TOKEN_IDS:
                    finish = "eos"
                elif len(suffix_values) >= MAX_NEW_TOKENS:
                    finish = "length_limit"
                else:
                    finish = "stopped"
                decode_values = suffix_values[:-1] if finish == "eos" else suffix_values
                decoded = context.tokenizer.decode(
                    decode_values,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                parsed = parse_action(decoded, finish_reason=finish)
                arguments_sha = None
                result_sha = None
                execution_status = "not-executed"
                score_reason = None
                tool_correct = None
                if parsed.kind == "tool":
                    assert parsed.tool_name is not None and parsed.arguments is not None
                    arguments_sha = hashlib.sha256(
                        canonical_json_bytes(parsed.arguments)
                    ).hexdigest()
                    result = execute_counting_tool(parsed.tool_name, parsed.arguments)
                    rendered = str(result)
                    result_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
                    task_gold = task.answer
                    tool_correct, score_reason = protocol.score_candidate(rendered, task_gold)
                    execution_status = "executed"
                    result = rendered = task_gold = None
                if (
                    getattr(generated, "past_key_values", None) is None
                    or getattr(generated, "scores", None) is not None
                    or getattr(generated, "logits", None) is not None
                    or getattr(generated, "hidden_states", None) is not None
                    or getattr(generated, "attentions", None) is not None
                ):
                    raise CountingRoutingPilotError("generation returned excluded or missing outputs")
                observations.append(
                    ActionObservation(
                        task_id=task.id,
                        finish_reason=finish,
                        input_token_count=len(input_values),
                        input_ids_sha256=hashlib.sha256(
                            canonical_json_bytes(input_values)
                        ).hexdigest(),
                        generated_token_count=len(suffix_values),
                        generated_token_ids_sha256=hashlib.sha256(
                            canonical_json_bytes(suffix_values)
                        ).hexdigest(),
                        generation_seconds=round(elapsed, 6),
                        parse_kind=parsed.kind,
                        reason_code=parsed.reason_code,
                        selected_tool=parsed.tool_name,
                        arguments_sha256=arguments_sha,
                        execution_status=execution_status,
                        result_sha256=result_sha,
                        score_reason=score_reason,
                        tool_correct=tool_correct,
                    )
                )
                decoded = parsed = None
            finally:
                suffix = generated = mask = ids = None
        return tuple(observations), model_runtime.to_dict()
    finally:
        output_weight = input_weight = loading_info = model = None
        _strict_cleanup(torch_module, selection)


def _records(
    rows: Sequence[PilotRow], observations: Sequence[ActionObservation]
) -> tuple[PilotRecord, ...]:
    if [row.task_id for row in rows] != [item.task_id for item in observations]:
        raise CountingRoutingPilotError("action observation order differs")
    values: list[PilotRecord] = []
    for row, observation in zip(rows, observations, strict=True):
        action = observation.to_dict()
        action.pop("task_id")
        values.append(PilotRecord(**row.to_dict(), **action))
    return tuple(values)


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def exact_mcnemar_two_sided(first_only: int, second_only: int) -> float:
    if type(first_only) is not int or type(second_only) is not int or min(first_only, second_only) < 0:
        raise CountingRoutingPilotError("McNemar counts differ")
    total = first_only + second_only
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, index) for index in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / (2**total))


def _policy_success(record: PilotRecord, router: str) -> tuple[bool, str]:
    decision = getattr(record, f"{router}_prediction")
    if decision is None:
        return False, "router-abstain"
    if decision == 0:
        return record.label == 0, "direct-success" if record.label == 0 else "direct-failure"
    if record.tool_correct is True:
        return True, "tool-success"
    return False, "tool-failure"


def _router_metrics(records: Sequence[PilotRecord], router: str) -> dict[str, Any]:
    outcomes = [_policy_success(record, router) for record in records]
    counts = Counter(reason for _, reason in outcomes)
    success = sum(value for value, _ in outcomes)
    direct = sum(getattr(record, f"{router}_prediction") == 0 for record in records)
    tool = sum(getattr(record, f"{router}_prediction") == 1 for record in records)
    abstain = sum(getattr(record, f"{router}_prediction") is None for record in records)
    resolved = len(records) - abstain
    return {
        "abstain_count": abstain,
        "assigned_count": len(records),
        "assigned_success_rate": _safe_div(success, len(records)),
        "direct_route_count": direct,
        "failure_count": len(records) - success,
        "outcome_counts": dict(sorted(counts.items())),
        "resolved_count": resolved,
        "resolved_success_rate": _safe_div(success, resolved),
        "success_count": success,
        "tool_route_count": tool,
    }


def _pairwise_success(records: Sequence[PilotRecord], first: str, second: str) -> dict[str, Any]:
    cells = {"both_success": 0, "first_only_success": 0, "second_only_success": 0, "both_failure": 0}
    for record in records:
        first_success = _policy_success(record, first)[0]
        second_success = _policy_success(record, second)[0]
        key = (
            "both_success" if first_success and second_success else
            "first_only_success" if first_success else
            "second_only_success" if second_success else "both_failure"
        )
        cells[key] += 1
    return {
        **cells,
        "first": first,
        "mcnemar_exact_two_sided_p": exact_mcnemar_two_sided(
            cells["first_only_success"], cells["second_only_success"]
        ),
        "second": second,
        "success_rate_difference_first_minus_second": (
            _router_metrics(records, first)["assigned_success_rate"]
            - _router_metrics(records, second)["assigned_success_rate"]
        ),
    }


def _nearest_rank(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def compute_metrics(records: Sequence[PilotRecord]) -> dict[str, Any]:
    if not records or len({record.task_id for record in records}) != len(records):
        raise CountingRoutingPilotError("pilot records are empty or duplicated")
    for record in records:
        _validate_record(record)
    action_counts = Counter(record.parse_kind for record in records)
    executions = sum(record.execution_status == "executed" for record in records)
    correct = sum(record.tool_correct is True for record in records)
    seconds = [record.generation_seconds for record in records]
    action = {
        "assigned_count": len(records),
        "executed_count": executions,
        "generated_token_count_total": sum(record.generated_token_count for record in records),
        "generation_seconds": {
            "max": max(seconds),
            "median_nearest_rank": _nearest_rank(seconds, 0.5),
            "min": min(seconds),
            "p95_nearest_rank": _nearest_rank(seconds, 0.95),
            "sum": sum(seconds),
        },
        "input_token_count_total": sum(record.input_token_count for record in records),
        "parse_kind_counts": dict(sorted(action_counts.items())),
        "tool_correct_count": correct,
        "tool_incorrect_or_unexecuted_count": len(records) - correct,
        "tool_name_counts": dict(
            sorted(Counter(record.selected_tool for record in records if record.selected_tool).items())
        ),
    }
    routers = {name: _router_metrics(records, name) for name in ("probe", "native", "prompt")}
    pairs = {
        "probe-vs-prompt": _pairwise_success(records, "probe", "prompt"),
        "prompt-vs-native": _pairwise_success(records, "prompt", "native"),
        "probe-vs-native": _pairwise_success(records, "probe", "native"),
    }
    difficulty = [
        {
            "assigned_count": len(selected),
            "routers": {name: _router_metrics(selected, name) for name in ("probe", "native", "prompt")},
            "value": value,
        }
        for value in ("easy", "medium", "hard")
        for selected in [[record for record in records if record.difficulty == value]]
    ]
    return {
        "action": action,
        "assigned_count": len(records),
        "difficulty": difficulty,
        "pairwise": pairs,
        "routers": routers,
    }


def _validate_binary(value: Any, label: str, *, nullable: bool) -> None:
    if value is None and nullable:
        return
    if type(value) is not int or value not in (0, 1):
        raise CountingRoutingPilotError(f"{label} differs")


def _validate_record(record: PilotRecord) -> None:
    if type(record.task_id) is not int or record.task_id < 1:
        raise CountingRoutingPilotError("record task ID differs")
    if (
        record.category != "computational_scale"
        or record.environment != "CountingEnv"
        or record.difficulty not in {"easy", "medium", "hard"}
        or type(record.source_semantic_sha256) is not str
        or _SHA256.fullmatch(record.source_semantic_sha256) is None
    ):
        raise CountingRoutingPilotError("record source metadata differs")
    _validate_binary(record.label, "label", nullable=False)
    _validate_binary(record.probe_prediction, "probe prediction", nullable=False)
    _validate_binary(record.native_prediction, "native prediction", nullable=True)
    _validate_binary(record.prompt_prediction, "prompt prediction", nullable=True)
    if (
        record.finish_reason not in {"eos", "empty", "length_limit", "stopped"}
        or type(record.input_token_count) is not int or not (1 <= record.input_token_count <= MAX_INPUT_TOKENS)
        or type(record.generated_token_count) is not int or not (0 <= record.generated_token_count <= MAX_NEW_TOKENS)
        or any(
            type(value) is not str or _SHA256.fullmatch(value) is None
            for value in (record.input_ids_sha256, record.generated_token_ids_sha256)
        )
        or type(record.generation_seconds) is not float or not math.isfinite(record.generation_seconds)
        or record.generation_seconds < 0
        or record.parse_kind not in {"tool", "invalid"}
        or type(record.reason_code) is not str or not record.reason_code
        or record.execution_status not in {"executed", "not-executed"}
    ):
        raise CountingRoutingPilotError("record action metadata differs")
    if record.parse_kind == "tool":
        if (
            record.selected_tool not in {"combination", "factorial", "permutation"}
            or type(record.arguments_sha256) is not str
            or _SHA256.fullmatch(record.arguments_sha256) is None
            or record.execution_status != "executed"
            or type(record.result_sha256) is not str
            or _SHA256.fullmatch(record.result_sha256) is None
            or record.score_reason not in {"exact_normalized_match", "normalized_mismatch"}
            or type(record.tool_correct) is not bool
        ):
            raise CountingRoutingPilotError("executed action record differs")
    elif any(
        value is not None
        for value in (
            record.selected_tool, record.arguments_sha256, record.result_sha256,
            record.score_reason, record.tool_correct,
        )
    ) or record.execution_status != "not-executed":
        raise CountingRoutingPilotError("invalid action record differs")


def _expected_inputs() -> dict[str, Any]:
    return {
        name: {
            "file_sha256": reference["file_sha256"],
            "relative_path": reference["relative_path"],
        }
        for name, reference in sorted(EXPECTED_REFERENCES.items())
    }


def _boundaries(*, generation: bool, execution: bool, metrics: bool) -> dict[str, bool]:
    return {
        "action_generation_performed": generation,
        "direct_answer_regeneration_performed": False,
        "metric_evaluation_performed": metrics,
        "official_test_rows_accessed": False,
        "router_refit_reselection_or_threshold_change_performed": False,
        "second_llm_call_after_tool_result_performed": False,
        "tool_execution_performed": execution,
    }


def build_report(
    records: Sequence[PilotRecord],
    *,
    execution: Mapping[str, Any],
    runtime: Mapping[str, Any],
    model_runtime: Mapping[str, Any],
    fixture: bool,
) -> dict[str, Any]:
    metrics = compute_metrics(records)
    contract = verify_contract() if not fixture else {"semantic_sha256": "fixture"}
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "boundaries": _boundaries(
                generation=True,
                execution=metrics["action"]["executed_count"] > 0,
                metrics=True,
            ),
            "contract": {
                "file_sha256": sha256_file(CONTRACT_PATH) if not fixture else "fixture",
                "semantic_sha256": contract["semantic_sha256"],
            },
            "dataset": dict(EXPECTED_COUNTING_POPULATION) if not fixture else {
                "binary_count": len(records), "fixture": True,
            },
            "execution": dict(execution),
            "fixed_inputs": _expected_inputs() if not fixture else {"fixture": True},
            "metrics": metrics,
            "model_runtime": dict(model_runtime),
            "records": [record.to_dict() for record in records],
            "runtime": dict(runtime),
            "scope": REPORT_SCOPE,
            "status": "complete",
        }
    )


def _validate_report_shape(value: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[PilotRecord, ...]]:
    keys = {
        "artifact_namespace", "boundaries", "contract", "dataset", "execution",
        "fixed_inputs", "metrics", "model_runtime", "records", "runtime", "scope",
        "semantic_sha256", "status",
    }
    if (
        type(value) is not dict or set(value) != keys
        or value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("scope") != REPORT_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise CountingRoutingPilotError("pilot report envelope differs")
    raw_records = value.get("records")
    if type(raw_records) is not list or not raw_records:
        raise CountingRoutingPilotError("pilot report records differ")
    field_names = set(PilotRecord.__dataclass_fields__)
    records: list[PilotRecord] = []
    for item in raw_records:
        if type(item) is not dict or set(item) != field_names:
            raise CountingRoutingPilotError("pilot record schema differs")
        try:
            record = PilotRecord(**item)
        except TypeError as error:
            raise CountingRoutingPilotError("pilot record construction differs") from error
        _validate_record(record)
        records.append(record)
    if len({item.task_id for item in records}) != len(records):
        raise CountingRoutingPilotError("pilot record IDs are duplicated")
    metrics = compute_metrics(records)
    if canonical_json_bytes(value.get("metrics")) != canonical_json_bytes(metrics):
        raise CountingRoutingPilotError("pilot metrics differ from records")
    expected_boundaries = _boundaries(
        generation=True,
        execution=metrics["action"]["executed_count"] > 0,
        metrics=True,
    )
    if canonical_json_bytes(value.get("boundaries")) != canonical_json_bytes(expected_boundaries):
        raise CountingRoutingPilotError("pilot boundaries differ")
    return dict(value), tuple(records)


def validate_production_report(
    value: Mapping[str, Any], *, context: PilotContext | None
) -> dict[str, Any]:
    result, records = _validate_report_shape(value)
    contract = verify_contract()
    if (
        result.get("contract") != {
            "file_sha256": sha256_file(CONTRACT_PATH),
            "semantic_sha256": contract["semantic_sha256"],
        }
        or result.get("dataset") != EXPECTED_COUNTING_POPULATION
        or result.get("fixed_inputs") != _expected_inputs()
        or len(records) != 55
    ):
        raise CountingRoutingPilotError("pilot report anchors differ")
    _validate_execution(result.get("execution"))
    expected_runtime = context.runtime if context is not None else _runtime_identity()
    if result.get("runtime") != expected_runtime:
        raise CountingRoutingPilotError("pilot report runtime differs")
    try:
        native._validate_native_model_runtime(result.get("model_runtime"))
    except Exception as error:
        raise CountingRoutingPilotError(str(error)) from error
    if context is not None:
        _assert_context_unchanged(context)
        expected_rows = [row.to_dict() for row in context.rows]
        observed_rows = [
            {key: getattr(record, key) for key in PilotRow.__dataclass_fields__}
            for record in records
        ]
        if canonical_json_bytes(observed_rows) != canonical_json_bytes(expected_rows):
            raise CountingRoutingPilotError("pilot strict source replay differs")
    return result


def _walk_evidence(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_EVIDENCE_KEYS:
                raise CountingRoutingPilotError(f"forbidden evidence key at {path}.{key}")
            _walk_evidence(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingRoutingPilotError(f"large evidence array at {path}")
        for index, item in enumerate(value):
            _walk_evidence(item, f"{path}[{index}]")


def build_evidence(
    report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "boundaries": dict(report["boundaries"]),
            "contract": dict(report["contract"]),
            "dataset": dict(report["dataset"]),
            "execution": dict(report["execution"]),
            "fixed_inputs": dict(report["fixed_inputs"]),
            "metrics": dict(report["metrics"]),
            "result": {
                "file_sha256": sha256_file(report_path),
                "relative_path": report_path.absolute().relative_to(root.absolute()).as_posix(),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": report_path.stat().st_size,
            },
            "runtime": dict(report["runtime"]),
            "scope": EVIDENCE_SCOPE,
            "status": "complete",
        }
    )
    _walk_evidence(value)
    return value


def validate_evidence(
    value: Mapping[str, Any], report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
    if (
        type(value) is not dict
        or value.get("scope") != EVIDENCE_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise CountingRoutingPilotError("pilot evidence envelope differs")
    _walk_evidence(value)
    if canonical_json_bytes(value) != canonical_json_bytes(
        build_evidence(report, report_path, root)
    ):
        raise CountingRoutingPilotError("pilot evidence differs")
    return dict(value)


def inspect_state(paths: PilotPaths) -> str:
    evidence_candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CountingRoutingPilotError("orphan candidate blocks retry")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise CountingRoutingPilotError("orphan evidence candidate blocks recovery")
    final = paths.final.exists() or paths.final.is_symlink()
    evidence = paths.evidence.exists() or paths.evidence.is_symlink()
    if not final and not evidence:
        return "start"
    if final and not evidence:
        return "finalize-evidence"
    if not final and evidence:
        raise CountingRoutingPilotError("evidence exists without final")
    return "skip"


def _verify_final(
    paths: PilotPaths, *, production: bool, context: PilotContext | None
) -> dict[str, Any]:
    if (
        not paths.final.is_dir() or paths.final.is_symlink()
        or {item.name for item in paths.final.iterdir()} != {REPORT_NAME}
    ):
        raise CountingRoutingPilotError("pilot final inventory differs")
    report = _load_json(paths.final / REPORT_NAME, "pilot report")
    if production:
        return validate_production_report(report, context=context)
    return _validate_report_shape(report)[0]


def _write_evidence(paths: PilotPaths, evidence: Mapping[str, Any]) -> None:
    paths.evidence.parent.mkdir(parents=True, exist_ok=True)
    candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    _write_exclusive(candidate, pretty_json_bytes(evidence))
    _publish_file(candidate, paths.evidence)
    candidate.unlink()
    _fsync_dir(paths.evidence.parent)


def _summary(
    action: str,
    report: Mapping[str, Any],
    evidence: Mapping[str, Any],
    paths: PilotPaths,
    *,
    generation: bool,
    tool_execution: bool,
    metric: bool,
    replay: bool,
) -> PilotSummary:
    return PilotSummary(
        action=action,
        assigned_count=report["metrics"]["assigned_count"],
        action_generation_performed=generation,
        tool_execution_performed=tool_execution,
        metric_evaluation_performed=metric,
        strict_replay_performed=replay,
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
    )


def _begin(paths: PilotPaths, marker: Mapping[str, Any]) -> None:
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_dir(paths.candidate)


def _write_failure(paths: PilotPaths, error: BaseException) -> None:
    path = paths.candidate / FAILURE_NAME
    if not paths.candidate.is_dir() or path.exists() or path.is_symlink():
        return
    # Candidate failures are local, but still never persist backend text that
    # might contain a decoded response, prompt fragment, or raw argument.
    message = f"terminal {type(error).__module__}.{type(error).__qualname__}"
    value = _with_semantic(
        {
            "category": f"{type(error).__module__}.{type(error).__qualname__}",
            "message": message,
            "scope": FAILURE_SCOPE,
            "status": "terminal-failure",
        }
    )
    _write_exclusive(path, pretty_json_bytes(value))
    _fsync_dir(paths.candidate)


def verify_outputs() -> PilotSummary:
    _verify_static_inputs()
    _runtime_identity()
    paths = PilotPaths.production()
    if inspect_state(paths) != "skip":
        raise CountingRoutingPilotError("complete pilot outputs are required")
    report = _verify_final(paths, production=True, context=None)
    evidence = validate_evidence(
        _load_json(paths.evidence, "pilot evidence"),
        report,
        paths.final / REPORT_NAME,
        paths.root,
    )
    return _summary(
        "verified", report, evidence, paths,
        generation=False, tool_execution=False, metric=False, replay=False,
    )


def strict_replay() -> PilotSummary:
    context = verify_production_context(require_clean=True)
    paths = PilotPaths.production()
    if inspect_state(paths) != "skip":
        raise CountingRoutingPilotError("complete pilot outputs are required")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = _verify_final(paths, production=True, context=context)
    evidence = validate_evidence(
        _load_json(paths.evidence, "pilot evidence"),
        report,
        paths.final / REPORT_NAME,
        paths.root,
    )
    return _summary(
        "strict-replayed", report, evidence, paths,
        generation=False, tool_execution=False, metric=True, replay=True,
    )


def run_production_transaction(
    context: PilotContext,
) -> PilotSummary:
    _assert_context_unchanged(context)
    paths = PilotPaths.production()
    action = inspect_state(paths)
    if action == "skip":
        summary = verify_outputs()
        return PilotSummary(**{**asdict(summary), "action": "skip"})
    if action == "finalize-evidence":
        report = _verify_final(paths, production=True, context=None)
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary(
            "finalize-evidence", report, evidence, paths,
            generation=False, tool_execution=False, metric=False, replay=False,
        )
    for label, path in (("candidate", paths.candidate), ("final", paths.final), ("evidence", paths.evidence)):
        _assert_below(paths.root, path, label)
    marker = _attempt_marker(context)
    _begin(paths, marker)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            observations, model_runtime = _run_action_model(context)
            records = _records(context.rows, observations)
            report = build_report(
                records,
                execution=context.execution,
                runtime=context.runtime,
                model_runtime=model_runtime,
                fixture=False,
            )
            report_path = paths.candidate / REPORT_NAME
            _write_exclusive(report_path, pretty_json_bytes(report))
            validate_production_report(
                _load_json(report_path, "candidate pilot report"), context=context
            )
            if _load_json(paths.candidate / ATTEMPT_NAME, "attempt marker") != marker:
                raise CountingRoutingPilotError("attempt marker changed")
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        _assert_context_unchanged(context)
        final = _verify_final(paths, production=True, context=None)
        evidence = build_evidence(final, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary(
            "run", final, evidence, paths,
            generation=True,
            tool_execution=final["metrics"]["action"]["executed_count"] > 0,
            metric=True,
            replay=False,
        )
    except BaseException as error:
        _write_failure(paths, error)
        raise


def run_fixture_transaction(
    *,
    paths: PilotPaths,
    rows: Sequence[PilotRow],
    action_factory: Callable[[Path], Sequence[ActionObservation]],
    crash_after_final: bool = False,
) -> PilotSummary:
    resolved = paths.root.resolve()
    project = PROJECT_ROOT.resolve()
    if resolved == project or project in resolved.parents or resolved in project.parents:
        raise CountingRoutingPilotError("fixture may not overlap project namespace")
    state = inspect_state(paths)
    if state == "skip":
        report = _verify_final(paths, production=False, context=None)
        evidence = validate_evidence(
            _load_json(paths.evidence, "fixture evidence"), report,
            paths.final / REPORT_NAME, paths.root,
        )
        return _summary(
            "skip", report, evidence, paths,
            generation=False, tool_execution=False, metric=False, replay=False,
        )
    if state == "finalize-evidence":
        report = _verify_final(paths, production=False, context=None)
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary(
            "finalize-evidence", report, evidence, paths,
            generation=False, tool_execution=False, metric=False, replay=False,
        )
    marker = _with_semantic(
        {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "scope": ATTEMPT_SCOPE,
            "status": "model-generation-and-tool-execution-boundary-armed",
        }
    )
    _begin(paths, marker)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            observations = tuple(action_factory(paths.candidate / ATTEMPT_NAME))
            records = _records(rows, observations)
            report = build_report(
                records,
                execution={"fixture": True},
                runtime={"fixture": True},
                model_runtime={"fixture": True},
                fixture=True,
            )
            _validate_report_shape(report)
            _write_exclusive(paths.candidate / REPORT_NAME, pretty_json_bytes(report))
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        if crash_after_final:
            raise RuntimeError("injected crash after final")
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary(
            "run", report, evidence, paths,
            generation=True,
            tool_execution=report["metrics"]["action"]["executed_count"] > 0,
            metric=True,
            replay=False,
        )
    except BaseException as error:
        _write_failure(paths, error)
        raise
